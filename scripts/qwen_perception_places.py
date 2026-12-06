"""Pretrained decimal anchoring for whole numeric objects presented to frozen Qwen.

The native coefficient arm is the explicit text ceiling. The learned arm fits
only decimal spelling and mixes Qwen's ten pretrained digit embeddings. Qwen
makes the semantic decisions. Numerical fidelity needs an independent audit.
"""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from itertools import chain
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scripts.qwen_perception_interface import object_layout
from tensor_semantics.qwen import MODEL_9B, REVISIONS


FORMAT = 'qwen-perception-places-v1'
SEED = 744
MAX_ITER = 120
L2 = 1e-9


def _values(obj):
    cells = chain.from_iterable(obj['values'])
    if obj['kind'] == 'matrix':
        return cells
    if obj['kind'] == 'set':
        return chain.from_iterable(cells)
    raise ValueError(f'unknown object kind {obj["kind"]!r}')


def _decimal_parts(value):
    if type(value) is int:
        return value, 0
    if type(value) is float:
        value = Decimal(str(value))  # Shortest round-trip source JSON spelling.
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError('expected a finite JSON number or null')
    if not value:
        return 0, 0
    sign, digits, power = value.as_tuple()
    coefficient = 0
    for digit in digits:
        coefficient = 10 * coefficient + digit
    while power < 0 and coefficient % 10 == 0:
        coefficient //= 10
        power += 1
    return -coefficient if sign else coefficient, power


def coefficient_object(obj):
    """Return (common power, object of exact integers) without changing any axes or masks."""
    # A large float can equal a Python int while having a different shortest
    # decimal spelling. Keep the source types distinct during deduplication.
    parts = {}
    for value in _values(obj):
        key = type(value), value
        if value is not None and key not in parts:
            parts[key] = _decimal_parts(value)
    power = min(0, min((p for _, p in parts.values()), default=0))
    coefficients = {k: n * 10 ** (p - power) for k, (n, p) in parts.items()}

    def convert(v):
        return None if v is None else coefficients[type(v), v]

    if obj['kind'] == 'matrix':
        rows = [[convert(v) for v in row] for row in obj['values']]
    else:
        rows = [[[convert(v) for v in cell] for cell in row] for row in obj['values']]
    return power, {**obj, 'values': rows}


def _divisors(magnitude):
    divisor = 1
    while 10 * divisor <= magnitude:
        divisor *= 10
    while divisor:
        yield divisor
        divisor //= 10


def _phase(magnitude, divisor):
    # Integer arithmetic through the final division also works for coefficients
    # larger than float64 can represent. Half a unit keeps endpoints interior.
    period = 10 * divisor
    return (2 * (magnitude % period) + 1) / (2 * period)


def _fourier(phases):
    angles = phases * math.tau
    return torch.stack((angles.cos(), angles.sin()), dim=-1)


class PlaceCodec(nn.Module):
    """A shared linear softmax on the first Fourier harmonic of decimal phase."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 10, bias=False, device='cpu', dtype=torch.float64)

    def forward(self, phases):
        return self.linear(_fourier(phases))


def render_places(obj, tokenizer, arm, *, adapter, embedding, before):
    """Render all coefficients in row-major order, with the scale in the native header."""
    if arm not in ('coefficients', 'place', 'place_blank'):
        raise ValueError(f'unknown decimal rendering {arm!r}')
    if arm == 'place' and adapter is None:
        raise ValueError('place requires a trained decimal codec')
    power, mapped = coefficient_object(obj)
    header = (f'{before}Each observed number is a signed integer coefficient. '
              f'Multiply each coefficient by 10^{power} to recover the value in the original unit.\n')
    positions, phases = [], []

    def encode(text):
        return tokenizer(text, add_special_tokens=False)['input_ids']

    null_ids, minus_ids = encode('null'), encode('-')

    def number_tokens(value, start_position):
        if value is None:
            return null_ids
        if arm == 'coefficients':
            return encode(str(value))
        ids = list(minus_ids) if value < 0 else []
        magnitude = abs(value)
        for divisor in _divisors(magnitude):
            positions.append(start_position + len(ids))
            if arm == 'place':
                phases.append(_phase(magnitude, divisor))
            ids.append(0)  # Replaced before the decoder receives the sequence.
        return ids

    layout = object_layout(mapped, tokenizer, 'text', header, number_tokens=number_tokens)
    device = embedding.weight.device
    native = embedding(torch.tensor(layout.ids, device=device, dtype=torch.long))
    if not positions:
        return native
    codebook = [encode(digit) for digit in '0123456789']
    if any(len(ids) != 1 for ids in codebook) or len({ids[0] for ids in codebook}) != 10:
        raise ValueError('Qwen decimal anchoring requires ten distinct single-token digits')
    digit_ids = torch.tensor([ids[0] for ids in codebook], device=device)
    digits = embedding(digit_ids).detach()
    if digits.dtype in (torch.float16, torch.bfloat16):
        digits = digits.float()
    if arm == 'place_blank':
        replacements = digits.mean(dim=0).expand(len(positions), -1)
    else:
        inputs = torch.tensor(phases, dtype=adapter.linear.weight.dtype, device=device)
        probabilities = adapter(inputs).softmax(dim=-1)
        replacements = probabilities.to(digits.dtype) @ digits
    return native.index_copy(0, torch.tensor(positions, device=device), replacements.to(native.dtype))


def _training_counts(path):
    counts = Counter()
    digest = sha256()
    objects = 0
    with Path(path).open('rb') as stream:
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            obj = json.loads(line, parse_float=Decimal)['obj']
            _, mapped = coefficient_object(obj)
            counts.update(abs(v) for v in _values(mapped) if v is not None)
            objects += 1
    if not counts:
        raise ValueError('training data has no observed numeric coefficients')
    samples = Counter()
    for magnitude, count in counts.items():
        for digit, divisor in zip(str(magnitude), _divisors(magnitude), strict=True):
            samples[_phase(magnitude, divisor), int(digit)] += count
    return samples, dict(train_sha256=digest.hexdigest(), objects=objects,
                         observed_coefficients=counts.total(), digit_positions=samples.total())


def _fit(samples, seed):
    # Aggregate identical examples with their exact multiplicity. Each optimizer
    # step still sees every observed digit of every numeric coefficient.
    phases, labels = zip(*samples)
    features = _fourier(torch.tensor(phases, dtype=torch.float64, device='cpu'))
    labels = torch.tensor(labels, dtype=torch.long, device='cpu')
    frequencies = torch.tensor(list(samples.values()), dtype=torch.float64, device='cpu')
    frequencies /= frequencies.sum()
    torch.random.default_generator.manual_seed(seed)
    codec = PlaceCodec()
    optimizer = torch.optim.LBFGS(codec.parameters(), max_iter=MAX_ITER, max_eval=2 * MAX_ITER,
                                  line_search_fn='strong_wolfe', tolerance_grad=1e-12,
                                  tolerance_change=1e-15)

    def objective():
        optimizer.zero_grad()
        losses = F.cross_entropy(codec.linear(features), labels, reduction='none')
        loss = losses @ frequencies + L2 * codec.linear.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    with torch.no_grad():
        log_probs = codec.linear(features).log_softmax(dim=-1)
        accuracy = (log_probs.argmax(dim=-1) == labels).double() @ frequencies
        entropy = -(log_probs.exp() * log_probs).sum(dim=-1) @ frequencies
    return codec, dict(train_digit_accuracy=accuracy.item(), train_entropy_nats=entropy.item())


def fit_places(train, out, seed=SEED):
    """Fit the spelling map on train objects alone, without a tokenizer or Qwen weights."""
    from scripts.qwen_sense_train import save_weights, write_json

    samples, source = _training_counts(train)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            codec, metrics = _fit(samples, seed)
    finally:
        torch.set_num_threads(threads)
    settings = dict(seed=seed, harmonics=[1], optimizer='full-batch L-BFGS', max_iter=MAX_ITER,
                    max_eval=2 * MAX_ITER, l2=L2, dtype='float64', threads=1)
    summary = dict(format=FORMAT, base=MODEL_9B, revision=REVISIONS[MODEL_9B],
                   settings=settings, **source, **metrics)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_weights(out / 'codec.pt', dict(**summary, weights=codec.state_dict()))
    write_json(out / 'summary.json', summary)
    return summary


def load_places(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if (state['format'], state['base'], state['revision']) != (FORMAT, MODEL_9B, REVISIONS[MODEL_9B]):
        raise ValueError('incompatible decimal codec format or Qwen base revision')
    with torch.random.fork_rng(devices=[]):
        codec = PlaceCodec()
    codec.load_state_dict(state['weights'])
    return codec.to(device).requires_grad_(False).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    print(json.dumps(fit_places(args.train, args.out, args.seed), allow_nan=False))


if __name__ == '__main__':
    main()
