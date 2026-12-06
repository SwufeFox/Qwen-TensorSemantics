"""CPU audit of source values and decoder input layouts, independent of task labels."""
import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import struct

import torch

from scripts.qwen_expression_pack import checked_tokenizer
from scripts.qwen_perception_interface import ObjectAdapter, layout_embeddings, load_adapter, object_layout
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scalar_text(value):
    if value is None:
        return 'null'
    require(type(value) in (float, int) and math.isfinite(value), 'invalid source number')
    return '0' if value == 0 else str(value).removesuffix('.0')


def audit_object(obj, tokenizer, before, interval=None):
    dates, assets = obj['dates'], obj['assets']
    matrix = obj['kind'] == 'matrix'
    legend = ('Each cell is a scalar.' if matrix else
              'Each cell is an unordered multiset. Repeated members count. [] is empty.')
    quote = lambda text: json.dumps(text, ensure_ascii=False)
    header = (f'{before}Field: {quote(obj["field"])}. Unit: {quote(obj["unit"])}. {legend} '
              'null means missing. ? means the evidence was withheld. '
              'Rows are dates. Columns are the following assets in order.\nDate | '
              + ' | '.join(map(quote, assets)) + ' |')
    counts = Counter(objects=1, cells=len(dates) * len(assets), observed=0, missing=0,
                     observed_zero=0, empty_cells=0, float32_roundoff=0, numeric_positions=0)
    if interval is not None:
        counts['outside_knot_interval'] = 0
    max_error = 0.0

    @lru_cache(maxsize=2048)
    def decode(ids):
        return tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)

    for arm in ('text', 'soft', 'blank'):
        layout = object_layout(obj, tokenizer, arm, before)
        require(layout.shape == (len(dates), len(assets)), 'axis shape mismatch')
        require(len(layout.boundaries) == counts['cells'], 'cell boundary count mismatch')
        require(len(layout.slots) == len(layout.raw) == len(layout.observed) == len(layout.cell_ids),
                'numeric metadata length mismatch')
        pos = member = 0
        for r, row in enumerate(obj['values']):
            for c, cell in enumerate(row):
                index = r * len(assets) + c
                end = layout.boundaries[index] + 1
                expected = header if index == 0 else ''
                if c == 0:
                    expected += '\n' + dates[r] + ' | '
                members = [cell] if matrix else sorted(cell, key=lambda x: (x is None, x or 0, type(x) is float))
                if arm == 'blank':
                    expected += '?'
                else:
                    if not matrix:
                        expected += '['
                    for j, value in enumerate(members):
                        if j:
                            expected += ', '
                        text = scalar_text(value)
                        if arm == 'text':
                            expected += text
                            continue
                        if value is None:
                            expected += 'null'
                        require(member < len(layout.slots), 'missing numeric slot')
                        slot = layout.slots[member]
                        require(pos <= slot and slot + 2 <= end and layout.ids[slot:slot+2] == [0, 0],
                                'invalid numeric slot positions')
                        require(decode(tuple(layout.ids[pos:slot])) == expected, 'soft slot placement mismatch')
                        require(layout.cell_ids[member] == index and layout.observed[member] is (value is not None)
                                and layout.raw[member] == (0 if value is None else value), 'numeric source mismatch')
                        if value is None:
                            counts['missing'] += 1
                        else:
                            counts['observed'] += 1
                            counts['observed_zero'] += value == 0
                            rounded, = struct.unpack('f', struct.pack('f', layout.raw[member]))
                            require(math.isfinite(rounded), 'source overflows adapter float32 input')
                            counts['float32_roundoff'] += rounded != value
                            # Subtract as integers for large integer source values.
                            error = abs(int(rounded) - value) if type(value) is int else abs(rounded - value)
                            max_error = max(max_error, error)
                            if interval is not None:
                                counts['outside_knot_interval'] += not interval[0] <= value <= interval[1]
                        expected = ''
                        pos = slot + 2
                        member += 1
                    if not matrix:
                        expected += ']'
                    if arm == 'soft' and not members:
                        counts['empty_cells'] += 1
                require(pos <= end <= len(layout.ids) and decode(tuple(layout.ids[pos:end])) == expected + ' |',
                        f'{arm} reconstruction mismatch at row {r}, column {c}')
                pos = end
        require(pos == len(layout.ids) and member == len(layout.slots), 'trailing positions or slots')
        counts[f'{arm}_positions'] = pos
        if arm == 'soft':
            counts['numeric_positions'] = 2 * member
    return counts, max_error


class ProbeEmbedding(torch.nn.Module):
    """The renderer reads weight dtype/device. Native embeddings never enter a numeric pair."""
    def __init__(self, width):
        super().__init__()
        self.register_buffer('weight', torch.zeros(1, width, dtype=torch.bfloat16))

    def forward(self, ids):
        return self.weight.expand(len(ids), -1)


@torch.inference_mode()
def probe_slots(adapter, tokenizer, before):
    literal = getattr(adapter, 'literal', adapter)
    embedding = ProbeEmbedding(literal.table.shape[-1])
    values = [None, 0, -1, 1, 0.01, 0.010001]
    pairs = []
    for value in values:
        obj = dict(kind='matrix', dates=['d1', 'd2'], assets=['A', 'B'], field='return', unit='pp',
                   values=[[value, 2], [-2, 3]])
        layout = object_layout(obj, tokenizer, 'soft', before)
        rendered = layout_embeddings(layout, embedding, adapter)
        slot = layout.slots[0]
        pair = rendered[slot:slot+2].clone()
        require(torch.isfinite(pair).all().item(), 'nonfinite BF16 probe pair')
        pairs.append(pair)
    collisions = [[values[i], values[j]] for i in range(len(values)) for j in range(i)
                  if torch.equal(pairs[i], pairs[j])]
    return dict(values=values, context=[["probe", 2], [-2, 3]], collisions=collisions,
                zero_and_missing_distinct=not torch.equal(pairs[0], pairs[1]),
                limitation='Exact BF16 pair equality at one cell with fixed neighbors. Other inputs may collide. '
                           'Native null markers are excluded. Decoder use or numerical accuracy is unmeasured.')


@torch.inference_mode()
def measure_resolution(adapter):
    """Change only the center of a constant 5-by-3 matrix and measure its two BF16 slots."""
    observed = torch.ones(15, dtype=torch.bool)
    cells = torch.arange(15)

    def center_pair(values):
        pairs = adapter(values, observed, cells, (5, 3)) if isinstance(adapter, ObjectAdapter) else adapter(values, observed)
        return pairs[7].bfloat16().float().flatten()

    rows = []
    for level in (-4.5, -1., 0., 1., 4.5):
        base = torch.full((15,), level, dtype=torch.float32)
        original = center_pair(base)
        norm = original.norm().item()
        for tick in (.01, .1, 1.):
            changed = base.clone()
            changed[7] += tick
            moved = center_pair(changed)
            difference = moved - original
            cosine = torch.nn.functional.cosine_similarity(moved, original, dim=0).item() if norm and moved.any() else None
            rows.append(dict(baseline=level, increment=tick, changed_components=difference.count_nonzero().item(),
                             total=difference.numel(), l2_relative_to_original=difference.norm().item() / norm if norm else None,
                             cosine_distance=None if cosine is None else 1 - cosine))
    return rows


@torch.inference_mode()
def audit_places(obj, codec):
    from scripts.qwen_perception_places import coefficient_object
    power, encoded = coefficient_object(obj)
    require(all(encoded[k] == obj[k] for k in ('kind', 'dates', 'assets', 'field', 'unit')), 'fixed-point axes changed')
    scale = Fraction(10) ** power
    phases, targets, spans = [], [], []
    for row, integers in zip(obj['values'], encoded['values'], strict=True):
        for cell, coefficients in zip(row, integers, strict=True):
            source = [cell] if obj['kind'] == 'matrix' else cell
            coded = [coefficients] if obj['kind'] == 'matrix' else coefficients
            for raw, number in zip(source, coded, strict=True):
                if raw is None:
                    require(number is None, 'fixed-point visibility changed')
                    continue
                require(Fraction(str(raw)) == number * scale, 'fixed-point source reconstruction failed')
                magnitude = abs(number)
                spelling = str(magnitude)
                start = len(targets)
                for place, char in enumerate(spelling):
                    period = 10 ** (len(spelling) - place)
                    phases.append((2 * (magnitude % period) + 1) / (2 * period))
                    targets.append(int(char))
                spans.append((start, len(targets)))
    correct = []
    if phases:
        predictions = codec(torch.tensor(phases, dtype=codec.linear.weight.dtype)).argmax(dim=-1).tolist()
        correct = [actual == wanted for actual, wanted in zip(predictions, targets, strict=True)]
    return dict(exact_fixed_point_values=len(spans), digit_positions=len(targets), correct_argmax_digits=sum(correct),
                correct_argmax_coefficients=sum(all(correct[a:b]) for a, b in spans))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer-dir', type=Path, required=True)
    parser.add_argument('--objects', type=Path, action='append', required=True)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--codec', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    tokenizer = checked_tokenizer(args.tokenizer_dir)
    before, _ = chat_frame(tokenizer)
    report = dict(base=MODEL_9B, revision=REVISIONS[MODEL_9B], splits=[],
                  position_scope='Complete object_layout token positions including chat preamble and header.')
    interval = None
    if args.adapter:
        adapter = load_adapter(args.adapter)
        knots = getattr(adapter, 'literal', adapter).knots
        interval = [knots[0].item(), knots[-1].item()]
        with args.adapter.open('rb') as src:
            report['adapter_sha256'] = hashlib.file_digest(src, 'sha256').hexdigest()
        report['literal_knot_interval'] = interval
        report['bf16_probe'] = probe_slots(adapter, tokenizer, before)
        report['center_cell_bf16_resolution'] = measure_resolution(adapter)
    codec = None
    if args.codec:
        from scripts.qwen_perception_places import load_places
        codec = load_places(args.codec, 'cpu')
        with args.codec.open('rb') as src:
            report['codec_sha256'] = hashlib.file_digest(src, 'sha256').hexdigest()
        report['coefficient_scope'] = 'Exact decimal reconstruction and digit-mixture argmax; Qwen receives the soft mixture.'
    for path in args.objects:
        counts = Counter()
        max_error = 0.0
        digest = hashlib.sha256()
        with path.open('rb') as src:
            for line_number, line in enumerate(src, 1):
                digest.update(line)
                try:
                    obj = json.loads(line)['obj']
                    local, error = audit_object(obj, tokenizer, before, interval)
                    if codec is not None:
                        local.update(audit_places(obj, codec))
                except (ValueError, KeyError, TypeError, OverflowError) as exc:
                    raise ValueError(f'{path}:{line_number}: {exc}') from exc
                counts.update(local)
                max_error = max(max_error, error)
        require(counts['objects'] > 0, f'empty object file {path}')
        report['splits'].append(dict(file=str(path), sha256=digest.hexdigest(), **counts,
                                     max_abs_float32_roundoff=max_error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
