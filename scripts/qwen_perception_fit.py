"""Fit a question-independent numerical interface with a single frozen Qwen3.5-9B.

Every update aligns the native and soft object states at *every* cell boundary.
Readback updates reconstruct up to three random coordinates. Open-description
updates distil the native LM's distribution along its own short greedy response.
The only training record field used for either teacher or student is the raw obj.
"""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import random
import re
from time import perf_counter

import torch
from torch.nn import functional as F

from scripts.qwen_perception_interface import (DECIMAL_FRAME, FORMAT, LITERAL_CHECKPOINT, ObjectAdapter,
                                               cell_text, layout_embeddings, load_adapter, object_layout,
                                               set_field_frame)
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame, load_qwen, model_runtime, model_source

HISTORICAL_SHA256 = 'ad06563cfaacaa230e75d5919a51196642db9528cd853820b6118cf3332adc03'
OPEN_PROMPTS = (
    'Describe the observations in this table in your own words.',
    'What stands out to you in these measurements?',
    'Explain what this collection of measurements shows.',
    'Write a short description of the data for someone who cannot see the table.',
)


@dataclass(frozen=True)
class Fit:
    lr: float = 0.0003
    warmup: int = 8
    temperature: float = 2.
    kl_weight: float = 0.5
    state_weight: float = 1.
    ce_weight: float = 1.
    state_layer: int = 7
    coordinates: int = 3
    open_tokens: int = 12
    max_cells: int = 96
    max_members: int = 144
    checkpoint_every: int = 16
    grad_clip: float = 1.


FIT = Fit()


def training_pool(path, *, exact=False):
    """Size is the only eligibility filter. Retain whole objects and original row indices."""
    pool = {'matrix': [], 'set': []}
    excluded = Counter()
    with path.open(encoding='utf-8') as source:
        for index, line in enumerate(source, start=1):
            record = json.loads(line, parse_float=Decimal if exact else float)
            obj = record.get('obj', record)
            kind = obj['kind']
            cells = len(obj['dates']) * len(obj['assets'])
            members = cells if kind == 'matrix' else sum(len(cell) for row in obj['values'] for cell in row)
            if 0 < cells <= FIT.max_cells and 0 < members <= FIT.max_members:
                pool[kind].append((index, obj))
            else:
                excluded[kind] += 1
    if not all(pool.values()):
        raise ValueError('train file needs eligible matrix and set objects')
    return pool, dict(excluded)


def unit_offsets(pool):
    offsets = {}
    for rows in pool.values():
        for source_row, obj in rows:
            by_value = offsets.setdefault(obj['unit'], {})
            for row in obj['values']:
                for cell in row:
                    for value in ((cell,) if obj['kind'] == 'matrix' else cell):
                        if value is not None and Decimal(value).is_finite():
                            by_value.setdefault(value, source_row)
    return {unit: tuple(values.items()) for unit, values in offsets.items()}


def step_object(obj, offsets, seed, step):
    transform = {'kind': 'none'}
    if offsets is None:
        return obj, transform
    if (step - 1) // 4 % 2 == 0:
        rng = random.Random(f'affine/{seed}/{step}')
        exponent = rng.choice((-2, -1, 0, 1))
        choices = offsets[obj['unit']]
        if not choices:
            raise ValueError(f'no finite training offset for unit {obj["unit"]!r}')
        offset, source_row = rng.choice(choices)
        scale = Fraction(10) ** exponent
        shift = Fraction(offset)
        transform = dict(kind='affine', exponent=exponent, offset=str(offset), source_row=source_row)

        def convert(x):
            return None if x is None else float(Fraction(x) * scale + shift)
    else:
        def convert(x):
            return float(x) if isinstance(x, Decimal) else x

    def cell_value(cell):
        return convert(cell) if obj['kind'] == 'matrix' else [convert(x) for x in cell]

    return dict(obj, values=[[cell_value(cell) for cell in row] for row in obj['values']]), transform


def initial_adapter(path, device, initial_hash):
    adapter = load_adapter(path, device)
    if isinstance(adapter, ObjectAdapter):
        return adapter
    if initial_hash != HISTORICAL_SHA256:
        raise ValueError('literal initializer must be the archived seed741 adapter')
    return ObjectAdapter(adapter)


def schedule(pool, steps, seed):
    # Separate streams so coordinate and task choices cannot change object selection.
    permutations = {k: [] for k in pool}
    shuffles = {k: random.Random(seed + i) for i, k in enumerate(pool)}
    for step in range(1, steps + 1):
        kind = ('matrix', 'matrix', 'set', 'set')[(step - 1) % 4]
        if not permutations[kind]:
            permutations[kind] = list(range(len(pool[kind])))
            shuffles[kind].shuffle(permutations[kind])
        row, obj = pool[kind][permutations[kind].pop()]
        yield step, row, obj, ('readback' if step % 2 else 'open')


def readback(obj, rng):
    dates, assets = obj['dates'], obj['assets']
    n = len(dates) * len(assets)
    coordinates = [divmod(i, len(assets)) for i in rng.sample(range(n), min(FIT.coordinates, n))]
    keys = [f'{dates[r]} / {json.dumps(assets[c], ensure_ascii=False)}' for r, c in coordinates]
    values = [cell_text(obj['values'][r][c], obj['kind']) for r, c in coordinates]
    prompt = ('Copy the cells at these date / asset coordinates in the order requested. '
              'Reply with a JSON array.\n' + '\n'.join(keys))
    return prompt, '[' + ', '.join(values) + ']', coordinates


def observe(lm, payload, suffix, labels, boundaries, *, student):
    """Project only completion states through the 9B model's separate trained LM head."""
    embedding = lm.get_input_embeddings()
    tokens = torch.cat((suffix, labels[:-1]))
    inputs = torch.cat((payload, embedding(tokens)), dim=0).unsqueeze(0)
    layers = lm.model.layers
    captured = []

    def capture(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden)

    hook = layers[FIT.state_layer].register_forward_hook(capture)
    try:
        if student:
            # HF checkpoints individual decoder blocks in train mode. Children keep
            # their eval behavior, including any dropout in the frozen backbone.
            for layer in layers:
                layer.training = True
        hidden = lm.model(inputs_embeds=inputs, use_cache=False).last_hidden_state
    finally:
        if student:
            for layer in layers:
                layer.training = False
        hook.remove()
    logits = lm.get_output_embeddings()(hidden[0, -labels.numel():]).float()
    return logits, captured[0][0].index_select(0, boundaries)


def training_step(lm, adapter, tokenizer, before, after, obj, task, rng):
    embedding = lm.get_input_embeddings()
    device = embedding.weight.device

    def ids(values):
        return torch.tensor(values, device=device, dtype=torch.long)

    def tokenize(text):
        return ids(tokenizer(text, add_special_tokens=False)['input_ids'])

    native = object_layout(obj, tokenizer, 'text', before)
    soft = object_layout(obj, tokenizer, 'soft', before, adapter=adapter)
    coordinates = []
    if task == 'readback':
        question, target, coordinates = readback(obj, rng)
    else:
        question = rng.choice(OPEN_PROMPTS)
    suffix = tokenize('\n' + question + after)
    with torch.no_grad():
        if task == 'readback':
            labels = tokenize(target)
        else:
            prompt = torch.cat((ids(native.ids), suffix))[None]
            # Only native-text Qwen produces pseudo-targets. Do not use any hand-
            # computed fact or training caption. Generation projects the last state.
            generated = lm.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                    do_sample=False, num_beams=1, max_new_tokens=FIT.open_tokens,
                                    pad_token_id=tokenizer.eos_token_id, use_cache=True,
                                    logits_to_keep=1, return_dict_in_generate=False, output_scores=False)
            labels = generated[0, prompt.shape[1]:]
        teacher, teacher_cells = observe(lm, layout_embeddings(native, embedding), suffix, labels,
                                         ids(native.boundaries), student=False)
        teacher_log = F.log_softmax(teacher / FIT.temperature, dim=-1)
    del teacher
    logits, cells = observe(lm, layout_embeddings(soft, embedding, adapter), suffix, labels,
                            ids(soft.boundaries), student=True)
    state_loss = (1 - F.cosine_similarity(cells.float(), teacher_cells.float(), dim=-1)).mean()
    kl = F.kl_div(F.log_softmax(logits / FIT.temperature, dim=-1), teacher_log,
                  reduction='batchmean', log_target=True)
    loss = FIT.state_weight * state_loss + FIT.kl_weight * FIT.temperature**2 * kl
    ce = None
    if task == 'readback':
        ce = F.cross_entropy(logits, labels)
        loss = loss + FIT.ce_weight * ce
    loss.backward()
    return dict(task=task, coordinates=coordinates, ce=None if ce is None else ce.item(), kl=kl.item(),
                cell_state_loss=state_loss.item(), loss=loss.item(), native_object_tokens=len(native.ids),
                soft_object_tokens=len(soft.ids), target_tokens=labels.numel(), suffix_tokens=suffix.numel(),
                cells=len(soft.boundaries), scalar_slots=len(soft.raw), observed_scalars=sum(soft.observed))


def run(args):
    from transformers import AutoTokenizer
    from scripts.qwen_market_preflight import digest
    from scripts.qwen_market_ranker import MARKET_LAYERS
    from scripts.qwen_reader_attribution import without_adapters
    from scripts.qwen_sense_train import lr_factor, save_weights, write_json

    if not 0 < args.steps:
        raise ValueError('steps must be positive')
    began = perf_counter()
    initial_hash = digest(args.initial)
    affine = args.scale_augmentation == 'affine'
    if affine and args.steps % 8:
        raise ValueError('balanced affine schedules require a multiple of eight steps')
    pool, excluded = training_pool(args.train, exact=affine)
    offsets = unit_offsets(pool) if affine else None
    config = dict(format=FORMAT, base=MODEL_9B, revision=REVISIONS[MODEL_9B], initial_sha256=initial_hash,
                  train_sha256=digest(args.train), steps=args.steps, seed=args.seed, fit=asdict(FIT),
                  scale_augmentation=args.scale_augmentation)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / 'checkpoint.pt'
    if checkpoint.exists() and not args.resume:
        raise FileExistsError('checkpoint.pt exists; pass --resume to continue its schedule')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True) if args.resume else None
    if state is not None and args.field_frame is not None and state.get('field_frame', 'raw') != args.field_frame:
        raise ValueError('resume requires the same field frame as the optimizer checkpoint')
    if state is not None and any(state.get(k, 'none' if k == 'scale_augmentation' else None) != v
                                 for k, v in config.items()):
        raise ValueError('resume requires identical base, initializer, data, seed, objective and total steps')
    source = model_source(args.base9, MODEL_9B)
    if re.fullmatch('[a-f0-9]{40}', Path(source).name) and Path(source).name != config['revision']:
        raise ValueError('base9 snapshot revision differs from the pinned base')
    device = torch.device('cuda')
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(source, revision=config['revision'], use_fast=True)
    before, after = chat_frame(tokenizer)
    lm = load_qwen(source, config['revision'], device, MARKET_LAYERS, False,
                   attention_lora=True).requires_grad_(False).eval()
    if not all(layer.gradient_checkpointing for layer in lm.model.layers):
        raise RuntimeError('decoder gradient checkpointing is required')
    if lm.get_output_embeddings().weight.data_ptr() == lm.get_input_embeddings().weight.data_ptr():
        raise RuntimeError('expected the independently trained 9B output head')
    adapter = (load_adapter(checkpoint, device) if state is not None
               else initial_adapter(args.initial, device, initial_hash)).requires_grad_(True).train()
    frame_mode = args.field_frame or getattr(adapter, 'field_frame', 'raw')
    set_field_frame(adapter, frame_mode)
    if frame_mode != 'raw':
        config['field_frame'] = frame_mode
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=FIT.lr, weight_decay=0.)
    start, trace = 0, []
    if state is not None:
        optimizer.load_state_dict(state['optimizer'])
        start, trace = state['step'], state['trace']
        del state
    observations = args.out / 'train.jsonl'
    # Drop only log records beyond the last fully committed optimizer checkpoint.
    observations.write_text(''.join(json.dumps(x, allow_nan=False) + '\n' for x in trace), encoding='utf-8')
    write_json(args.out / 'config.json', dict(**config, source=source, eligible_rows={k: len(v) for k, v in pool.items()},
               excluded_rows=excluded, object_order='shuffled epochs by kind; matrix, matrix, set, set',
               tasks='odd: raw readback; even: native open greedy response distribution',
               objective='every cell layer-7 cosine + 0.5*T^2*completion KL + readback-only token CE',
               open_prompts=OPEN_PROMPTS, checkpoint_selection='fixed final step',
               optimized_parameters={name: p.numel() for name, p in adapter.named_parameters()},
               frozen_lm_parameters=sum(p.numel() for p in lm.parameters()), optimizer='AdamW, zero weight decay',
               lr_schedule='linear warmup then cosine to 15%', lora='disabled', trainable_lm_parameters=0))
    with without_adapters(lm), observations.open('a', encoding='utf-8') as log:
        if any(p.requires_grad for p in lm.parameters()):
            raise RuntimeError('teacher and student backbone must be completely frozen')
        for step, row, obj, task in schedule(pool, args.steps, args.seed):
            if step <= start:
                continue
            t0 = perf_counter()
            lr = FIT.lr * lr_factor(step, args.steps, FIT.warmup)
            optimizer.param_groups[0]['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            obj, transform = step_object(obj, offsets, args.seed, step)
            record = training_step(lm, adapter, tokenizer, before, after, obj, task,
                                   random.Random(args.seed + step * 1000003))
            grad = torch.nn.utils.clip_grad_norm_(adapter.parameters(), FIT.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                norm = torch.linalg.vector_norm(torch.stack([p.norm() for p in adapter.parameters()])).item()
            record.update(step=step, row=row, kind=obj['kind'], shape=[len(obj['dates']), len(obj['assets'])],
                          lr=lr, grad_norm_before_clip=grad.item(), parameter_norm=norm,
                          seconds=perf_counter() - t0, peak_cuda_bytes=torch.cuda.max_memory_allocated(device))
            record.update(transform=transform, initial_sha256=initial_hash, train_sha256=config['train_sha256'])
            trace.append(record)
            encoded = json.dumps(record, allow_nan=False)
            log.write(encoded + '\n')
            log.flush()
            print('PERCEPTION_FIT', encoded, flush=True)
            if step == 1 or step % FIT.checkpoint_every == 0 or step == args.steps:
                weights = {k: v.detach().cpu() for k, v in adapter.state_dict().items()}
                payload = dict(**config, step=step, adapter=weights)
                save_weights(args.out / f'step-{step:06d}.pt', payload)
                save_weights(checkpoint, dict(**payload, optimizer=optimizer.state_dict(), trace=trace))
    # Also handles a restart between writing the last optimizer state and final export.
    final = args.out / 'adapter.pt'
    save_weights(final, dict(**config, step=args.steps, adapter={k: v.detach().cpu() for k, v in adapter.state_dict().items()}))
    summary = dict(**config, adapter_sha256=digest(final), optimizer_steps=len(trace),
                   native_tokens=sum(r['native_object_tokens'] for r in trace),
                   soft_tokens=sum(r['soft_object_tokens'] for r in trace), target_tokens=sum(r['target_tokens'] for r in trace),
                   kind_counts=dict(Counter(r['kind'] for r in trace)), task_counts=dict(Counter(r['task'] for r in trace)),
                   peak_cuda_allocated_bytes=max(r['peak_cuda_bytes'] for r in trace),
                   fit_seconds=sum(r['seconds'] for r in trace), last_invocation_seconds=perf_counter() - began,
                   runtime=model_runtime(MODEL_9B, device), checkpoint_selection='final fixed step')
    write_json(args.out / 'summary.json', summary)
    print('PERCEPTION_COMPLETE', summary['adapter_sha256'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base9', required=True)
    parser.add_argument('--initial', type=Path, default=LITERAL_CHECKPOINT)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=96)
    parser.add_argument('--seed', type=int, default=743)
    parser.add_argument('--scale-augmentation', choices=('none', 'affine'), default='none')
    parser.add_argument('--field-frame', choices=('raw', DECIMAL_FRAME), help='default: inherit the numerical checkpoint frame')
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
