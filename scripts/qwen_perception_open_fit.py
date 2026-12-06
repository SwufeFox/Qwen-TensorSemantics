"""Distill one native-text observation across two matched views of a training object."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from scripts.qwen_market_preflight import digest
from scripts.qwen_perception_data import shuffle_observed_values
from scripts.qwen_perception_fit import FIT, observe, schedule, training_pool
from scripts.qwen_perception_interface import FORMAT, ObjectAdapter, layout_embeddings, load_adapter, object_layout
from tensor_semantics.qwen import MODEL_9B, REVISIONS, chat_frame, load_qwen, model_runtime, model_source


PROMPT = ('Describe a meaningful pattern in these measurements and support it with specific evidence. '
          'Begin with your observation.')
MAX_NEW_TOKENS = 48
DELTA_THRESHOLD = 0.25


def paired_schedule(pool, steps, seed):
    for step, row, obj, _ in schedule(pool, steps, seed):
        # The inherited order is matrix, matrix, set, set.
        yield step, row, obj, ('original' if step % 2 else 'shuffled'), seed + step * 1000003


def token_log_probs(logits, labels):
    """Each logit row follows the common caption prefix labels[:i]."""
    return -F.cross_entropy(logits, labels, reduction='none')


def signed_contrast(student_anchor, student_other, teacher_anchor, teacher_other):
    student_delta = student_anchor - student_other
    teacher_delta = teacher_anchor - teacher_other
    return F.smooth_l1_loss(student_delta, teacher_delta, beta=1.), student_delta, teacher_delta


def view_terms(lm, adapter, embedding, native, soft, suffix, labels, *, recompute):
    device = labels.device
    with torch.no_grad():
        logits, teacher_cells = observe(lm, layout_embeddings(native, embedding), suffix, labels,
                                        torch.tensor(native.boundaries, device=device), student=False)
        teacher_token = token_log_probs(logits, labels)
        teacher_log = F.log_softmax(logits.div_(FIT.temperature), dim=-1)
        del logits
    boundaries = torch.tensor(soft.boundaries, device=device)

    def student_terms(payload):
        logits, cells = observe(lm, payload, suffix, labels, boundaries, student=True)
        state = (1 - F.cosine_similarity(cells.float(), teacher_cells.float(), dim=-1)).mean()
        kl = F.kl_div(F.log_softmax(logits / FIT.temperature, dim=-1), teacher_log,
                      reduction='batchmean', log_target=True)
        return state, kl, token_log_probs(logits, labels)

    payload = layout_embeddings(soft, embedding, adapter)
    # Retain only the first payload and reduced outputs while differentiating the other view.
    terms = (checkpoint(student_terms, payload, use_reentrant=True, preserve_rng_state=False)
             if recompute else student_terms(payload))
    return *terms, teacher_token


def training_step(lm, adapter, tokenizer, before, suffix, obj, active_view, shuffle_seed, contrast_weight):
    embedding = lm.get_input_embeddings()
    shuffled = shuffle_observed_values(obj, random.Random(shuffle_seed))
    views = (obj, shuffled) if active_view == 'original' else (shuffled, obj)
    native = [object_layout(view, tokenizer, 'text', before) for view in views]
    soft = [object_layout(view, tokenizer, 'soft', before, adapter=adapter) for view in views]
    prompt = torch.cat((torch.tensor(native[0].ids, device=suffix.device), suffix))[None]
    with torch.no_grad():
        sequence = lm.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
                               num_beams=1, max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.eos_token_id,
                               use_cache=True, logits_to_keep=1, return_dict_in_generate=False, output_scores=False)
        labels = sequence[0, prompt.shape[1]:]  # Keep a generated EOS in every teacher-forced prefix.
    anchor, other = [view_terms(lm, adapter, embedding, text, numeric, suffix, labels, recompute=(i == 0))
                     for i, (text, numeric) in enumerate(zip(native, soft, strict=True))]
    state = (anchor[0] + other[0]) * 0.5
    kl = (anchor[1] + other[1]) * 0.5
    common = FIT.state_weight * state + FIT.kl_weight * FIT.temperature**2 * kl
    contrast, student_delta, teacher_delta = signed_contrast(anchor[2], other[2], anchor[3], other[3])
    loss = common + contrast_weight * contrast
    loss.backward()
    return dict(task='open', active_view=active_view, shuffle_seed=shuffle_seed, teacher_token_ids=labels.tolist(),
                target_tokens=labels.numel(), native_object_tokens=sum(len(x.ids) for x in native),
                soft_object_tokens=sum(len(x.ids) for x in soft), cell_state_loss=state.item(), kl=kl.item(),
                common_loss=common.item(), contrast_loss=contrast.item(), loss=loss.item(),
                teacher_delta_tokens_ge_025=teacher_delta.abs().ge(DELTA_THRESHOLD).sum().item(),
                teacher_mean_abs_delta=teacher_delta.abs().mean().item(),
                student_mean_abs_delta=student_delta.detach().abs().mean().item())


def base_identity(source):
    revision = REVISIONS[MODEL_9B]
    if source == MODEL_9B:
        return dict(revision=revision)
    root = Path(source)
    if re.fullmatch('[a-f0-9]{40}', root.name) and root.name != revision:
        raise ValueError('base9 snapshot revision differs from the pinned base')
    # Colab also accepts an unpacked local snapshot whose directory name carries no revision.
    files = {p.name: digest(p) for p in sorted(root.iterdir())
             if p.is_file() and p.suffix in {'.safetensors', '.json', '.model', '.txt', '.jinja'}}
    if not any(name.endswith('.safetensors') for name in files):
        raise ValueError('expected local base9 safetensors')
    return dict(revision=revision, base_sha256=sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())


def run(args):
    from transformers import AutoTokenizer
    from scripts.qwen_market_ranker import MARKET_LAYERS
    from scripts.qwen_reader_attribution import without_adapters
    from scripts.qwen_sense_train import lr_factor, save_weights, write_json

    if args.steps <= 0:
        raise ValueError('steps must be positive')
    began = perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    resume_path = args.out / 'checkpoint.pt'
    if resume_path.exists() and not args.resume:
        raise FileExistsError('checkpoint.pt exists; pass --resume to continue its schedule')
    source = model_source(args.base9, MODEL_9B)
    config = dict(format=FORMAT, base=MODEL_9B, **base_identity(source), initial_sha256=digest(args.initial),
                  train_sha256=digest(args.train), steps=args.steps, seed=args.seed, objective=args.objective,
                  prompt=PROMPT, max_new_tokens=MAX_NEW_TOKENS, contrast_weight=int(args.objective == 'contrast'),
                  contrast_beta=1., delta_threshold=DELTA_THRESHOLD, state_layer=FIT.state_layer,
                  temperature=FIT.temperature, kl_weight=FIT.kl_weight, state_weight=FIT.state_weight,
                  lr=FIT.lr, warmup=FIT.warmup, grad_clip=FIT.grad_clip, max_cells=FIT.max_cells,
                  max_members=FIT.max_members, schedule='matrix, matrix, set, set; shuffled epochs by kind',
                  orientation='original anchor on odd steps, shuffled anchor on even steps',
                  shuffle_seed_rule='seed + step * 1000003', optimizer_name='AdamW, zero weight decay',
                  lr_schedule='linear warmup then cosine to 15%', checkpoint_selection='fixed final step')
    state = torch.load(resume_path, map_location='cpu', weights_only=True) if args.resume else None
    pool, excluded = training_pool(args.train)
    torch.manual_seed(args.seed)
    device = torch.device('cuda')
    torch.cuda.reset_peak_memory_stats(device)
    adapter = load_adapter(args.initial, 'cpu')
    if not isinstance(adapter, ObjectAdapter):
        raise ValueError('--initial requires a complete trained ObjectAdapter')
    if adapter.field_frame != 'raw':
        config['field_frame'] = adapter.field_frame
    if state is not None:
        saved_config = {k: v for k, v in state.items() if k not in {'step', 'adapter', 'optimizer', 'trace'}}
        if saved_config != config:
            raise ValueError('resume requires identical base, initializer, data, schedule and objective configuration')
    trace = []
    if state is not None:
        adapter.load_state_dict(state.pop('adapter'), strict=True)
        trace = state.pop('trace')
        if len(trace) != state['step'] or not 0 < len(trace) <= args.steps:
            raise ValueError('inconsistent checkpoint trace and optimizer step')
    adapter.to(device).requires_grad_(True).train()
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=FIT.lr, weight_decay=0.)
    if state is not None:
        optimizer.load_state_dict(state.pop('optimizer'))
        del state
    tokenizer = AutoTokenizer.from_pretrained(source, revision=config['revision'], use_fast=True)
    before, after = chat_frame(tokenizer)
    suffix = torch.tensor(tokenizer('\n' + PROMPT + after, add_special_tokens=False)['input_ids'], device=device)
    lm = load_qwen(source, config['revision'], device, MARKET_LAYERS, False,
                   attention_lora=True).requires_grad_(False).eval()
    if not all(layer.gradient_checkpointing for layer in lm.model.layers):
        raise RuntimeError('decoder gradient checkpointing is required')
    if lm.get_output_embeddings().weight.data_ptr() == lm.get_input_embeddings().weight.data_ptr():
        raise RuntimeError('expected the independently trained 9B output head')
    frozen_parameters = sum(p.numel() for p in lm.parameters())
    write_json(args.out / 'config.json', dict(**config, eligible_rows={k: len(v) for k, v in pool.items()},
               excluded_rows=excluded, source=source, frozen_lm_parameters=frozen_parameters,
               trainable_lm_parameters=0, optimized_parameters={n: p.numel() for n, p in adapter.named_parameters()}))
    observations = args.out / 'train.jsonl'
    observations.write_text(''.join(json.dumps(r, allow_nan=False) + '\n' for r in trace), encoding='utf-8')
    with without_adapters(lm), observations.open('a', encoding='utf-8') as log:
        if any(p.requires_grad for p in lm.parameters()):
            raise RuntimeError('all Qwen parameters must be frozen')
        for step, row, obj, active_view, shuffle_seed in paired_schedule(pool, args.steps, args.seed):
            if step <= len(trace):
                continue
            t0 = perf_counter()
            lr = FIT.lr * lr_factor(step, args.steps, FIT.warmup)
            optimizer.param_groups[0]['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            record = training_step(lm, adapter, tokenizer, before, suffix, obj, active_view,
                                   shuffle_seed, config['contrast_weight'])
            grad = torch.nn.utils.clip_grad_norm_(adapter.parameters(), FIT.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                norm = torch.linalg.vector_norm(torch.stack([p.norm() for p in adapter.parameters()])).item()
            record.update(step=step, row=row, kind=obj['kind'], shape=[len(obj['dates']), len(obj['assets'])],
                          lr=lr, parameter_norm=norm, grad_norm_before_clip=grad.item(), seconds=perf_counter() - t0,
                          peak_cuda_bytes=torch.cuda.max_memory_allocated(device))
            trace.append(record)
            line = json.dumps(record, allow_nan=False)
            log.write(line + '\n')
            log.flush()
            print('PERCEPTION_OPEN_FIT', line, flush=True)
            if step == 1 or step % FIT.checkpoint_every == 0 or step == args.steps:
                weights = {k: v.detach().cpu() for k, v in adapter.state_dict().items()}
                save_weights(resume_path, dict(**config, step=step, adapter=weights,
                                              optimizer=optimizer.state_dict(), trace=trace))
    final = args.out / 'adapter.pt'
    save_weights(final, dict(**config, step=args.steps, adapter={k: v.detach().cpu() for k, v in adapter.state_dict().items()}))
    summary = dict(**config, adapter_sha256=digest(final), optimizer_steps=len(trace),
                   kind_counts=dict(Counter(r['kind'] for r in trace)), target_tokens=sum(r['target_tokens'] for r in trace),
                   native_tokens=sum(r['native_object_tokens'] for r in trace),
                   soft_tokens=sum(r['soft_object_tokens'] for r in trace), task_counts={'open': len(trace)},
                   teacher_delta_tokens_ge_025=sum(r['teacher_delta_tokens_ge_025'] for r in trace),
                   peak_cuda_allocated_bytes=max(r['peak_cuda_bytes'] for r in trace),
                   fit_seconds=sum(r['seconds'] for r in trace), last_invocation_seconds=perf_counter() - began,
                   runtime=model_runtime(MODEL_9B, device))
    write_json(args.out / 'summary.json', summary)
    print('PERCEPTION_COMPLETE', summary['adapter_sha256'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base9', required=True)
    parser.add_argument('--initial', type=Path, required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=96)
    parser.add_argument('--seed', type=int, default=749)
    parser.add_argument('--objective', choices=('absolute', 'contrast'), required=True)
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
