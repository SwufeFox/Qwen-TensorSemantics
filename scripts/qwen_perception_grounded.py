"""Fit final-block Qwen LoRA on paired whole-object readbacks and descriptive captions."""
import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import random
import re
from time import perf_counter

import torch
from torch.nn import functional as F

from scripts.qwen_market_preflight import digest
from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_perception_data import train_caption
from scripts.qwen_perception_fit import HISTORICAL_SHA256, OPEN_PROMPTS, readback, schedule, training_pool
from scripts.qwen_perception_interface import FORMAT, layout_embeddings, load_adapter, object_layout
from scripts.qwen_sense_train import lr_factor, save_weights, write_json
from tensor_semantics.qwen import (ATTENTION_PROJECTIONS, LORA_ALPHA, LORA_PROJECTIONS, LORA_RANK,
                                   MODEL_9B, REVISIONS, chat_frame, load_qwen, model_source)

TRAIN_SHA = '122c6c297e66f63361cfe089145a5505dd0393e684f49f6578c4cadc87865d38'
REVISION = REVISIONS[MODEL_9B]


def _all_language_parameters(lm):
    details = lm.tensor_semantics_lora
    blocks = {'mlp': LORA_PROJECTIONS, 'self_attn': ATTENTION_PROJECTIONS['full_attention'][1]}
    targets = {f'model.layers.{i}.{block}.{proj}': LORA_RANK for i in MARKET_LAYERS
               for block, projections in blocks.items() for proj in projections}
    if (details['targets'] != targets or not details['attention_lora'] or
            details['alpha_over_rank'] != LORA_ALPHA / LORA_RANK):
        raise ValueError('incompatible attention LoRA layout')
    expected = {f'{target}.lora_{side}.default.weight' for target in targets for side in 'AB'}
    params = {k: v for k, v in lm.named_parameters() if '.lora_' in k}
    if params.keys() != expected:
        raise ValueError('incompatible LoRA parameter names')
    return params


def _block_prefix(layer):
    if type(layer) is not int or layer not in MARKET_LAYERS:
        raise ValueError(f'unsupported adapted Qwen block {layer!r}')
    return f'model.layers.{layer}.'


def language_parameters(lm, layer=MARKET_LAYERS[-1]):
    """Select one trainable block on a backbone with zero updates elsewhere."""
    prefix = _block_prefix(layer)
    params = _all_language_parameters(lm)
    for name, p in params.items():
        if '.lora_B.' in name and not name.startswith(prefix) and torch.count_nonzero(p).item():
            raise ValueError('unselected LoRA blocks must have zero update')
    return {k: v for k, v in params.items() if k.startswith(prefix)}


def _restore(lm, state, expected_numeric_sha):
    if state['base'] != MODEL_9B or state['revision'] != REVISION:
        raise ValueError('language base/revision mismatch')
    config = lm.config
    if (getattr(config, '_commit_hash', None) not in (None, REVISION) or
            config.hidden_size != 4096 or config.num_hidden_layers != 32):
        raise ValueError('loaded backbone differs from pinned Qwen')
    if not re.fullmatch('[a-f0-9]{64}', state['numeric_adapter_sha256']) or (
            expected_numeric_sha is not None and state['numeric_adapter_sha256'] != expected_numeric_sha):
        raise ValueError('numeric adapter hash mismatch')
    prefix = _block_prefix(state.get('language_layer', MARKET_LAYERS[-1]))
    all_params = _all_language_parameters(lm)
    params = {k: p for k, p in all_params.items() if k.startswith(prefix)}
    weights = state['language']
    if weights.keys() != params.keys() or any(weights[k].shape != p.shape or weights[k].dtype != p.dtype
                                              for k, p in params.items()):
        raise ValueError('incompatible saved language weights')
    modules = [lm.get_submodule(k) for k in lm.tensor_semantics_lora['targets']]
    if any(m.merged or list(m.active_adapters) != ['default'] for m in modules):
        raise ValueError('expected unmerged default adapters')
    with torch.no_grad():
        for k, p in all_params.items():
            if k in weights:
                p.copy_(weights[k])
            elif '.lora_B.' in k:
                p.zero_()
        for module in modules:
            module.enable_adapters(True)
    return lm.requires_grad_(False).eval()


def load_language(lm, path, *, expected_numeric_sha=None):
    """Install one complete trained block, replacing the previous language condition."""
    state = torch.load(path, weights_only=True, map_location='cpu')
    if set(state) - {'language_layer'} != {'base', 'revision', 'steps', 'numeric_adapter_sha256', 'language'} or not (
            type(state['steps']) is int and state['steps'] > 0):
        raise ValueError('expected final language export')
    return _restore(lm, state, expected_numeric_sha)


def supervision(obj, task, rng):
    """Shift every observed scalar by one offset; derive both targets with identical draws."""
    delta = rng.choice((-2.25, -1.25, 1.25, 2.25))

    def shift(v):
        return None if v is None else round(v + delta, 6)

    matrix = obj['kind'] == 'matrix'
    values = [[shift(cell) if matrix else [shift(v) for v in cell] for cell in row] for row in obj['values']]
    changed = dict(obj, values=values)
    prompt = rng.choice(OPEN_PROMPTS)
    style = rng.choice((0, 2, 3) if matrix else (0, 3))
    for _ in range(512):
        seed = rng.getrandbits(63)
        if task == 'readback':
            prompt, original, _ = readback(obj, random.Random(seed))
            _, intervention, _ = readback(changed, random.Random(seed))
        elif task == 'open':
            original, intervention = [train_caption(world, random.Random(seed), style) for world in (obj, changed)]
        else:
            raise ValueError('unknown supervision task')
        if original != intervention:
            return changed, prompt, (original, intervention), delta
    raise ValueError('could not find measurement-sensitive supervision for object')


def informative_positions(first, second):
    """Score changed token spans in each continuation without charging for shared boilerplate."""
    a, b = [], []
    for op, i, j, k, l in SequenceMatcher(None, first, second, autojunk=False).get_opcodes():
        if op != 'equal':
            a.extend(range(i, j))
            b.extend(range(k, l))
            # If the sole change inserts/deletes tokens, the shorter answer must learn
            # its next token (possibly EOS) at that decision point as well.
            if i == j:
                a.append(i)
            if k == l:
                b.append(k)
    return sorted(set(a)), sorted(set(b))


def update(lm, adapter, tokenizer, before, after, obj, task, rng):
    changed, prompt, targets, delta = supervision(obj, task, rng)
    emb = lm.get_input_embeddings()
    device = emb.weight.device
    encode = lambda text: tokenizer(text, add_special_tokens=False)['input_ids']
    labels = [encode(text) for text in targets]
    positions = informative_positions(*labels)
    suffix = encode('\n' + prompt + after)
    worlds = []
    for world, text, ids, focus in zip((obj, changed), targets, labels, positions, strict=True):
        layout = object_layout(world, tokenizer, 'soft', before, adapter=adapter)
        with torch.no_grad():
            payload = layout_embeddings(layout, emb, adapter)
            inputs = torch.cat((payload, emb(torch.tensor(suffix + ids, device=device))))[None]
        hidden = lm.model(inputs_embeds=inputs, use_cache=False).last_hidden_state
        gold = torch.tensor(ids + [tokenizer.eos_token_id], device=device)
        logits = lm.get_output_embeddings()(hidden[0, -len(gold):]).float()
        ce = F.cross_entropy(logits, gold, reduction='none')
        loss = 0.8 * ce[focus].mean() + 0.2 * ce.mean()
        (loss / 2).backward()
        worlds.append(dict(target=text, target_ids=gold.tolist(), informative_positions=focus,
                           object_tokens=len(layout.ids), input_tokens=inputs.shape[1], loss=loss.item()))
    return dict(prompt=prompt, shift_all_observed_by=delta, original=worlds[0], changed=worlds[1],
                loss=sum(w['loss'] for w in worlds) / 2)


def run(args):
    from transformers import AutoTokenizer

    if args.steps < 1 or digest(args.train) != TRAIN_SHA:
        raise ValueError('expected positive steps and frozen training split')
    numeric_sha = digest(args.adapter)
    state = torch.load(args.adapter, weights_only=True, map_location='cpu')
    if (state['step'] != 256 or state['steps'] != 256 or state['format'] != FORMAT or
            state['train_sha256'] != TRAIN_SHA or state['initial_sha256'] != HISTORICAL_SHA256):
        raise ValueError('expected the completed 256-step frozen object interface')
    del state
    pool, excluded = training_pool(args.train)
    with args.train.open(encoding='utf-8') as source:
        record_ids = [json.loads(line)['id'] for line in source]
    config = dict(base=MODEL_9B, revision=REVISION, steps=args.steps, seed=args.seed,
                  numeric_adapter_sha256=numeric_sha, train_sha256=TRAIN_SHA, objective_version=1)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / 'checkpoint.pt'
    if checkpoint.exists() and not args.resume:
        raise FileExistsError('checkpoint exists; pass --resume')
    resume = torch.load(checkpoint, weights_only=True, map_location='cpu') if args.resume else None
    if resume and resume['config'] != config:
        raise ValueError('resume configuration differs')
    source = model_source(args.base9, MODEL_9B)
    if re.fullmatch('[a-f0-9]{40}', Path(source).name) and Path(source).name != REVISION:
        raise ValueError('base snapshot revision differs')
    device = torch.device('cuda')
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats(device)
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION, use_fast=True)
    before, after = chat_frame(tokenizer)
    lm = load_qwen(source, REVISION, device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    adapter = load_adapter(args.adapter, device)
    if resume:
        _restore(lm, resume['export'], numeric_sha)
    params = language_parameters(lm)
    for p in params.values():
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(params.values(), lr=1e-4, weight_decay=0.)
    trace = []
    if resume:
        optimizer.load_state_dict(resume['optimizer'])
        trace = resume['trace']
        del resume
    start = len(trace)
    log_path = args.out / 'train.jsonl'
    log_path.write_text(''.join(json.dumps(r) + '\n' for r in trace), encoding='utf-8')
    write_json(args.out / 'config.json', dict(**config, trainable={k: p.numel() for k, p in params.items()},
               excluded=excluded, loss='paired CE; 80% changed-token CE + 20% completion CE including EOS'))

    def export(step):
        return dict(base=MODEL_9B, revision=REVISION, numeric_adapter_sha256=numeric_sha, steps=step,
                    language={k: p.detach().cpu() for k, p in params.items()})

    with log_path.open('a', encoding='utf-8') as log:
        for step, row, obj, task in schedule(pool, args.steps, args.seed):
            if step <= start:
                continue
            began = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            lr = 1e-4 * lr_factor(step, args.steps, 8)
            optimizer.param_groups[0]['lr'] = lr
            record = update(lm, adapter, tokenizer, before, after, obj, task, random.Random(args.seed + 1000003 * step))
            norm = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True).item()
            if norm == 0 or any(p.requires_grad for p in adapter.parameters()):
                raise RuntimeError('expected nonzero language gradient and frozen numeric weights')
            optimizer.step()
            record.update(step=step, id=record_ids[row-1], row=row, kind=obj['kind'], dates=obj['dates'],
                          assets=obj['assets'], task=task, lr=lr, grad_norm=norm, seconds=perf_counter()-began,
                          peak_cuda_bytes=torch.cuda.max_memory_allocated(device))
            trace.append(record)
            encoded = json.dumps(record, allow_nan=False)
            log.write(encoded + '\n')
            log.flush()
            print('GROUNDED', encoded, flush=True)
            if step == 1 or step % 16 == 0 or step == args.steps:
                save_weights(checkpoint, dict(config=config, export=export(step), optimizer=optimizer.state_dict(), trace=trace))
    path = args.out / 'language.pt'
    save_weights(path, export(args.steps))
    write_json(args.out / 'summary.json', dict(**config, language_sha256=digest(path),
               seconds=sum(r['seconds'] for r in trace), peak_cuda_bytes=max(r['peak_cuda_bytes'] for r in trace),
               input_tokens=sum(r[w]['input_tokens'] for r in trace for w in ('original', 'changed')),
               counts=dict(Counter(r['kind'] + '/' + r['task'] for r in trace)), mean_loss=sum(r['loss'] for r in trace)/len(trace)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base9', required=True)
    for key in ('adapter', 'train', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--steps', type=int, default=192)
    parser.add_argument('--seed', type=int, default=745)
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
