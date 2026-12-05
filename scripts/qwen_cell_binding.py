"""Evaluate frozen Qwen on the same locally labelled cells in text and continuous form."""
import argparse
from copy import copy
from datetime import date
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoTokenizer

from scripts.qwen_cell_binding_data import binding_scenes
from scripts.qwen_generic_readout import measure, native_boolean
from scripts.qwen_literal_alignment import MAX_NEW_TOKENS, grade, load_value_adapter, spelling
from scripts.qwen_market_preflight import digest
from scripts.qwen_market_ranker import MARKET_LAYERS, _market_blocks
from scripts.qwen_modal_panel import make_panel
from scripts.qwen_patch_transfer import bridge, fit_patch_inverse, input_rows, projectors, reconstruction_blocks
from scripts.qwen_reader_attribution import without_adapters
from scripts.qwen_sense_train import protected_rows, write_json
from tensor_semantics.qwen import MODEL_9B, MODEL_ID, REVISIONS, chat_frame, load_qwen

HEADER = ('Daily US industry portfolio returns in percentage points. Each line names an industry, '
          'then gives ten entries in the form date [marker]=return. The independent marker is A or B. '
          'A missing return is null. Zero is an observed return.\n')


def cents(x):
    return int(round(float(x) * 100)) if np.isfinite(x) else None


def cell_payload(dates, assets, values, marks, encode, header, soft):
    """Indices of the two soft slots follow the same industry-major order as the text cells."""
    if values.shape != marks.shape or values.shape != (len(dates), len(assets)):
        raise ValueError('cell values, marker matrix and axes disagree')
    ids = list(encode(header + HEADER))
    offsets = []
    placeholder, = encode('@')
    for col, name in enumerate(assets):
        for row, day in enumerate(dates):
            lead = '\n' + name + ' | ' if row % 10 == 0 else ', '
            marker = 'B' if marks[row, col] else 'A'
            ids.extend(encode(f'{lead}{day.isoformat()} [{marker}]='))
            if soft:
                offsets.append(len(ids))
                ids.extend((placeholder, placeholder))
            else:
                ids.extend(encode(spelling(cents(values[row, col]))))
    return ids, offsets


def questions(scene, value_world, mark_world):
    """Build suffix requests. No coordinates, labels or questions enter the payload encoder."""
    output = []
    for task, pair in scene.questions.items():
        if (task == 'address' and value_world) or (task != 'address' and mark_world):
            continue
        variant = mark_world if task == 'address' else value_world
        for q, text in enumerate(pair):
            output.append(dict(day=scene.day, task=task, variant=variant, question=q, text=text,
                               gold=scene.gold[task][variant][q]))
    if not mark_world:
        points = [*scene.targets['compare'], scene.targets['anchor'], *scene.targets['missing']]
        roles = ['candidate_0', 'candidate_1', 'reference', 'missing_0', 'missing_1']
        for q, (role, (row, col)) in enumerate(zip(roles, points, strict=True)):
            text = f'What is the return for {scene.assets[col]} on {scene.dates[row].isoformat()}?'
            output.append(dict(day=scene.day, task='readback', variant=value_world, question=q, text=text,
                               role=role, cell=[row, col], cents=cents(scene.values[value_world][row, col])))
    return output


def branch_cache(prefix, n, device):
    # The pinned Qwen hybrid cache exposes beam reordering for attention, convolution and recurrent states.
    # Its lists are mutated in place by reorder_cache. Give each branch its own lists before expanding.
    cache = copy(prefix)
    for name in ('key_cache', 'value_cache', 'conv_states', 'recurrent_states'):
        setattr(cache, name, list(getattr(prefix, name)))
    cache.reorder_cache(torch.zeros(n, dtype=torch.long, device=device))
    return cache


def decode_branch(lm, tok, prefix, requests, suffixes, boolean_ids):
    device = lm.get_input_embeddings().weight.device
    cache = branch_cache(prefix, len(requests), device)
    ids_by_row = [[] for _ in requests]
    finished = [False] * len(requests)
    margins = [None] * len(requests)
    for step in range(max(map(len, suffixes)) + MAX_NEW_TOKENS - 1):
        inputs = [s[step] if step < len(s) else ids[-1] for s, ids in zip(suffixes, ids_by_row, strict=True)]
        h = lm.model(input_ids=torch.tensor(inputs, device=device)[:, None], past_key_values=cache,
                     use_cache=True).last_hidden_state[:, -1]
        active = [i for i, s in enumerate(suffixes) if not finished[i] and step + 1 >= len(s)]
        if not active:
            continue
        logits = lm.get_output_embeddings()(h[active]).float()
        top = logits.argmax(-1).tolist()
        yes, no = boolean_ids
        diffs = (logits[:, yes].amax(-1) - logits[:, no].amax(-1)).tolist()
        for i, token, diff in zip(active, top, diffs, strict=True):
            ids = ids_by_row[i]
            ids.append(token)
            if requests[i]['task'] != 'readback':
                margins[i] = diff
                finished[i] = True
            else:
                finished[i] = (len(ids) == MAX_NEW_TOKENS or token == tok.eos_token_id or '}' in tok.decode([token]))
        if all(finished):
            break
    return ids_by_row, margins


@torch.inference_mode()
def score_payload(lm, tok, encode, before, after, scene, raw, value_world, mark_world, adapter, check):
    embed = lm.get_input_embeddings()
    device = embed.weight.device
    ids, offsets = cell_payload(scene.dates, scene.assets, raw, scene.marks[mark_world], encode, before, adapter is not None)
    embeddings = embed(torch.tensor(ids, device=device))
    if offsets:
        quotes = torch.tensor(raw.T.copy(), dtype=torch.float32, device=device)
        slots = adapter(quotes, torch.isfinite(quotes)).reshape(len(offsets), 2, -1)
        pos = torch.tensor(offsets, device=device)[:, None] + torch.arange(2, device=device)
        embeddings[pos] = slots.to(embeddings.dtype)
    requests = questions(scene, value_world, mark_world)
    suffixes = []
    for req in requests:
        if req['task'] == 'readback':
            end = '\nReply with JSON using the numeric field "value", or null if missing.' + after + '{"value":'
        else:
            end = '\nReply with JSON using the Boolean field "answer".' + after + '{"answer":'
        suffixes.append(encode('\n' + req['text'] + end))
    boolean_ids = []
    for word in ('true', 'false'):
        group = [encode(s) for s in (word, ' ' + word)]
        if any(len(x) != 1 for x in group):
            raise ValueError('expected single-token Boolean spellings with and without leading space')
        boolean_ids.append([x[0] for x in group])
    prefix = lm.model(inputs_embeds=embeddings[None], use_cache=True).past_key_values
    rows = []
    for start in range(0, len(requests), 6):
        subs, ends = requests[start:start+6], suffixes[start:start+6]
        answers, margins = decode_branch(lm, tok, prefix, subs, ends, boolean_ids)
        for req, end, generated, diff in zip(subs, ends, answers, margins, strict=True):
            text = tok.decode(generated, clean_up_tokenization_spaces=False, skip_special_tokens=False)
            row = dict(**req, token_ids=generated, token_text=text, tokens=len(ids) + len(end))
            if req['task'] == 'readback':
                shown = cents(raw[tuple(req['cell'])])
                row.update(grade(req['cents'], text), payload_cents=shown, exact_payload=grade(shown, text)['exact_hundredth'])
            else:
                row.update(native=native_boolean(text), margin=diff, choice=(diff > 0 if diff else None))
            rows.append(row)
    del prefix
    checks = []
    if check:
        for task in ('address', 'compare', 'readback'):
            i = next(i for i, req in enumerate(requests) if req['task'] == task)
            x = torch.cat((embeddings, embed(torch.tensor(suffixes[i], device=device))))
            final = lm.model(inputs_embeds=x[None], use_cache=False).last_hidden_state[0, -1]
            top = lm.get_output_embeddings()(final).argmax().item()
            checks.append(dict(day=scene.day, task=task, cached=rows[i]['token_ids'][0], uncached=top))
    return rows, checks


def recover_quotes(args, record, scenes, device):
    design = json.loads((args.panel / 'design.json').read_text())
    frozen = args.panel / 'projectors.npz'
    if digest(frozen) != design['projectors_npz_sha256']:
        raise ValueError('legacy projection checksum mismatch')
    center, scale = (design['projectors']['trained']['normalization'][k] for k in ('center', 'scale'))
    train = design['fit']
    assets, source = protected_rows(args.industry_zip, date.fromisoformat(train['start']), date.fromisoformat(train['end']))
    groups = make_panel(assets, source, count=train['disjoint_windows'], seed=design['seed'])
    fit = reconstruction_blocks(groups, center, scale, design['seed'] + 1, device)
    srcs = [args.base4, args.base9]
    toks = [AutoTokenizer.from_pretrained(str(src), revision=REVISIONS[name], use_fast=True)
            for src, name in zip(srcs, (MODEL_ID, MODEL_9B), strict=True)]
    norms = [input_rows(src, t.encode('@', add_special_tokens=False)).norm().item() for src,t in zip(srcs, toks, strict=True)]
    mapping, _, _ = bridge(srcs, toks, design['bridge'], design['seed'], device)
    inverse = fit_patch_inverse(fit, projectors(frozen, device)['trained'], norms, mapping)
    restored = []
    for scene in scenes:
        worlds = []
        for matrix in scene.values:
            quotes = [[None if np.isnan(x) else float(x) for x in row] for row in matrix]
            prediction = inverse(_market_blocks(quotes, center, scale).to(device)).cpu().numpy()
            values = np.round(prediction[:, :10] * scale + center, 2)
            worlds.append(np.where(prediction[:, 10:] >= .5, values, np.nan).reshape(30, 60).T)
        restored.append(worlds)
    result = np.stack(restored)
    np.savez_compressed(args.out / 'reconstructed.npz', values=result, observed=np.isfinite(result))
    record['reconstruction'] = dict(train_patches=len(fit), source_projectors_sha256=digest(frozen),
                                    reconstructed_sha256=digest(args.out / 'reconstructed.npz'))
    return result


def readback_metrics(rows):
    result = {}
    for key, subset in [('all', rows), ('nonzero', [r for r in rows if r['cents'] not in (None, 0)]),
                        ('zero', [r for r in rows if r['cents'] == 0]), ('missing', [r for r in rows if r['cents'] is None])]:
        result[key] = dict(n=len(subset), source_exact=sum(r['exact_hundredth'] for r in subset),
                           payload_exact=sum(r['exact_payload'] for r in subset), invalid=sum(not r['valid'] for r in subset))
    return result


@torch.inference_mode()
def run(args):
    design = json.loads(args.design.read_text())
    if digest(args.panel / 'panel.npz') != design['source_panel_sha256'] or digest(args.industry_zip) != design['source_sha256']:
        raise ValueError('frozen sources do not match the binding design')
    scenes = binding_scenes(args.panel, design['seed'])
    if [s.day for s in scenes] != design['windows'] or design['revision'] != REVISIONS[MODEL_9B]:
        raise ValueError('evaluation windows or 9B revision mismatch')
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda')
    report = dict(arm=args.arm, design_sha256=digest(args.design), timings={}, cache_checks=[], lm_optimizer_steps=0)
    started = perf_counter()
    recovered = recover_quotes(args, report, scenes, device) if args.arm == 'reconstructed' else None
    tok = AutoTokenizer.from_pretrained(str(args.base9), revision=design['revision'], use_fast=True)
    encode = lru_cache(maxsize=32768)(lambda s: tok.encode(s, add_special_tokens=False))
    before, after = chat_frame(tok)
    lm = load_qwen(str(args.base9), design['revision'], device, MARKET_LAYERS, False, attention_lora=True).requires_grad_(False).eval()
    adapter = None
    if args.arm.startswith('soft'):
        if args.arm == 'soft_fit':
            adapter = load_value_adapter(args.adapter, device)
            report['adapter_sha256'] = digest(args.adapter)
        else:
            from scripts.qwen_literal_alignment import initialize, training_pool, TRAIN
            _, source = protected_rows(args.industry_zip, *TRAIN)
            _, knots, _ = training_pool(source)
            adapter, _ = initialize(knots, tok, lm.get_input_embeddings())
            adapter.requires_grad_(False).eval()
    report['timings']['setup_seconds'] = perf_counter() - started
    pred = args.out / 'predictions.jsonl'
    all_rows = []
    with without_adapters(lm), pred.open('w', encoding='utf-8') as stream:
        for i, scene in enumerate(scenes):
            began = perf_counter()
            for value_world, mark_world in ((0, 0), (1, 0), (0, 1)):
                raw = scene.values[value_world] if recovered is None else recovered[i, value_world]
                rows, checks = score_payload(lm, tok, encode, before, after, scene, raw, value_world, mark_world, adapter,
                                             check=i == 0 and value_world == mark_world == 0)
                for row in rows:
                    stream.write(json.dumps(row, allow_nan=False) + '\n')
                all_rows.extend(rows)
                report['cache_checks'].extend(checks)
            stream.flush()
            report['timings'][scene.day] = perf_counter() - began
            print('BINDING_WINDOW', args.arm, scene.day, round(report['timings'][scene.day], 2), flush=True)
    booleans = [r for r in all_rows if r['task'] != 'readback']
    report.update(native=measure(booleans), binary_choice=measure(booleans, 'choice'),
                  raw_readback=readback_metrics([r for r in all_rows if r['task'] == 'readback']),
                  predictions_sha256=digest(pred), total_seconds=perf_counter()-started,
                  input_tokens=[min(r['tokens'] for r in all_rows), max(r['tokens'] for r in all_rows)])
    write_json(args.out / 'summary.json', report)
    print('BINDING_COMPLETE', args.arm, {k:v['all_four'] for k,v in report['native'].items()}, report['raw_readback'], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('panel', 'design', 'industry-zip', 'base9', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--base4', type=Path)
    p.add_argument('--adapter', type=Path)
    p.add_argument('--arm', choices=['exact', 'reconstructed', 'soft_init', 'soft_fit'], required=True)
    args = p.parse_args()
    if args.arm == 'reconstructed' and not args.base4 or args.arm == 'soft_fit' and not args.adapter:
        p.error('reconstructed requires --base4 and soft_fit requires --adapter')
    run(args)


if __name__ == '__main__':
    main()
