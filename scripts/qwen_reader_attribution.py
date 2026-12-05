"""Attribute frozen native Boolean answers on 12 dates from the original 2025 test set."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from scripts.qwen_axis_eval import CORNERS, DIMENSIONS, _decide, _matched, _rate
from scripts.qwen_axis_train import load_axis, load_groups
from scripts.qwen_market_preflight import digest
from scripts.qwen_sense_data import TASKS
from scripts.qwen_sense_train import FIT_END, SOURCE_DIGEST, positive, restore, write_json
from tensor_semantics.tensor_qa import TensorReader


def subset(groups):
    by_day = defaultdict(list)
    for group in groups:
        by_day[group[0].day].append(group)
    dates = sorted(by_day)
    if len(dates) < 12:
        raise ValueError('need 12 distinct test dates')
    rows = []
    for index in np.linspace(0, len(dates) - 1, 12, dtype=int):
        groups = by_day[dates[index]]
        first = groups[0][0].group.rsplit(':', 1)[0]
        selected = [g for g in groups if g[0].group.rsplit(':', 1)[0] == first]
        if [g[0].task for g in selected] != list(TASKS):
            raise ValueError(f'incomplete first draw at {first}')
        rows.extend(q for group in selected for q in group)
    return rows


@contextmanager
def without_adapters(lm):
    from peft.tuners.tuners_utils import BaseTunerLayer
    layers = [m for m in lm.modules() if isinstance(m, BaseTunerLayer)]
    if not layers or any(m.disable_adapters or m.merged for m in layers):
        raise ValueError('expected enabled, unmerged LM adapters')
    try:
        for layer in layers:
            layer.enable_adapters(False)
        yield
    finally:
        for layer in layers:
            layer.enable_adapters(True)
        lm.requires_grad_(False)  # PEFT reenables gradients when enabling adapters.


def collision(qa, device):
    t = torch.arange(60, dtype=torch.float32, device=device)
    a = torch.stack((t % 8 - 12, 2 - t % 4), dim=-1)
    a[::7, 1] = torch.nan
    b = a * 2 + 32
    raw = torch.stack((a, b))
    states = qa.reader(raw)
    connected = qa.connector(states)
    mask_equal = torch.equal(a.isfinite(), b.isfinite())
    labels = (raw[:, :, 0].mean(1) > 0).tolist()
    errors = {name: float((x[0] - x[1]).abs().max()) for name, x in [('reader', states), ('connector', connected)]}
    if not mask_equal or labels != [False, True] or max(errors.values()) > 1e-6:
        raise ValueError(f'affine collision failed: {labels}, {errors}')
    return dict(property='mean of first column > 0', labels=labels, masks_equal=mask_equal,
                raw=[[[v if np.isfinite(v) else None for v in pair] for pair in arr] for arr in raw.tolist()],
                max_abs_diff=errors, atol=1e-6)


def metrics(rows, condition):
    cells = defaultdict(dict)
    valid = correct = constrained = ties = 0
    signed = []
    for row in rows:
        result = row['native'][condition]
        gold, pred, margin = row['gold'], result['prediction'], result['margin']
        key = tuple(row[d] for d in DIMENSIONS)
        cells[row['group']].setdefault(key, []).append((gold, pred == gold))
        valid += pred is not None
        correct += pred == gold
        signed.append(margin if gold else -margin)
        constrained += signed[-1] > 0
        ties += margin == 0
    n = len(rows)
    pairs = {dim: _matched(cells, [(k, k[:i] + (1,) + k[i + 1:]) for k in CORNERS if not k[i]], 1)
             for i, dim in enumerate(DIMENSIONS)}
    return dict(native=_rate(correct, n), invalid=n-valid, constrained_strict=_rate(constrained, n), ties=ties,
                mean_gold_margin=fmean(signed), pairs=pairs, all_eight=_matched(cells, [CORNERS], 1))


def per_polarity(rows, decide):
    return {name: _rate(sum(decide(r) for r in partition), len(partition))
            for inverse, name in [(False, 'direct'), (True, 'inverse')]
            for partition in [[r for r in rows if r['inverse'] == inverse]]}


def key(group, option, inverse, swapped):
    return group, option, inverse, swapped


@torch.inference_mode()
def run(args):
    device = torch.device(args.device)
    model, _, state = load_axis(args.source, args.checkpoint, device)
    config, step = state['config'], state['step']
    del state
    model.requires_grad_(False)
    final = model.qa.reader
    torch.manual_seed(741)
    random = TensorReader(final.width).to(device).eval().requires_grad_(False)
    pretrained = TensorReader(final.width).to(device).eval().requires_grad_(False)
    init = torch.load(args.reader, weights_only=True, map_location='cpu')
    if init['source'] != SOURCE_DIGEST or init['fit_end'] != FIT_END.isoformat():
        raise ValueError('unexpected pretrained reader source or fit end')
    restore(dict(pretrained.named_parameters()), init['reader'])
    groups, meta = load_groups(args.industry_zip, 'test', config['seed'], 2)
    queries = subset(groups)
    del groups
    wanted = {key(q.group, q.option, q.inverse, q.swapped) for q in queries}
    refs = {}
    with args.reference_predictions.open(encoding='utf-8') as stream:
        for line in stream:
            r = json.loads(line)
            k = key(r['group'], r['option'], r['inverse'], r['swapped'])
            if k in wanted:
                if k in refs:
                    raise ValueError(f'duplicate archived row {k}')
                refs[k] = r
    if refs.keys() != wanted:
        raise ValueError('missing archived requests')
    hashes = {name: digest(getattr(args, name)) for name in ('industry_zip', 'checkpoint', 'reader', 'reference_predictions')}
    archived_summary = args.reference_predictions.with_name('summary.json')
    if archived_summary.exists():
        archived = json.loads(archived_summary.read_text(encoding='utf-8'))
        if (archived['predictions_sha256'] != hashes['reference_predictions'] or archived['model_sha256'] != hashes['checkpoint']):
            raise ValueError('archive hashes differ from supplied checkpoint or reference predictions')
    if hashes['industry_zip'] != config['source']:
        raise ValueError('industry source differs from checkpoint')
    rows = []
    for start in range(0, len(queries), args.batch_size):
        batch = queries[start:start + args.batch_size]
        schemas, questions = [q.assets for q in batch], [q.question for q in batch]
        values = torch.from_numpy(np.stack([q.values for q in batch])).to(device)
        routes = model.choose(model.pointer_logits(schemas, questions))
        gathered = values.gather(2, routes.clamp_min(0)[:, None].expand(-1, values.shape[1], -1))
        gathered = gathered.masked_fill(routes[:, None] < 0, torch.nan)
        aux = {name: reader.aux_logits(gathered).tolist() for name, reader in [('pretrained', pretrained), ('final', final)]}
        results = {}
        def evaluate(name, blank=False):
            results[name] = _decide(model, values, schemas, questions, routes, blank=blank)
        try:
            for name, reader in [('final', final), ('random', random)]:
                model.qa.reader = reader
                evaluate(name + '_lora_on')
                if reader is final:
                    evaluate('blank_lora_on', blank=True)
                with without_adapters(model.qa.lm):
                    evaluate(name + '_lora_off')
        finally:
            model.qa.reader = final
        for i, (q, route) in enumerate(zip(batch, routes.tolist(), strict=True)):
            ref = refs[key(q.group, q.option, q.inverse, q.swapped)]
            if (ref['schema'], ref['question'], ref['gold'], ref['day'], ref['task']) != (list(q.assets), q.question, bool(q.gold), q.day, q.task):
                raise ValueError(f'archived input or gold mismatch: {q.group}')
            native = {name: predictions[i] for name, predictions in results.items()}
            native['archived'] = {k: ref[k] for k in ('prediction', 'margin', 'argmax_id')}
            native['archived_blank'] = ref['blank']
            rows.append(dict(group=q.group, day=q.day, task=q.task, option=q.option, inverse=q.inverse, swapped=q.swapped,
                             gold=bool(q.gold), raw_sha256=sha256(q.values.tobytes(order='C')).hexdigest(),
                             route=route, archive_route=ref['selected_indices'], native=native,
                             aux_direct_property_logit={name: scores[i][TASKS.index(q.task)] for name, scores in aux.items()}))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / 'predictions.jsonl'
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
    summary = dict(seed=config['seed'], random_reader_seed=741, checkpoint_step=step, batch_size=args.batch_size,
                   data=meta, dates=sorted({r['day'] for r in rows}), requests=len(rows), draws=2,
                   source=str(args.source), base=config['base'], revision=config['revision'], hashes=hashes,
                   predictions_sha256=digest(path), archive_manifest_checked=archived_summary.exists(),
                   archive_batch_size=archived['eval_batch'] if archived_summary.exists() else None,
                   false_token_id=model.false_id, true_token_id=model.true_id,
                   archive_raw_check='Regenerated from hashed ZIP and checkpoint seed. Reference has no per-row raw digest.',
                   archive_route_differences=sum(r['route'] != r['archive_route'] for r in rows),
                   archive_token_differences=sum(r['native']['archived']['argmax_id'] != r['native']['final_lora_on']['argmax_id'] for r in rows),
                   archive_blank_token_differences=sum(r['native']['archived_blank']['argmax_id'] != r['native']['blank_lora_on']['argmax_id'] for r in rows),
                   affine_collision=collision(model.qa, device), tasks={})
    for task in TASKS:
        part = [r for r in rows if r['task'] == task]
        native = {c: dict(**metrics(part, c), by_polarity=per_polarity(part, lambda r: r['native'][c]['prediction'] == r['gold'])) for c in part[0]['native']}
        aux = {}
        for head in ('pretrained', 'final'):
            def direct(r):
                return r['aux_direct_property_logit'][head] > 0
            aux[head] = dict(property_by_polarity=per_polarity(part, lambda r: direct(r) == (r['gold'] ^ r['inverse'])),
                             unchanged_head_vs_answer=per_polarity(part, lambda r: direct(r) == r['gold']))
        summary['tasks'][task] = dict(native=native, auxiliary=aux)
    write_json(args.out / 'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('industry-zip', 'checkpoint', 'reader', 'reference-predictions', 'out'):
        parser.add_argument('--' + flag, required=True, type=Path)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    parser.add_argument('--batch-size', type=positive, default=16)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
