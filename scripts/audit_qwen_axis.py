"""Recount a frozen axis run and compare its native answers on identical and untouched inputs."""
import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path

import numpy as np
import torch

from scripts.qwen_axis_train import SPLITS, evaluation_batch, load_axis, load_groups
from scripts.qwen_market_preflight import digest
from scripts.qwen_sense_data import HOLDOUT_ASSETS, TASKS
from scripts.qwen_sense_train import checkpoint_model, positive, protected_rows, write_json


def direct_answer(matrix, schema, fields):
    indices = [schema.index(name) for name in fields]
    if len(indices) == 2:
        pair = matrix[:, indices]
        shared = pair[np.isfinite(pair).all(axis=1)]
        if len(shared) < 2:
            return None
        ranks = []
        for x in shared.T:
            # Twice the mean rank, centered. Pairwise comparisons handle ties without sorting.
            lower = (x[:, None] > x).sum(axis=1)
            equal = (x[:, None] == x).sum(axis=1)
            rank = 2 * lower + equal - len(x)
            if not np.any(rank):
                return None
            ranks.append(rank)
        return bool(ranks[0] @ ranks[1] > 0)
    if len(indices) != 1:
        raise ValueError('expected a named correlation pair or one trend field')
    x = matrix[:, indices[0]]
    cents = []
    for interval in (x[:10], x[-10:]):
        quoted = interval[np.isfinite(interval)].astype(np.float64) * 100
        if not len(quoted):
            return None
        rounded = np.rint(quoted)
        if not np.allclose(quoted, rounded, rtol=0, atol=0.001):
            raise ValueError('market source contains a quote finer than one hundredth')
        cents.append(rounded.astype(np.int64))
    first, last = cents
    return bool(last.sum() * len(first) > first.sum() * len(last))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rate(correct, total):
    return {'correct': int(correct), 'total': total, 'accuracy': correct / total if total else None}


def matched_metrics(rows, true_id, false_id, *, field='argmax_id'):
    results = {}
    for task in TASKS:
        selected = [r for r in rows if r['task'] == task]
        correct = lambda r: r[field] == (true_id if r['gold'] else false_id)
        groups = defaultdict(dict)
        for r in selected:
            key = 4 * r['option'] + 2 * r['inverse'] + r['swapped']
            if key in groups[r['group']]:
                raise ValueError('duplicate corner in audit')
            groups[r['group']][key] = r
        if any(set(cells) != set(range(8)) for cells in groups.values()):
            raise ValueError('incomplete cube in audit')
        pairs = {}
        for axis, mask in [('option', 4), ('inverse', 2), ('swapped', 1)]:
            both = total = 0
            for cells in groups.values():
                for key, left in cells.items():
                    if key & mask:
                        continue
                    right = cells[key ^ mask]
                    if left['gold'] == right['gold']:
                        raise ValueError('matched intervention failed to change the answer')
                    total += 1
                    both += correct(left) and correct(right)
            pairs[axis] = rate(both, total)
        results[task] = {'answer': rate(sum(map(correct, selected)), len(selected)), 'pairs': pairs,
                         'all_eight': rate(sum(all(map(correct, v.values())) for v in groups.values()), len(groups)),
                         'invalid': sum(r[field] not in (true_id, false_id) for r in selected)}
    return results


def audit_primary(root, split, groups, sha):
    summary = read_json(root / split / 'summary.json')
    predictions = root / split / 'predictions.jsonl'
    if sha != summary['model_sha256'] or digest(predictions) != summary['predictions_sha256']:
        raise ValueError(f'{split} model or predictions hash mismatch')
    rows = [json.loads(line) for line in predictions.read_text(encoding='utf-8').splitlines()]
    for q, row in zip((q for g in groups for q in g), rows, strict=True):
        if ((q.group, q.option, q.inverse, q.swapped, q.question, q.assets) !=
                (row['group'], row['option'], row['inverse'], row['swapped'], row['question'], tuple(row['schema']))):
            raise ValueError(f'{split} prediction differs from reconstructed input')
        direct = direct_answer(q.values, q.assets, q.fields)
        if direct is None or (direct != q.inverse) != row['gold'] or q.gold != row['gold']:
            raise ValueError(f'{split} original-precision answer mismatch in {q.group}')
        for schema, indices, names in [(q.assets, row['selected_indices'], row['selected_names']),
                (row['permutation']['schema'], row['permutation']['selected_indices'], row['permutation']['selected_names'])]:
            if [schema[i] if i >= 0 else None for i in indices] != names:
                raise ValueError('recorded route disagrees with its schema')
        row['blank_id'] = row['blank']['argmax_id']
    metrics = summary['metrics']; ids = metrics['true_id'], metrics['false_id']
    measured, blank = matched_metrics(rows, *ids), matched_metrics(rows, *ids, field='blank_id')
    for task, item in measured.items():
        original = metrics['tasks'][task]
        assert item['answer']['accuracy'] == original['accuracy'] and item['invalid'] == original['invalid']
        assert item['all_eight']['correct'] == original['all_eight']['correct']
        for axis, pair in item['pairs'].items():
            assert (pair['correct'], pair['total']) == (original['pairs'][axis]['correct'], original['pairs'][axis]['eligible'])
        task_rows = [r for r in rows if r['task'] == task]
        ordered = sum(r['selected_names'] == r['gold_names'] for r in task_rows)
        routed = sum(set(r['selected_names']) == set(r['gold_names']) for r in task_rows)
        stable = sum(r['permutation']['argmax_id'] == r['argmax_id'] and
                     r['permutation']['selected_names'] == r['selected_names'] for r in task_rows)
        assert ordered / len(task_rows) == original['ordered_route_accuracy']
        assert routed / len(task_rows) == original['route_accuracy']
        assert stable == original['permutation_stability']['correct']
        item['ordered_route'] = rate(ordered, len(task_rows)); item['route'] = rate(routed, len(task_rows))
        item['stable'] = rate(stable, len(task_rows)); item['blank_swapped'] = blank[task]['pairs']['swapped']
        assert item['blank_swapped']['correct'] == original['blank_swapped']['correct']
        reserved = [r for r in task_rows if not set(HOLDOUT_ASSETS).isdisjoint(r['gold_names'])]
        item['heldout_target_answers'] = rate(sum(r['argmax_id'] == (ids[0] if r['gold'] else ids[1]) for r in reserved), len(reserved))
        item['heldout_target_routes'] = rate(sum(set(r['selected_names']) == set(r['gold_names']) for r in reserved), len(reserved))
    return {'model_sha256': sha, 'predictions_sha256': digest(predictions), 'verified': len(rows), 'tasks': measured}


def decision(logits, true_id, false_id):
    winners = logits.argmax(-1).tolist()
    margins = (logits[:, true_id] - logits[:, false_id]).tolist()
    return [{'argmax_id': i, 'margin': m} for i, m in zip(winners, margins, strict=True)]


def audit_row(q, gold):
    return {'group': q.group, 'day': q.day, 'task': q.task, 'option': q.option, 'inverse': q.inverse,
            'swapped': q.swapped, 'question': q.question, 'gold_names': list(q.fields), 'gold': bool(gold)}


@torch.inference_mode()
def starting_baseline(model, groups, batch_size, device):
    items = []
    for group in groups:
        alternative = {q.option: q.fields[0] for q in group}
        for q in group:
            names = q.fields if len(q.fields) == 2 else (*q.fields, alternative[1 - q.option])
            x = q.values[:, [q.assets.index(n) for n in names]]
            items.append((q, names, x))
    rows = []
    for offset in range(0, len(items), batch_size):
        batch = items[offset:offset + batch_size]
        logits = model(torch.as_tensor(np.stack([x for _, _, x in batch]), device=device),
                       [ns for _, ns, _ in batch], [q.question for q, _, _ in batch])
        for (q, names, _), d in zip(batch, decision(logits, model.true_id, model.false_id), strict=True):
            rows.append({**audit_row(q, q.gold), 'supplied_names': list(names), **d})
    return rows


@torch.inference_mode()
def untouched(model, groups, source, batch_size, device):
    assets, raw = protected_rows(source, *SPLITS['test'])
    observations = np.asarray([row for _, row in raw], dtype=np.float32)
    ends = {day.isoformat(): i for i, (day, _) in enumerate(raw)}
    items, undefined = [], 0
    for group in groups:
        base = group[0]; end = ends[base.day]
        matrix = observations[end - 59:end + 1, [assets.index(n) for n in base.assets]]
        for q in group:
            if q.swapped:
                continue
            direct = direct_answer(matrix, q.assets, q.fields)
            if direct is None:
                undefined += 1
                continue
            items.append((q, matrix, direct != q.inverse))
    rows = []
    for offset in range(0, len(items), batch_size):
        batch = items[offset:offset + batch_size]
        logits, routes = model(torch.as_tensor(np.stack([x for _, x, _ in batch]), device=device),
                               [q.assets for q, _, _ in batch], [q.question for q, _, _ in batch])
        for (q, _, gold), indices, d in zip(batch, routes.tolist(), decision(logits, model.true_id, model.false_id), strict=True):
            rows.append({**audit_row(q, gold), 'selected_names': [q.assets[i] for i in indices if i >= 0], **d})
    results = {}
    for task in TASKS:
        subset = [r for r in rows if r['task'] == task]
        correct = lambda r: r['argmax_id'] == (model.true_id if r['gold'] else model.false_id)
        paired = defaultdict(list)
        for r in subset:
            paired[r['group'], r['option']].append(r)
        if any(len(p) != 2 or p[0]['gold'] == p[1]['gold'] or p[0]['inverse'] == p[1]['inverse'] for p in paired.values()):
            raise ValueError('incomplete polarity pair on untouched window')
        direct = [r for r in subset if not r['inverse']]
        results[task] = {'answer': rate(sum(map(correct, subset)), len(subset)),
                         'route': rate(sum(set(r['selected_names']) == set(r['gold_names']) for r in subset), len(subset)),
                         'polarity_pair': rate(sum(all(map(correct, p)) for p in paired.values()), len(paired)),
                         'positive_direct_questions': sum(r['gold'] for r in direct), 'direct_questions': len(direct),
                         'invalid': sum(r['argmax_id'] not in (model.true_id, model.false_id) for r in subset)}
    return rows, {'undefined': undefined, 'tasks': results}


def save_records(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
    tmp.replace(path)
    return digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--industry-zip', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--initial', type=Path, required=True)
    parser.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    parser.add_argument('--batch', type=positive)
    args = parser.parse_args(); root = args.run; device = torch.device(args.device)
    args.batch = evaluation_batch(device, args.batch)
    state = read_json(root / 'dev-decision.json'); config = read_json(root / 'fit/config.json')
    model_path = root / 'fit/model.pt'; sha = digest(model_path)
    if not state['dev_pass'] or sha != state['model_sha256'] or digest(args.initial) != config['parent_sha256']:
        raise ValueError('expected an accepted frozen checkpoint and its exact initialization')
    args.out.mkdir(parents=True, exist_ok=True)
    audits = {}
    for split in ('dev', 'test'):
        summary = read_json(root / split / 'summary.json')
        groups, _ = load_groups(args.industry_zip, split, config['seed'], summary['draws'])
        audits[split] = audit_primary(root, split, groups, sha)
        print('VERIFIED', split, audits[split]['verified'], flush=True)
    legacy, _, _ = checkpoint_model(args.source, device, args.initial)
    rows = starting_baseline(legacy, groups, args.batch, device)
    legacy_result = {'model_sha256': digest(args.initial), 'tasks': matched_metrics(rows, legacy.true_id, legacy.false_id),
                     'predictions_sha256': save_records(args.out / 'starting-predictions.jsonl', rows)}
    del legacy
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    model, _, _ = load_axis(args.source, model_path, device)
    rows, natural = untouched(model, groups, args.industry_zip, args.batch, device)
    natural['predictions_sha256'] = save_records(args.out / 'untouched-predictions.jsonl', rows)
    write_json(args.out / 'audit.json', {'primary': audits, 'starting_with_correct_fields': legacy_result,
               'untouched': natural, 'checkpoint_sha256': sha, 'parent_sha256': config['parent_sha256']})
    print('FROZEN_AUDIT', json.dumps({t: natural['tasks'][t]['polarity_pair'] for t in TASKS}), flush=True)


if __name__ == '__main__':
    main()
