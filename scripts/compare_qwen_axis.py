"""Compare two frozen qwen_axis_train evaluation splits on identical eight-question groups."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from scripts.audit_qwen_axis import matched_metrics, rate, read_json
from scripts.qwen_axis_eval import DIMENSIONS
from scripts.qwen_sense_data import TASKS
from scripts.qwen_sense_train import write_json


IDENTITY_FIELDS = ('schema', 'question', 'gold_names', 'gold_indices', 'gold')


def _check_route(schema, indices, names):
    if (len(indices) != 2 or any(type(i) is not int or not -1 <= i < len(schema) for i in indices)
            or names != [None if i == -1 else schema[i] for i in indices]):
        raise ValueError('recorded route indices and names disagree with the schema')


def _panel(summary, raw):
    if sha256(raw).hexdigest() != summary['predictions_sha256']:
        raise ValueError('predictions SHA-256 mismatch')
    if not re.fullmatch('[0-9a-f]{64}', summary['model_sha256']):
        raise ValueError('invalid model SHA-256')
    metrics = summary['metrics']
    ids = metrics['true_id'], metrics['false_id']
    if any(type(i) is not int or i < 0 for i in ids) or ids[0] == ids[1]:
        raise ValueError('invalid declared True/False token IDs')

    indexed, days = {}, {}
    for line in raw.splitlines():
        row = json.loads(line)
        task, group, day = row['task'], row['group'], row['day']
        if task not in TASKS or not isinstance(group, str) or not isinstance(day, str):
            raise ValueError('invalid task, group or day')
        if days.setdefault((task, group), day) != day:
            raise ValueError(f'inconsistent days within {group}')
        if (type(row['option']) is not int or row['option'] not in (0, 1)
                or any(type(row[k]) is not bool for k in ('inverse', 'swapped', 'gold'))):
            raise ValueError(f'invalid corner or gold label in {group}')
        key = (task, group, day, *(row[d] for d in DIMENSIONS))
        if key in indexed:
            raise ValueError(f'duplicate question key {key}')
        schema = row['schema']
        if (not isinstance(row['question'], str) or not isinstance(schema, list) or len(schema) < 2
                or not all(isinstance(s, str) and s for s in schema) or len(set(schema)) != len(schema)):
            raise ValueError(f'invalid question or schema in {key}')
        _check_route(schema, row['gold_indices'], row['gold_names'])
        _check_route(schema, row['selected_indices'], row['selected_names'])
        perm = row['permutation']
        if perm['schema'] != schema[::-1]:
            raise ValueError(f'physical reorder schema mismatch in {key}')
        _check_route(perm['schema'], perm['selected_indices'], perm['selected_names'])
        for answer in (row, perm, row['blank']):
            if type(answer['argmax_id']) is not int or answer['argmax_id'] < 0:
                raise ValueError(f'invalid argmax token ID in {key}')
        row['blank_id'] = row['blank']['argmax_id']
        indexed[key] = row
    if (not indexed or len(indexed) != summary['data']['questions']
            or len(days) != summary['data']['groups']):
        raise ValueError('prediction panel size differs from declared questions or groups')
    return indexed, ids


def _measure(panel, ids):
    rows = panel.values()
    # The audit recount also rejects incomplete cubes and non-opposite labels on every axis.
    native = matched_metrics(rows, *ids)
    blank = matched_metrics(rows, *ids, field='blank_id')
    failed_groups = defaultdict(set)
    results = {}
    for task in TASKS:
        counts = native[task]
        total = counts['answer']['total']
        ordered = exact = stable = 0
        for r in rows:
            if r['task'] != task:
                continue
            if r['argmax_id'] != (ids[0] if r['gold'] else ids[1]):
                failed_groups[task].add(r['group'])
            selected = r['selected_names']
            in_order = selected == r['gold_names']
            ordered += in_order
            exact += set(selected) == set(r['gold_names']) if task == 'correlation' else in_order
            perm = r['permutation']
            stable += selected == perm['selected_names'] and r['argmax_id'] == perm['argmax_id']
        results[task] = {'answer': counts['answer'], 'all_eight': counts['all_eight'],
                         'route': rate(exact, total), 'ordered_route': rate(ordered, total),
                         'stable': rate(stable, total), 'blank_swapped': blank[task]['pairs']['swapped']}
    return results, failed_groups


def compare(left_summary, left_predictions, right_summary, right_predictions):
    """Compare parsed summaries and original JSONL bytes, using each run's own Boolean token IDs."""
    split = left_summary['split']
    if not isinstance(split, str) or not split or split != right_summary['split']:
        raise ValueError('evaluation split mismatch')
    left, left_ids = _panel(left_summary, left_predictions)
    right, right_ids = _panel(right_summary, right_predictions)
    if left.keys() != right.keys():
        raise ValueError('evaluation question keys differ')
    for key, row in left.items():
        for field in IDENTITY_FIELDS:
            if row[field] != right[key][field]:
                raise ValueError(f'{field} mismatch in {key}')

    left_metrics, left_failed = _measure(left, left_ids)
    right_metrics, right_failed = _measure(right, right_ids)
    report = {'split': split, 'tasks': {}}
    for side, summary, ids in [('left', left_summary, left_ids), ('right', right_summary, right_ids)]:
        report[side] = {'model_sha256': summary['model_sha256'], 'predictions_sha256': summary['predictions_sha256'],
                        'true_id': ids[0], 'false_id': ids[1]}
    for task in TASKS:
        l_failed, r_failed = left_failed[task], right_failed[task]
        total = left_metrics[task]['all_eight']['total']
        report['tasks'][task] = {'left': left_metrics[task], 'right': right_metrics[task],
                                 'paired_all_eight': {'both_correct': total - len(l_failed | r_failed),
                                                      'left_only': len(r_failed - l_failed),
                                                      'right_only': len(l_failed - r_failed),
                                                      'neither': len(l_failed & r_failed)}}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--left', type=Path, required=True)
    parser.add_argument('--right', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    inputs = [(read_json(d / 'summary.json'), (d / 'predictions.jsonl').read_bytes()) for d in (args.left, args.right)]
    result = compare(*inputs[0], *inputs[1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)


if __name__ == '__main__':
    main()
