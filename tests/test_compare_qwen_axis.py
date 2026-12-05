from copy import deepcopy
from hashlib import sha256
from itertools import product
import json

import pytest

pytest.importorskip('torch')
from scripts.compare_qwen_axis import compare


def cube(group, task='correlation', ids=(1802, 3721)):
    rows = []
    for option, inverse, swapped in product(range(2), (False, True), (False, True)):
        schema = ['A', 'C', 'B'] if swapped else ['A', 'B', 'C']
        target = ('B', 'C')[option]
        fields = ['A', target] if task == 'correlation' else [target, None]
        slots = [schema.index(f) if f else -1 for f in fields]
        perm_slots = [schema[::-1].index(f) if f else -1 for f in fields]
        gold = bool(option ^ inverse ^ swapped)
        token = ids[0] if gold else ids[1]
        rows.append(dict(task=task, group=group, day='2025-03-31', option=option, inverse=inverse, swapped=swapped,
                         question=f'{task} {target} {inverse}?', schema=schema, gold=gold, gold_indices=slots,
                         gold_names=fields, selected_indices=slots[:], selected_names=fields[:], argmax_id=token,
                         blank={'argmax_id': ids[0]}, permutation={'schema': schema[::-1], 'selected_names': fields[:],
                                                                  'selected_indices': perm_slots, 'argmax_id': token}))
    return rows


def artifact(rows, *, ids=(1802, 3721), model='4'):
    raw = b''.join((json.dumps(row) + '\n').encode() for row in rows)
    summary = {'split': 'test', 'metrics': {'true_id': ids[0], 'false_id': ids[1]}, 'model_sha256': model * 64,
               'predictions_sha256': sha256(raw).hexdigest(), 'revision': model, 'eval_batch': int(model),
               'data': {'questions': len(rows), 'groups': len({(r['task'], r['group']) for r in rows})}}
    return summary, raw


def test_paired_disagreements_with_shuffled_rows_and_independent_token_ids():
    right_ids = (81, 19)
    left = [r for group in range(4) for r in cube(str(group))] + cube('unary', 'trend')
    right = [r for group in range(4) for r in cube(str(group), ids=right_ids)] + cube('unary', 'trend', right_ids)
    for rows, failures in [(left, (2, 3)), (right, (1, 3))]:
        for group in failures:
            rows[group * 8]['argmax_id'] = 12345  # Non-Boolean vocabulary winner.
    right[0]['selected_names'].reverse()
    right[0]['selected_indices'].reverse()
    right[1]['selected_names'] = ['B', 'C']
    right[1]['selected_indices'] = [2, 1]
    right[-1]['selected_names'].reverse()
    right[-1]['selected_indices'].reverse()
    for row in right[:8]:
        row['blank']['argmax_id'] = right_ids[0] if row['gold'] else right_ids[1]

    result = compare(*artifact(left), *artifact(right[::-1], ids=right_ids, model='9'))
    task = result['tasks']['correlation']
    assert result['left']['model_sha256'] == '4' * 64 and result['right']['model_sha256'] == '9' * 64
    assert result['right']['true_id'] == right_ids[0]
    assert task['paired_all_eight'] == {'both_correct': 1, 'left_only': 1, 'right_only': 1, 'neither': 1}
    assert task['left']['answer'] == task['right']['answer'] == {'correct': 30, 'total': 32, 'accuracy': 30 / 32}
    assert task['left']['all_eight'] == task['right']['all_eight'] == {'correct': 2, 'total': 4, 'accuracy': .5}
    assert task['right']['route']['correct'] == 31 and task['right']['ordered_route']['correct'] == 30
    assert task['right']['stable']['correct'] == 28
    assert task['left']['blank_swapped']['correct'] == 0
    assert task['right']['blank_swapped'] == {'correct': 4, 'total': 16, 'accuracy': .25}
    assert result['tasks']['trend']['right']['route']['correct'] == 7
    assert result['tasks']['trend']['paired_all_eight']['both_correct'] == 1


@pytest.mark.parametrize('side', [0, 1])
def test_hash_covers_original_bytes_on_each_side(side):
    rows = cube('g')
    inputs = [artifact(rows), artifact(rows)]
    summary, raw = inputs[side]
    inputs[side] = summary, raw.replace(b'\n', b'\r\n')
    with pytest.raises(ValueError, match='predictions SHA-256'):
        compare(*inputs[0], *inputs[1])


def test_mismatched_split_and_partially_overlapping_groups():
    left = artifact(cube('shared') + cube('old'))
    right = artifact(cube('shared') + cube('new'))
    with pytest.raises(ValueError, match='question keys differ'):
        compare(*left, *right)
    right[0]['split'] = 'dev'
    with pytest.raises(ValueError, match='split mismatch'):
        compare(*left, *right)


@pytest.mark.parametrize('change', ['question', 'schema', 'gold_names', 'gold_indices', 'gold', 'day', 'task',
                                    'option', 'inverse', 'swapped'])
def test_identity_changes_prevent_comparison(change):
    rows = cube('g')
    right = deepcopy(rows)
    if change == 'question':
        right[0]['question'] += ' Changed wording.'
    elif change == 'schema':
        # An unused column differs, with otherwise consistent physical routes.
        right[0]['schema'][-1] = right[0]['permutation']['schema'][0] = 'D'
    elif change == 'gold_names':
        right[0]['gold_names'].reverse()
        right[0]['gold_indices'].reverse()
    elif change == 'gold_indices':
        right[0]['gold_indices'].reverse()
    elif change in ('day', 'task'):
        for r in right:
            r[change] = '2025-04-01' if change == 'day' else 'trend'
    elif change == 'option':
        right[0]['option'] = 1
    else:
        right[0][change] = not right[0][change]
    with pytest.raises(ValueError):
        compare(*artifact(rows), *artifact(right))


@pytest.mark.parametrize('axis', ['option', 'inverse', 'swapped'])
def test_identical_panels_must_have_opposite_labels_on_every_axis(axis):
    rows = cube('g')
    for r in rows:
        r['gold'] ^= bool(r[axis])
    with pytest.raises(ValueError, match='intervention failed to change'):
        compare(*artifact(rows), *artifact(rows))


@pytest.mark.parametrize('case', ['duplicate', 'incomplete', 'missing_group'])
def test_rejects_shared_panel_defects_even_if_keys_match(case):
    rows = cube('g')
    if case == 'duplicate':
        rows.append(rows[-1])
    elif case == 'incomplete':
        rows.pop()
    data = artifact(rows)
    if case == 'missing_group':
        data[0]['data'].update(groups=2, questions=16)
    with pytest.raises(ValueError, match='duplicate|incomplete|panel size'):
        compare(*data, *data)
