from collections import Counter
from datetime import date
from hashlib import sha256
import json
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')

from scripts.chatts_finance_panel import finance_cases, score_response
from scripts.qwen_cell_binding_data import binding_scenes


PANEL = Path(__file__).resolve().parents[1] / 'records/qwen-evidence/generic-modality/seed741'


@pytest.fixture(scope='module')
def cases():
    return finance_cases(PANEL)


@pytest.fixture(scope='module')
def archive():
    meta = json.loads((PANEL / 'panel.json').read_text(encoding='utf-8'))
    with np.load(PANEL / 'panel.npz', allow_pickle=False) as data:
        return meta, data['values'], data['observed']


def test_full_fields_and_frozen_correlation_cases(cases, archive):
    meta, raw, observed = archive
    assert len({c['id'] for c in cases}) == 72
    assert Counter(c['task'] for c in cases) == dict(correlation=16, trend=16, compare=16, readback=24)
    by_day = {g['day']: g for g in meta['groups']}
    for c in cases:
        group = by_day[c['day']]
        assert c['assets'] == tuple(group['assets']) and len(c['assets']) == 30
        assert c['dates'] == tuple(map(date.fromisoformat, group['dates']))
        assert c['values'].shape == (60, 30) and c['values'].dtype.kind == 'f'
        assert c['units'] == meta['units'] and c['source']
        if c['task'] != 'compare':
            assert c['operands'] == ()
    indexes = {g['day']: i for i, g in enumerate(meta['groups']) if g['task'] == 'correlation'}
    corr = [c for c in cases if c['task'] == 'correlation']
    assert sorted({c['day'] for c in corr}) == sorted(indexes)[:4]
    for c in corr:
        i, v, q = indexes[c['day']], c['variant'], c['question_index']
        group = meta['groups'][i]
        np.testing.assert_equal(c['values'], raw[i, v])
        np.testing.assert_array_equal(np.isfinite(c['values']), observed[i, v])
        assert c['question'] == group['questions'][q]
        assert c['gold'] is group['gold'][v][q]


def test_trend_changes_only_whole_natural_columns(cases, archive):
    meta, raw, _ = archive
    levels = {g['day']: raw[i, 0] for i, g in enumerate(meta['groups']) if g['task'] == 'level'}
    days = {c['day'] for c in cases if c['task'] == 'correlation'}
    trend = {(c['day'], c['variant'], c['question_index']): c for c in cases if c['task'] == 'trend'}
    assert {day for day, _, _ in trend} == days
    for day in days:
        base = levels[day]
        columns = [trend[day, 0, q]['coords']['first'][1] for q in (0, 1)]
        assert columns[0] != columns[1]
        expected = base.copy()
        expected[:, columns] = base[:, columns[::-1]]
        for v in (0, 1):
            for q, col in enumerate(columns):
                c = trend[day, v, q]
                np.testing.assert_equal(c['values'], (base, expected)[v])
                assert c['coords'] == dict(first=(0, col), last=(59, col))
                assert c['assets'][col] in c['question']
                assert c['question'] == trend[day, 1-v, q]['question']
                first, last = c['values'][[0, -1], col]
                assert np.isfinite([first, last]).all() and first != last
                assert c['gold'] is bool(last > first)
                assert c['gold'] is not trend[day, 1-v, q]['gold']
                assert c['gold'] is not trend[day, v, 1-q]['gold']


def test_binding_inputs_questions_and_readback_cells_match_previous_scenes(cases):
    scenes = {s.day: s for s in binding_scenes(PANEL, 741)[:4]}
    for task in ('compare', 'readback'):
        subset = [c for c in cases if c['task'] == task]
        assert {c['day'] for c in subset} == scenes.keys()
        for c in subset:
            scene = scenes[c['day']]
            q, v = c['question_index'], c['variant']
            matrix = scene.values[v]
            np.testing.assert_equal(c['values'], matrix)
            if task == 'compare':
                left, right = scene.targets['compare'][q], scene.targets['anchor']
                assert c['coords'] == dict(left=left, right=right)
                assert c['operands'] == (round(float(matrix[left]), 2), round(float(matrix[right]), 2))
                assert c['question'] == scene.questions[task][q]
                assert c['gold'] is scene.gold[task][v][q]
            else:
                point = (scene.targets['compare'][0], *scene.targets['missing'])[q]
                assert c['coords'] == dict(value=point)
                row, col = point
                assert c['question'] == f'What is the return for {scene.assets[col]} on {scene.dates[row].isoformat()}?'
                if np.isnan(matrix[point]):
                    assert c['gold'] is None
                else:
                    assert c['gold'] == round(float(matrix[point]), 2)
    readback = [c for c in cases if c['task'] == 'readback' and c['question_index'] in (1, 2)]
    for day in scenes:
        for q in (1, 2):
            assert {c['gold'] for c in readback if c['day'] == day and c['question_index'] == q} == {0., None}


def test_corrupt_digest_and_observed_mask(archive, tmp_path):
    meta, raw, observed = archive
    path = tmp_path / 'panel.npz'
    mask = observed.copy()
    mask[0, 1, 0, 29] = ~mask[0, 1, 0, 29]
    np.savez_compressed(path, values=raw, observed=mask)
    (tmp_path / 'panel.json').write_text(json.dumps(meta), encoding='utf-8')
    with pytest.raises(ValueError, match='SHA-256'):
        finance_cases(tmp_path)
    meta = dict(meta, values_sha256=sha256(path.read_bytes()).hexdigest())
    (tmp_path / 'panel.json').write_text(json.dumps(meta), encoding='utf-8')
    with pytest.raises(ValueError, match='observed mask'):
        finance_cases(tmp_path)


@pytest.mark.parametrize(('text', 'answer', 'kind'), [
    ('<think>{"answer":true}</think>\nFinal:\n```json\n{"answer":false}\n```', False, 'json'),
    ('Example {"answer":true}. My result is {"reason":"} in a string", "answer":false}.', False, 'json'),
    ('{"answer":true}<think>{"answer":false}', True, 'json'),
    ('thinking {"answer":true}</think>\nFalse.', False, 'standalone_boolean'),
    ('{"answer":true}\n**False**', False, 'standalone_boolean'),
    ('```\nTRUE\n```', True, 'standalone_boolean'),
    ('true\nMore thinking.\n', None, 'unparsed'),
    ('Perhaps true, perhaps false.', None, 'unparsed'),
    ('<think>\ntrue', None, 'unparsed'),
    ('{"answer":\ntrue', None, 'unparsed'),
    ('{"scratch":{"answer":true}', None, 'unparsed'),
    ('[{"answer":true}]', None, 'invalid_schema'),
    ('{"answer":true} then {"answer":"false"}', None, 'json'),
    ('{"answer":true,"answer":false}', None, 'json'),
    ('{"answer":1}', None, 'json'),
])
def test_boolean_parser_uses_final_response_without_gold(text, answer, kind):
    for gold in (True, False):
        row = score_response(dict(task='trend', gold=gold), text)
        assert row['format_kind'] == kind and row['answer'] is answer
        assert row['valid'] is (answer is not None)
        assert row['correct'] is (answer is gold)


@pytest.mark.parametrize(('text', 'left', 'right', 'answer', 'exact', 'agrees', 'error'), [
    ('{"left":-0.20,"right":-0.14,"answer":false}', -.2, -.14, False, True, True, None),
    ('{"right":-0.14,"answer":true,"left":-0.20}', -.2, -.14, True, True, False, 'incorrect_operation'),
    ('{"left":-2,"right":-1,"answer":false}', -2., -1., False, False, True, 'incorrect_operands'),
    ('{"left":-1,"right":-2,"answer":false}', -1., -2., False, False, False, 'incorrect_operands_and_operation'),
    ('{"answer":false}', None, None, False, False, None, 'invalid_evidence'),
    ('false', None, None, False, False, None, 'invalid_evidence'),
    ('{"left":"-0.2","right":-0.14,"answer":false}', None, -.14, False, False, None, 'invalid_evidence'),
    ('{"left":true,"right":null,"answer":false}', None, None, False, False, None, 'invalid_evidence'),
    ('{"left":-0.20,"right":-0.14}', -.2, -.14, None, True, None, 'invalid_answer'),
])
def test_compare_keeps_boolean_even_without_evidence(text, left, right, answer, exact, agrees, error):
    result = score_response(dict(task='compare', operands=(-.2, -.14), gold=False), text)
    assert (result['left'], result['right']) == (left, right)
    assert result['answer'] is answer and result['valid'] is (answer is not None)
    assert result['evidence_valid'] is (left is not None and right is not None)
    assert result['correct'] is (answer is False) and result['both_exact'] is exact
    assert result['strict'] is (answer is False and exact) and result['agrees_with_written'] is agrees
    assert result['error'] == error


@pytest.mark.parametrize(('gold', 'text', 'valid', 'correct', 'error'), [
    (None, 'Final: {"value":null}', True, True, None),
    (0., '{"value":-0.00}', True, True, 0.),
    (0., '{"value":null}', True, False, None),
    (None, '{"value":0}', True, False, None),
    (-.14, '{"value":-14e-2}', True, True, 0.),
    (-.14, '{"value":-0.1401}', True, False, .0001),
    (-.14, '{"value":-0.1400000000000000000001}', True, False, 1e-22),
    (None, '{"answer":null}', False, False, None),
    (None, '{"value":"null"}', False, False, None),
    (None, '{"value":NaN}', False, False, None),
    (None, '{"value":1e9999}', False, False, None),
    (0., '{"value":false}', False, False, None),
    (0., '0', False, False, None),
    (0., '{"value":0,"value":0}', False, False, None),
])
def test_readback_distinguishes_missing_zero_and_numeric_error(gold, text, valid, correct, error):
    result = score_response(dict(task='readback', gold=gold), text)
    assert result['valid'] is valid and result['correct'] is correct
    assert (result['error'] is None) is correct
    assert result['numeric_error'] == error
