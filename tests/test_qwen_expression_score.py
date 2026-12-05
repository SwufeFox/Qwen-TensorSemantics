from itertools import product

import pytest

from scripts.qwen_expression_score import grade, summarize


def comparison(key, left, right, answer, **fields):
    row = dict(id=key, kind='core', op='mean', predicate='gt', left=left, right=right, gold=answer,
               window=0, interior=0, endpoints=0, reference_id=None, pair=None, order=None)
    return row | fields


def core_table():
    rows = []
    for w, i, e, op in product(range(4), (0, 1), (0, 1), ('mean', 'delta')):
        answer = bool(i) if op == 'mean' else bool(e)
        rows.append(comparison(f'{w}/{i}/{e}/{op}', '0.002' if answer else '-0.002', '0', answer,
                               window=w, interior=i, endpoints=e, op=op))
    return rows


def response(row, answer=None):
    answer = row['gold'] if answer is None else answer
    return dict(id=row['id'], completion=(f'{{"left":{row["left"]},"right":{row["right"]},'
                                          f'"answer":{str(answer).lower()}}}'))


def test_decision_operand_accuracy_and_consistency_are_independent():
    gold = comparison('a', '-0.024', '-0.026', True)
    right_answer = grade(gold, '{"left": -0.02400000000000000001, "right": -0.026, "answer": true}')
    assert right_answer['correct'] and right_answer['evidence_valid'] and right_answer['agrees_with_written']
    assert right_answer['right_exact'] and not right_answer['left_exact'] and not right_answer['strict']
    assert right_answer['left'] == '-0.02400000000000000001'
    wrong_answer = grade(gold, '{"left": -0.024, "right": -0.0260, "answer": false}')
    assert wrong_answer['both_exact'] and not wrong_answer['correct'] and not wrong_answer['strict']
    assert wrong_answer['agrees_with_written'] is False
    only_evidence = grade(gold, '{"left": -0.024, "right": -0.026}')
    assert only_evidence['both_exact'] and not only_evidence['valid'] and not only_evidence['strict']
    assert only_evidence['agrees_with_written'] is None


@pytest.mark.parametrize('completion,valid,parse_errors', [
    ('<think>false</think>\n**true**.', True, ['invalid_left', 'invalid_right']),
    ('{"left":true,"right":0,"answer":true}', True, ['invalid_left']),
    ('{"left":0,"right":false,"answer":true}', True, ['invalid_right']),
    ('{"left":0,"right":0,"answer":1}', False, ['invalid_answer']),
    ('{"left":"0","right":0,"answer":"true"}', False, ['invalid_answer', 'invalid_left']),
    ('{"left":0,"left":0,"right":0,"answer":true}', True, ['invalid_left']),
    ('{"left": 0, "right": 0, "answer": true', False, ['invalid_answer', 'invalid_left', 'invalid_right']),
])
def test_typed_fields_and_standalone_boolean(completion, valid, parse_errors):
    row = grade(comparison('a', '0', '0', True, predicate='le'), completion)
    assert row['valid'] is valid
    assert row['parse_errors'] == parse_errors
    assert not row['strict']


def test_equal_operands_follow_written_predicate():
    for pred, answer in [('gt', False), ('le', True)]:
        gold = comparison('t', '0', '0.000', answer, predicate=pred)
        good = grade(gold, response(gold)['completion'].replace('"left":0', '"left":-0'))
        assert good['agrees_with_written'] and good['strict']
        wrong = grade(gold, response(gold, not answer)['completion'])
        assert not wrong['agrees_with_written'] and not wrong['correct'] and wrong['both_exact']


def test_always_true_cannot_pass_flip_or_window_metrics():
    rows = core_table()
    report = summarize(rows, [response(r, True) for r in reversed(rows)])
    assert report['by_kind']['core']['correct'] == 16
    assert report['core']['windows'] == dict(total=4, correct_8_of_8=0, strict_8_of_8=0)
    for op, axis in product(('mean', 'delta'), ('interior', 'endpoints')):
        metric = report['core']['axes'][op][axis]
        should_flip = (op, axis) in [('mean', 'interior'), ('delta', 'endpoints')]
        assert metric['expected_change'] is should_flip
        assert (metric['both_correct'], metric['total']) == (0 if should_flip else 4, 8)
        assert metric['stable'] == metric['both_valid'] == 8
        assert metric['changed'] == 0


def test_one_expression_shortcut_fails_when_same_matrix_has_opposing_answers():
    rows = core_table()
    report = summarize(rows, [response(r, bool(r['interior'])) for r in rows])['core']
    assert report['by_op']['mean']['correct'] == 16
    assert report['by_op']['delta']['correct'] == 8
    assert report['axes']['mean']['interior']['both_correct'] == 8
    assert report['axes']['delta']['endpoints']['both_correct'] == 0
    assert report['axes']['delta']['interior']['changed'] == 8
    flips, same = (report['expression_pairs'][k] for k in ('gold_flips', 'gold_same'))
    assert flips['total'] == same['total'] == 8
    assert flips['both_correct'] == 0 and same['both_correct'] == 8
    assert flips['changed'] == 0 and report['windows']['correct_8_of_8'] == 0


def test_unparseable_missing_and_boolean_only_have_distinct_scores():
    rows = core_table()
    predictions = [response(r) for r in rows]
    missing, malformed, boolean_only = rows[0], rows[8], rows[16]
    predictions[8]['completion'] = 'maybe'
    predictions[16]['completion'] = str(boolean_only['gold']).lower()
    report = summarize(rows, predictions[1:])
    assert report['missing_ids'] == [missing['id']]
    scored = report['by_id']
    assert scored[missing['id']]['error'] == 'missing_prediction'
    assert scored[malformed['id']]['format_kind'] == 'unparsed' and not scored[malformed['id']]['valid']
    assert scored[boolean_only['id']]['correct'] and not scored[boolean_only['id']]['strict']
    assert report['core']['windows'] == dict(total=4, correct_8_of_8=2, strict_8_of_8=1)
    assert report['by_kind']['core']['total'] == 32
    assert report['core']['axes']['mean']['interior']['total'] == 8
    assert report['core']['axes']['mean']['interior']['both_valid'] == 6


def test_permutation_stability_does_not_reward_stable_wrong_answers():
    rows = core_table()
    copies = [r | dict(id=f"p-{r['id']}", kind='permutation', reference_id=r['id']) for r in rows]
    planned = rows + copies
    report = summarize(planned, [response(r, not r['gold']) for r in reversed(planned)])
    assert report['permutation'] == dict(without_reference=0, total=32, both_valid=32, both_correct=0,
                                         changed=0, stable=32)
    incomplete = summarize(planned, [response(r) for r in planned[1:]])['permutation']
    assert incomplete['stable'] == incomplete['both_correct'] == 31 and incomplete['total'] == 32


def test_point_readback_numeric_mae_and_missing_values():
    cases = [dict(id=str(i), kind='point', gold=target) for i, target in
             enumerate(['-0.032', '0', None, None, '0', '0', '0', '0'])]
    completions = ['```json\n{"value":-0.030}\n```', '{"value":-0}', '{"value":null}', '{"value":0}',
                   '{"value":null}', '{"value":true}', '0']
    report = summarize(cases, [dict(id=str(i), completion=s) for i, s in enumerate(completions)])
    p = report['point']
    assert (p['total'], p['valid'], p['correct'], p['gold_missing'], p['returned_missing']) == (8, 5, 2, 2, 2)
    assert p['numeric_pairs'] == 2 and p['mae'] == pytest.approx(.001)
    assert p['errors'] == dict(incorrect_value=1, missing_returned_as_number=1, number_returned_as_missing=1,
                               invalid_answer=2, missing_prediction=1)
    assert report['by_id']['2']['valid'] and report['by_id']['2']['answer'] is None
    assert report['by_id']['0']['numeric_error'] == pytest.approx(.002)
    assert report['by_id']['6']['numeric_error'] is None
    assert summarize(cases, [])['point']['mae'] is None


def test_scalar_complements_swaps_and_equal_edge():
    rows = []
    for family, pair in enumerate([('1', '2'), ('-1', '-2'), ('-3', '3'), ('0', '-4'), ('0', '0')]):
        for order in (range(1) if pair[0] == pair[1] else range(2)):
            a, b = pair[::-1] if order else pair
            for pred in ('gt', 'le'):
                gold = (int(a) > int(b)) == (pred == 'gt')
                rows.append(comparison(f'{family}/{order}/{pred}', a, b, gold, kind='scalar', op='scalar',
                                       window=None, interior=None, endpoints=None, pair=family, order=order, predicate=pred))
    report = summarize(rows, [response(r) for r in reversed(rows)])['scalar']
    assert report['complements']['both_correct'] == report['complements']['changed'] == 9
    assert report['swaps']['both_correct'] == report['swaps']['changed'] == 8
    assert report['ties']['strict'] == report['ties']['total'] == 2
    report = summarize(rows, [response(r, True) for r in rows])['scalar']
    assert report['complements']['both_correct'] == report['swaps']['both_correct'] == 0
    assert report['ties']['correct'] == 1
    with pytest.raises(ValueError, match='incomplete scalar'):
        summarize(rows[:-1], [])


def test_duplicate_unexpected_and_incomplete_tables_fail_loudly():
    rows = core_table()
    pred = response(rows[0])
    with pytest.raises(ValueError, match='duplicate gold'):
        summarize(rows + rows, [])
    with pytest.raises(ValueError, match='duplicate prediction'):
        summarize(rows, [pred, pred])
    with pytest.raises(ValueError, match='unexpected prediction'):
        summarize(rows, [pred | {'id': 'other'}])
    for malformed in (rows[:-1], rows[:-8], rows + [rows[0] | dict(id='extra')]):
        with pytest.raises(ValueError, match='core truth table'):
            summarize(malformed, [])
    with pytest.raises(ValueError, match='inconsistent core truth table'):
        summarize(rows[1:] + [rows[0] | dict(gold=not rows[0]['gold'])], [])
