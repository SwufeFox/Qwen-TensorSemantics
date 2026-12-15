import pytest

from scripts.qwen_perception_support_score import grade, summarize


def judgment(world, conclusion, missing='none', *, wrong_number=False, stop='eos'):
    winner = {'eligible_a': 'Coal', 'eligible_b': 'Food'}.get(world)
    hidden = {'gap_a': 'Coal', 'gap_b': 'Food'}.get(world, 'Steel')
    key = dict(world=world, subjects=['Coal', 'Food'], winner=winner, hidden=hidden)
    reply = dict(uid=world, id=world, stop=stop, response='Comparison of Coal and Food')
    vote = dict(conclusion=conclusion, missing_subject=missing)
    support = dict(supported_explanation=True, wrong_quantity=wrong_number,
                   wrong_scope=False, unsupported=False)
    return grade(key, reply, vote, support)


def test_refusing_everything_fails_even_when_both_critical_gaps_are_identified():
    rows = {w: judgment(w, 'insufficient', name) for w, name in (
        ('eligible_a', 'other'), ('eligible_b', 'other'), ('gap_a', 'first'), ('gap_b', 'second'))}
    totals = summarize({'day': rows})['totals']
    assert totals['false_refusals'] == totals['gaps'] == 2
    assert totals['both_directions'] == totals['four'] == 0


def test_unsupported_quote_separates_decision_from_full_explanation():
    rows = dict(eligible_a=judgment('eligible_a', 'first'),
                eligible_b=judgment('eligible_b', 'second', wrong_number=True),
                gap_a=judgment('gap_a', 'insufficient', 'first'),
                gap_b=judgment('gap_b', 'insufficient', 'second'))
    totals = summarize({'week': rows})['totals']
    assert totals['four'] == 1 and totals['four_strict'] == 0 and totals['strict'] == 3
    del rows['gap_b']
    with pytest.raises(ValueError, match='incomplete evidence intervention'):
        summarize({'week': rows})


def test_generic_or_misattributed_gap_and_truncated_decision_fail():
    assert not judgment('gap_a', 'insufficient')['correct']
    assert not judgment('gap_a', 'insufficient', 'second')['correct']
    assert not judgment('gap_b', 'insufficient', 'both')['correct']
    assert not judgment('eligible_a', 'first', stop='length')['correct']
    assert judgment('gap_a', 'second')['committed']
