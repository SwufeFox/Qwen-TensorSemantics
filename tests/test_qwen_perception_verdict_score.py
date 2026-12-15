from itertools import product

import pytest

from scripts.qwen_perception_verdict_score import WORLDS, paired_effect, score_arm, summarize


def example():
    key, outputs = [], []
    for i, (source, world) in enumerate(product(WORLDS, repeat=2)):
        claim = 'A rises' if source == 'original' else 'B rises'
        truth = source == world
        key.append(dict(id=str(i), pair='p', scene='daily', year='2018', family='family', group='daily',
                        world=world, statement_source=source, truth=truth, assertion=source, claim=claim,
                        seen_claim=False))
        outputs.append(dict(id=str(i), world=world, question=claim, response=' TRUE ' if truth else 'False',
                            stop_reason='eos', first_token_logps={'true': -0.2 if truth else -2.,
                                                                'false': -2. if truth else -0.2}))
    return key, outputs


@pytest.mark.parametrize(('text', 'stop'), [('true', 'length'), ('true.', 'eos'), ('', 'eos')])
def test_invalid_answer_does_not_pass_on_logit_preference(text, stop):
    key, predictions = example()
    predictions[0].update(response=text, stop_reason=stop)
    score = summarize(score_arm(key, predictions[::-1]))
    assert score['valid'] == score['correct'] == 3
    assert score['both_per_claim'] == score['both_on_input'] == 1
    assert score['positive'] == 2 and score['preferred_four'] == 1
    assert score['all_four'] == 0


def test_blind_constant_and_systematically_reversed_votes():
    key, predictions = example()
    for p in predictions:
        p.update(response='true', first_token_logps={'true': -0.5, 'false': -1.5})
    score = summarize(score_arm(key, predictions))
    assert score['correct'] == score['ties'] == 2
    assert score['positive'] == score['both_per_claim'] == 0
    for k, p in zip(key, predictions, strict=True):
        p['response'] = str(not k['truth'])
    reverse = summarize(score_arm(key, predictions))
    assert reverse['correct'] == 0 and reverse['reverse_per_claim'] == 2
    with pytest.raises(ValueError, match='exactly one'):
        score_arm(key, predictions[1:] + predictions[1:2])


def test_flipping_calendar_years_keeps_same_year_clusters_together():
    # Equal weight for windows, including the window with only one eligible claim pair.
    a = [dict(scene=s, year=y, pair=i, all_four=correct) for i, (s, y, correct) in enumerate([
        ('a', 2018, True), ('a', 2018, False), ('b', 2018, True), ('c', 2019, True)])]
    b = [dict(row, all_four=False) for row in reversed(a)]
    delta = paired_effect(a, b)
    assert delta['source_difference'] == pytest.approx(5 / 6)
    assert delta['two_sided_year_tail'] == 0.5
    assert delta['by_year_contribution'][2018] == 0.5
    with pytest.raises(ValueError, match='same unique pairs'):
        paired_effect(a, b[1:])
