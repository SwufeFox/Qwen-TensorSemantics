import pytest

from scripts.qwen_perception_recognition import outcomes


def test_sentence_priors_cannot_fake_an_interaction_or_two_correct_choices():
    scores = {('original',0):-1., ('original',1):-4., ('changed',0):-2., ('changed',1):-3.}
    result = outcomes(scores, 0)
    assert result['interaction'] == 2
    assert result['both_sentences_prefer_true_input']
    assert not result['correct_choice_on_both_inputs']
    reversing = outcomes(scores, 1)
    assert reversing['interaction'] == -result['interaction']
    assert not reversing['both_sentences_prefer_true_input']


@pytest.mark.parametrize('original_option', [0, 1])
def test_masked_identical_inputs_tie_even_when_qwen_prefers_one_caption(original_option):
    scores = {(world,option):(-2. if option else -.5) for world in ('original','changed') for option in (0,1)}
    result = outcomes(scores, original_option)
    assert result['interaction'] == 0
    assert not result['both_sentences_prefer_true_input']
    assert not result['correct_choice_on_both_inputs']
