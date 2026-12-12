from itertools import product

from scripts.qwen_perception_logic_score import paired_difference


def test_counterfactuals_and_repeated_seeds_do_not_inflate_the_window_count():
    seeds = [1, 2, 3]
    scenes = ['a', 'b', 'c', 'd']
    scores = {(model, seed, scene, world): model == 'logic' and world == 'changed'
              for model, seed, scene, world in product(['logic', 'prose'], seeds, scenes, ['original', 'changed'])}
    result = paired_difference(scores, 'logic', 'prose', seeds, scenes)
    assert result['sign_flip_tail'] == 2 / 16
    assert result['difference'] == .5
    assert result['ci95'] == [.5, .5]
    paired = paired_difference(scores, 'logic', 'prose', seeds, scenes, both=True)
    assert paired['difference'] == 0 and paired['sign_flip_tail'] == 1
    # The same replies are tied at the window level when each method wins one side.
    for seed, scene in product(seeds, scenes):
        scores['prose', seed, scene, 'original'] = True
    tied = paired_difference(scores, 'logic', 'prose', seeds, scenes)
    assert tied['ci95'] == [0, 0] and tied['sign_flip_tail'] == 1
