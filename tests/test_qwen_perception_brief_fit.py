import json
import math
import sys
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from scripts.qwen_perception_brief_fit import _source_contrast, _training_views, caption_loss, load_pairs, main, pair_schedule


def test_caption_control_has_equal_conditional_exposure_for_each_input():
    matched = list(pair_schedule(6, 4, 73, 'matched'))
    control = list(pair_schedule(6, 4, 73, 'decorrelated'))
    assert [row[:3] for row in control] == [row[:3] for row in matched]
    assert not any(swapped for _, _, _, swapped in matched)
    assert Counter((pair, swapped) for _, pair, _, swapped in control) == {
        (pair, swapped): 2 for pair in range(6) for swapped in (False, True)
    }
    for epoch in range(4):
        assert Counter(swapped for e, _, _, swapped in control if e == epoch) == {False: 3, True: 3}
    with pytest.raises(ValueError, match='two-epoch'):
        list(pair_schedule(6, 3, 73, 'decorrelated'))


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    return path


def test_published_training_updates_keep_authors_targets_across_both_epochs(tmp_path):
    pairs = [dict(id=i, original={'values': [i, i + 1]}, changed={'values': [i + 1, i]}) for i in range(6)]
    captions = [dict(id=i, caption=f' Source chart {i}.\n') for i in reversed(range(6))]
    pairs, descriptions = load_pairs(write_rows(tmp_path / 'objects', pairs),
                                     write_rows(tmp_path / 'captions', captions), published_captions=True)
    matched = list(pair_schedule(len(pairs), 2, 73, 'matched'))
    control = list(pair_schedule(len(pairs), 2, 73, 'decorrelated'))
    exposures = Counter()
    for true_step, control_step in zip(matched, control, strict=True):
        epoch, i, prompt, swap = control_step
        assert true_step[:3] == (epoch, i, prompt)
        assert _training_views(true_step[3], True) == (('original', 'original'),)
        ((world, target),) = _training_views(swap, True)
        exposures[epoch, i, world] += 1
        assert descriptions[pairs[i]['id'], target] == f' Source chart {i}.\n'
    for epoch in range(2):
        assert sum(exposures[epoch, i, 'changed'] for i in range(6)) == 3
        for i in range(6):
            assert exposures[epoch, i, 'original'] + exposures[epoch, i, 'changed'] == 1
    for i in range(6):
        assert exposures[0, i, 'original'] + exposures[1, i, 'original'] == 1


@pytest.mark.parametrize('object_ids,captions', [
    (['A'], []),
    (['A'], [{'id': 'A', 'caption': 'one'}, {'id': 'A', 'caption': 'two'}]),
    (['A'], [{'id': 'B', 'caption': 'unbound'}]),
    (['A', 'A'], [{'id': 'A', 'caption': 'ambiguous'}]),
    (['A'], [{'id': 'A', 'caption': ' \n '}]),
    (['A'], [{'id': 'A', 'world': 'changed', 'caption': 'alternative'}]),
])
def test_published_chart_requires_one_bound_caption(tmp_path, object_ids, captions):
    objects = [dict(id=i, original={}, changed={}) for i in object_ids]
    with pytest.raises(ValueError):
        load_pairs(write_rows(tmp_path / 'objects', objects), write_rows(tmp_path / 'captions', captions),
                   published_captions=True)


def test_two_caption_mode_still_trains_both_worlds_per_update(tmp_path):
    objects = write_rows(tmp_path / 'objects', [dict(id='A', original={}, changed={})])
    captions = write_rows(tmp_path / 'captions', [dict(id='A', world='changed', caption='Counterfactual.'),
                                                  dict(id='A', world='original', caption='Original.')])
    _, descriptions = load_pairs(objects, captions)
    for swap, expected in [(False, ['Original.', 'Counterfactual.']), (True, ['Counterfactual.', 'Original.'])]:
        views = _training_views(swap, False)
        assert [world for world, _ in views] == ['original', 'changed']
        assert [descriptions['A', target] for _, target in views] == expected


@pytest.mark.parametrize('polarity', [-1, 1])
def test_contrast_zero_margin_gradient(polarity):
    cells = torch.full((4,), 2., requires_grad=True)
    ce, margin, ranking = _source_contrast(cells, polarity)
    assert ce.item() == 2 and margin.item() == 0
    assert ranking.item() == pytest.approx(0.1 * math.log(2))
    (ce + ranking).backward()
    diagonal = 0.5 + polarity / 4
    assert cells.grad.tolist() == [diagonal, -polarity / 4, -polarity / 4, diagonal]


def test_contrast_cancels_source_and_caption_biases():
    cells = torch.tensor([[3., 7.], [5., 2.]])
    biased = cells + torch.tensor([[2.], [9.]]) + torch.tensor([4., 1.])
    for polarity in (-1, 1):
        ce, margin, ranking = _source_contrast(cells.flatten(), polarity)
        biased_ce, biased_margin, biased_ranking = _source_contrast(biased.flatten(), polarity)
        assert ce.item() == 2.5 and biased_ce > ce
        assert margin.item() == biased_margin.item() == 3.5
        assert ranking == biased_ranking


@pytest.mark.parametrize('polarity', [-1, 1])
def test_within_object_contrast_penalizes_one_incorrect_caption_preference(polarity):
    cells = torch.tensor([2., 2. - polarity, 2. + 2 * polarity, 2.], requires_grad=True)
    _, _, aggregate = _source_contrast(cells, polarity)
    _, _, within = _source_contrast(cells, polarity, within_object=True)
    assert aggregate.item() < 0.001
    assert within.item() == pytest.approx(0.5, abs=0.00001)
    within.backward()
    assert polarity * cells.grad[0] > 0.49
    assert abs(cells.grad[3]) < 0.00001


def test_decorrelated_polarities_balance_within_each_two_epoch_cycle():
    schedule = list(pair_schedule(7, 4, 83, 'decorrelated'))
    for cycle in (0, 1):
        for index in range(7):
            assert {swap for e, i, _, swap in schedule if i == index and e // 2 == cycle} == {True, False}


def test_source_contrast_and_published_cli_are_incompatible(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['fit', '--base9', 'base', '--adapter', 'adapter', '--objects', 'objects',
                                      '--captions', 'captions', '--out', 'out', '--alignment', 'matched',
                                      '--published-captions', '--source-contrast'])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert 'not allowed with argument --published-captions' in capsys.readouterr().err


def test_caption_gradient_reaches_the_numeric_prefix_through_a_frozen_decoder():
    from transformers import LlamaConfig, LlamaForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(754)
        config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                             num_attention_heads=2, num_key_value_heads=2)
        lm = LlamaForCausalLM(config).double().requires_grad_(False).eval()
        prefix = torch.randn(3, 16, dtype=torch.float64, requires_grad=True)
    tokenizer = SimpleNamespace(eos_token_id=2)
    loss, tokens = caption_loss(lm, tokenizer, prefix, [4, 5], [7, 8])
    grad, = torch.autograd.grad(loss, prefix)
    direction = grad / torch.linalg.vector_norm(grad)
    with torch.no_grad():
        low, _ = caption_loss(lm, tokenizer, prefix - 0.02 * direction, [4, 5], [7, 8])
        high, _ = caption_loss(lm, tokenizer, prefix + 0.02 * direction, [4, 5], [7, 8])
    assert tokens == 3
    assert high > loss > low
    assert (high - low).item() / 0.04 == pytest.approx(torch.linalg.vector_norm(grad).item(), rel=0.05)
    assert all(p.grad is None for p in lm.parameters())
