import json
import math
import sys
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from scripts.qwen_perception_brief_fit import (
    _check_counterparts, _check_row_views, _first_difference, _offload_lookup, _source_contrast,
    _source_preference, _training_views, _view_loss,
    caption_loss, load_pairs, main, pair_schedule,
)


@pytest.mark.parametrize('tied', [True, False])
def test_offload_rejects_shared_or_trainable_input_weights(tied):
    from transformers import LlamaConfig, LlamaForCausalLM

    with torch.random.fork_rng(devices=[]):
        model = LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=8, intermediate_size=16,
                                             num_hidden_layers=1, num_attention_heads=2,
                                             tie_word_embeddings=tied))
    if tied:
        model.requires_grad_(False)
    with pytest.raises(ValueError, match='frozen, untied'):
        _offload_lookup(model)


def test_view_equivalence_preserves_labels_nulls_bag_lengths_and_time_order():
    names = dict(name='station', type='nominal', labels=['A', 'B'])
    dates = dict(name='date', type='temporal', labels=['Mon', 'Tue'])
    original = dict(kind='set', unit='pp', field='errors', axes=[names, dates],
                    values=[[[0, None], []], [[1, 1], [2]]])
    new_names = dict(names, labels=['B', 'A'])
    changed = dict(original, axes=[new_names, dates], values=original['values'][::-1])
    pair = dict(id='case', original=original, changed=changed)
    captions = {('case', w): 'Only B has observations on Tuesday.' for w in ('original', 'changed')}
    _check_row_views(pair, captions)
    for bad in [dict(changed, unit='bp'), dict(changed, values=original['values']),
                dict(changed, values=[[[1], [2]], [[0, None], []]]),
                dict(changed, values=[[[1, 1], [2]], [[0, 0], []]]),
                dict(changed, axes=[new_names, dict(dates, labels=['Tue', 'Mon'])])]:
        with pytest.raises(ValueError, match='measurements or metadata'):
            _check_row_views(dict(pair, changed=bad), captions)
    ordered = dict(original, axes=[dict(names, type='temporal'), dates])
    with pytest.raises(ValueError, match='nominal'):
        _check_row_views(dict(pair, original=ordered), captions)
    with pytest.raises(ValueError, match='shared caption'):
        _check_row_views(pair, {**captions, ('case', 'changed'): 'Different target.'})


def test_reassignment_requires_the_same_values_at_both_orders_and_the_same_prompt():
    a = dict(axes=[{'labels': ['A', 'B']}], values=[[[0, None], []], [[1, 1], [2]]])
    b = dict(a, values=a['values'][::-1])
    x = dict(id='x', counterpart='y', prompt='Describe.', original=a, changed=dict(b, axes=[{'labels': ['B', 'A']}]))
    y = dict(id='y', counterpart='x', prompt='Describe.', original=b, changed=dict(a, axes=x['changed']['axes']))
    captions = {('x', 'original'): 'Only B.', ('y', 'original'): 'Only A.'}
    _check_counterparts([x, y], captions)
    for bad in [dict(y, counterpart='z'), dict(y, prompt='Other.'), dict(y, changed=x['changed']),
                dict(y, original=dict(b, values=[[[1, 1], [2]], [[0, 0], []]])),
                dict(y, original=dict(b, axes=x['changed']['axes']))]:
        with pytest.raises(ValueError, match='counterpart'):
            _check_counterparts([x, bad], captions)


@pytest.mark.parametrize('target,alternative,position,own,rival', [([7, 6], [7, 9, 8], 1, 6, 9),
                                                                 ([7], [7, 9], 1, 2, 9),
                                                                 ([7, 6], [7], 1, 6, 2)])
def test_counterpart_contrast_uses_only_shared_history_and_both_views(target, alternative, position, own, rival):
    from transformers import LlamaConfig, LlamaForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(756)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=19, hidden_size=8, intermediate_size=16,
                                            num_hidden_layers=1, num_attention_heads=2)).eval()
    tok = SimpleNamespace(eos_token_id=2, encode=lambda text, add_special_tokens: text)
    rows = {'original': [3, 4], 'changed': [4, 3]}
    prefixes = {k: model.get_input_embeddings()(torch.tensor(ids)).detach() for k, ids in rows.items()}
    terms = {}
    actual = _view_loss(model, tok, prefixes, [11], target, 0., alternative=alternative,
                        contrast_weight=.125, terms=terms)[0]
    term = terms['contrast']
    base = _view_loss(model, tok, prefixes, [11], target, 0.)[0]
    choices = torch.stack([model(input_ids=torch.tensor([[*r, 11, 7]]), use_cache=False).logits[0, -1, [own, rival]]
                           for r in rows.values()])
    expected = torch.nn.functional.cross_entropy(choices, torch.zeros(2, dtype=torch.long)) * .125
    assert (term['position'], term['own'], term['rival']) == (position, own, rival)
    torch.testing.assert_close(actual - base, expected)
    parameter = model.get_output_embeddings().weight
    torch.testing.assert_close(torch.autograd.grad(actual - base, parameter)[0],
                               torch.autograd.grad(expected, parameter)[0])


@pytest.mark.parametrize('weight', [0., 1.])
def test_cross_view_loss_matches_native_ce_and_both_kl_gradients_including_eos(weight):
    from transformers import LlamaConfig, LlamaForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(755)
        lm = LlamaForCausalLM(LlamaConfig(vocab_size=23, hidden_size=8, intermediate_size=16,
                                         num_hidden_layers=1, num_attention_heads=2)).eval()
    tok = SimpleNamespace(eos_token_id=2, encode=lambda text, add_special_tokens: [7, 6])
    rows = {'original': [3, 4, 5], 'changed': [5, 3, 4]}
    prefixes = {k: lm.get_input_embeddings()(torch.tensor(ids)).detach() for k, ids in rows.items()}
    loss, _, divergence, count = _view_loss(lm, tok, prefixes, [11], 'example', weight)
    assert count == 3
    logits = [lm(input_ids=torch.tensor([[*ids, 11, 7, 6]]), use_cache=False).logits[0, -3:]
              for ids in rows.values()]
    labels = torch.tensor([7, 6, 2])
    native = sum(torch.nn.functional.cross_entropy(x, labels) for x in logits) / 2
    p, q = [torch.distributions.Categorical(logits=x) for x in logits]
    kl = torch.distributions.kl_divergence
    regularizer = (kl(p, q) + kl(q, p)).mean() / 2
    expected = native + weight * regularizer
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(divergence, regularizer, atol=1e-7, rtol=1e-4)
    parameter = lm.get_output_embeddings().weight
    actual_grad, = torch.autograd.grad(loss, parameter)
    reference_grad, = torch.autograd.grad(expected, parameter)
    torch.testing.assert_close(actual_grad, reference_grad)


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


@pytest.mark.parametrize('prompt', [' ', {'original': 'true', 'changed': 'false'}])
def test_shared_training_prompt_cannot_be_empty_or_reveal_world_by_construction(tmp_path, prompt):
    objects = write_rows(tmp_path / 'objects', [dict(id='A', original={}, changed={}, prompt=prompt)])
    targets = write_rows(tmp_path / 'targets', [dict(id='A', world='original', caption='true'),
                                                dict(id='A', world='changed', caption='false')])
    with pytest.raises(ValueError, match='shared'):
        load_pairs(objects, targets)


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


def test_reference_preference_ignores_existing_bias_and_penalizes_shared_drift():
    reference = torch.tensor([2., 8., 5., 1.])
    gain, rank, anchor = _source_preference(reference, reference, 1, .1)
    assert gain == 0 and anchor == 0 and rank.item() == pytest.approx(.1 * math.log(2))
    shift = torch.tensor([1., -2., 1., -2.])
    gain2, rank2, anchor2 = _source_preference(reference + shift, reference, 1, .1)
    assert gain2 == 0 and rank2 == rank and anchor2 == pytest.approx(12.5)


@pytest.mark.parametrize('polarity', [-1, 1])
def test_preference_trains_both_source_directions_without_rewarding_shared_style(polarity):
    reference = torch.tensor([.25, 1., 1., .5])
    current = reference.clone().requires_grad_(True)
    _, rank, penalty = _source_preference(current, reference, polarity, .1)
    (rank + penalty).backward()
    torch.testing.assert_close(current.grad, polarity * torch.tensor([.25, -.25, -.25, .25]))
    gain, improved, drift = _source_preference(current.detach() - current.grad, reference, polarity, .1)
    assert gain * polarity > 0 and improved < rank and drift == 0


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


@pytest.mark.parametrize('left,right,common', [([4, 7], [3, 7], 0), ([4, 3, 4], [4, 3, 7], 2),
                                               ([4, 3], [4, 3, 7], 2), ([4, 3, 7], [4, 3], 2)])
def test_only_the_first_different_token_or_stop_is_scored(left, right, common):
    from transformers import LlamaConfig, LlamaForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(754)
        lm = LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                                         num_attention_heads=1, num_key_value_heads=1)).eval()
    tokenizer = SimpleNamespace(eos_token_id=2)
    position = _first_difference(left, right)
    assert position == common
    with torch.no_grad():
        prefix = lm.get_input_embeddings()(torch.tensor([11, 12]))
        context = torch.tensor([[11, 12, 5, *left[:common]]])
        native = lm(input_ids=context, use_cache=False).logits[0, -1].log_softmax(-1)
        for ids in (left, right):
            loss, count = caption_loss(lm, tokenizer, prefix, [5], ids, position=position)
            assert count == 1
            torch.testing.assert_close(loss, -native[(ids + [2])[common]])


def test_identical_tokenizations_have_no_discriminating_supervision():
    with pytest.raises(ValueError, match='identical'):
        _first_difference([1, 2], [1, 2])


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
