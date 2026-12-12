import random
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_perception_grounded import (MODEL_9B, REVISION, informative_positions, language_parameters,
                                            load_language, supervision)
from tensor_semantics.qwen import ATTENTION_PROJECTIONS, LORA_PROJECTIONS, LORA_RANK


@pytest.mark.parametrize('kind', ['matrix', 'set'])
@pytest.mark.parametrize('task', ['readback', 'open'])
def test_paired_supervision_tracks_whole_object(kind, task):
    obj = dict(kind=kind, dates=['2001-01-02', '2001-01-03'], assets=['Copper', 'Silver'], unit='units',
               values=[[1., None], [0., -2.]] if kind == 'matrix' else [[[1., None], []], [[0.], [-2.]]])
    changed, prompt, (base, shifted), delta = supervision(obj, task, random.Random(745))
    assert changed['dates'] == obj['dates'] and changed['assets'] == obj['assets']
    assert changed['values'] == ([[1. + delta, None], [delta, -2. + delta]] if kind == 'matrix'
                                 else [[[1. + delta, None], []], [[delta], [-2. + delta]]])
    assert base != shifted
    if task == 'readback':
        import json
        coords = [line.split(' / ') for line in prompt.splitlines()[1:]]
        for target, world in ((base, obj), (shifted, changed)):
            assert json.loads(target) == [world['values'][obj['dates'].index(date)][obj['assets'].index(json.loads(asset))]
                                          for date, asset in coords]
    else:
        from scripts.qwen_perception_data import train_caption
        # Both captions must be attainable from the exact same coordinate/style draw.
        assert any((train_caption(obj, random.Random(seed), style), train_caption(changed, random.Random(seed), style))
                   == (base, shifted) for seed in range(100) for style in range(4))


def test_focus_excludes_shared_intro_and_learns_shorter_answer_termination():
    assert informative_positions([8, 2, 9], [8, 2, 4]) == ([2], [2])
    assert informative_positions([8, 2], [8, 2, 4]) == ([2], [2])


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = nn.ModuleDict({'default': nn.Linear(2, LORA_RANK, bias=False)})
        self.lora_B = nn.ModuleDict({'default': nn.Linear(LORA_RANK, 2, bias=False)})
        nn.init.zeros_(self.lora_B['default'].weight)
        self.merged = False
        self.active_adapters = ['default']
        self.disable_adapters = True

    def enable_adapters(self, enabled):
        self.disable_adapters = not enabled
        self.requires_grad_(enabled)


def backbone():
    lm = nn.Module()
    lm.config = SimpleNamespace(hidden_size=4096, num_hidden_layers=32, _commit_hash=REVISION)
    lm.model = nn.Module()
    lm.model.layers = nn.ModuleList(nn.Module() for _ in range(32))
    targets = {}
    for idx in MARKET_LAYERS:
        for block, projections in [('mlp', LORA_PROJECTIONS), ATTENTION_PROJECTIONS['full_attention']]:
            lm.model.layers[idx].add_module(block, nn.ModuleDict({key: Projection() for key in projections}))
            targets.update({f'model.layers.{idx}.{block}.{key}': LORA_RANK for key in projections})
    lm.tensor_semantics_lora = dict(targets=targets, alpha_over_rank=2., attention_lora=True)
    return lm


def test_loading_exact_final_block_and_pairing(tmp_path):
    lm = backbone()
    params = language_parameters(lm)
    assert len(params) == 14 and all(k.startswith('model.layers.31.') for k in params)
    language = {k: torch.full_like(p, 0.75) for k, p in params.items()}
    state = dict(base=MODEL_9B, revision=REVISION, steps=192, numeric_adapter_sha256='a'*64, language=language)
    path = tmp_path / 'language.pt'
    torch.save(state, path)
    assert load_language(lm, path, expected_numeric_sha='a'*64) is lm
    assert all(torch.equal(p, language[k]) for k, p in params.items())
    assert not lm.training and not any(p.requires_grad for p in lm.parameters())
    assert all(not lm.get_submodule(k).disable_adapters for k in lm.tensor_semantics_lora['targets'])
    with pytest.raises(ValueError, match='hash'):
        load_language(lm, path, expected_numeric_sha='b'*64)
    for mutation in [dict(revision='wrong'), dict(language=dict(list(language.items())[1:])),
                     dict(language={**language, 'other.weight': torch.ones(2)})]:
        torch.save(dict(state, **mutation), path)
        with pytest.raises(ValueError):
            load_language(lm, path)


def test_switching_language_depth_replaces_the_entire_previous_update(tmp_path):
    lm = backbone()
    last, middle = MARKET_LAYERS[-1], MARKET_LAYERS[-2]
    path = tmp_path / 'language.pt'
    saved = {}
    for layer, value in ((last, 0.25), (middle, 0.5)):
        weights = {k: torch.full_like(p, value) for k, p in language_parameters(lm, layer).items()}
        saved[layer] = dict(base=MODEL_9B, revision=REVISION, steps=2, numeric_adapter_sha256='a'*64, language=weights)
        if layer != last:
            saved[layer]['language_layer'] = layer
    for layer in (last, middle, last):
        torch.save(saved[layer], path)
        load_language(lm, path, expected_numeric_sha='a'*64)
        for name, param in lm.named_parameters():
            if name in saved[layer]['language']:
                assert torch.equal(param, saved[layer]['language'][name])
            elif '.lora_B.' in name:
                assert torch.count_nonzero(param) == 0
    torch.save({**saved[last], 'language_layer': middle}, path)
    with pytest.raises(ValueError, match='weights'):
        load_language(lm, path)
    assert all(torch.equal(p, saved[last]['language'][name]) for name, p in language_parameters(lm).items())


def test_transfer_preserves_the_intermediate_block_instead_of_overwriting_it(tmp_path):
    from scripts.qwen_perception_brief_fit import _start_language

    lm = backbone()
    layer = MARKET_LAYERS[-2]
    params = _start_language(lm, layer, 'a'*64, None)
    for name, tensor in params.items():
        last = name.replace(f'layers.{layer}.', f'layers.{MARKET_LAYERS[-1]}.')
        torch.testing.assert_close(tensor, lm.get_parameter(last))
    weights = {name: torch.full_like(p, 0.125) for name, p in params.items()}
    checkpoint = tmp_path / 'language.pt'
    torch.save(dict(base=MODEL_9B, revision=REVISION, steps=5, language_layer=layer,
                    numeric_adapter_sha256='a'*64, language=weights), checkpoint)
    transferred = _start_language(lm, layer, 'a'*64, checkpoint)
    assert transferred.keys() == weights.keys()
    for name, param in transferred.items():
        torch.testing.assert_close(param, weights[name])
    with pytest.raises(ValueError, match='unselected'):
        _start_language(lm, MARKET_LAYERS[-1], 'a'*64, checkpoint)
    with pytest.raises(ValueError, match='hash'):
        _start_language(lm, layer, 'b'*64, checkpoint)
