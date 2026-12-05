from datetime import date, timedelta

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers')
import numpy as np

from scripts.qwen_cell_binding import branch_cache, cell_payload


def test_every_soft_pair_replaces_only_its_own_literal_in_industry_order():
    days = [date(2024, 1, 1) + timedelta(days=i) for i in range(11)]
    assets = ['Aero', 'Books']
    raw = np.arange(22, dtype=float).reshape(11, 2) / 100
    raw[2, 0], raw[8, 1] = np.nan, -1.20
    marks = (np.arange(22).reshape(2, 11).T % 2).astype(np.uint8)
    encode = lambda s: list(s.encode('utf-8'))
    text, _ = cell_payload(days, assets, raw, marks, encode, '', False)
    soft, positions = cell_payload(days, assets, raw, marks, encode, '', True)
    assert len(positions) == raw.size
    label = bytes(text).decode()
    assert '2024-01-03 [A]=null' in label and '2024-01-09 [B]=-1.20' in label
    assert '\nAero | 2024-01-11 [A]=0.20' in label
    filled = bytearray(soft)
    for pos, value in reversed(list(zip(positions, raw.T.flat, strict=True))):
        assert filled[pos:pos+2] == b'@@'
        filled[pos:pos+2] = ('null' if np.isnan(value) else f'{value:.2f}').encode()
    assert filled == bytes(text)


def test_hybrid_suffix_branches_own_all_four_state_lists():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache, Qwen3_5TextConfig

    config = Qwen3_5TextConfig(num_hidden_layers=2, layer_types=['linear_attention', 'full_attention'])
    prefix = Qwen3_5DynamicCache(config)
    for name, layer in [('conv_states', 0), ('recurrent_states', 0), ('key_cache', 1), ('value_cache', 1)]:
        getattr(prefix, name)[layer] = torch.tensor([[[[11.]]]])
    branches = branch_cache(prefix, 3, torch.device('cpu'))
    for name, layer in [('conv_states', 0), ('recurrent_states', 0), ('key_cache', 1), ('value_cache', 1)]:
        states = getattr(branches, name)[layer]
        states[0].fill_(5.)
        assert states.flatten().tolist() == [5., 11., 11.]
        assert getattr(prefix, name)[layer].flatten().tolist() == [11.]
