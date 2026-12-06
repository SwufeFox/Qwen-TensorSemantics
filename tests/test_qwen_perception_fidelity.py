from unittest.mock import patch

import pytest
import torch

from scripts import qwen_perception_fidelity as fidelity
from scripts.qwen_literal_alignment import ValueAdapter, WIDTH


class Characters:
    def __call__(self, text, **kwargs):
        return {'input_ids': list(map(ord, text))}

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))


BAGS = dict(kind='set', dates=['δ1', 'δ2'], assets=['A', 'B'], field='sample', unit='pp',
            values=[[[None, 0, 0.1, 0.1], []], [[-2], [0.5]]])


def test_source_scale_visibility_and_multiplicities():
    counts, error = fidelity.audit_object(BAGS, Characters(), '<user>', [-1, 1])
    assert counts['cells'] == 4
    assert counts['empty_cells'] == counts['missing'] == counts['observed_zero'] == 1
    assert counts['observed'] == 5
    assert counts['numeric_positions'] == 12
    assert counts['float32_roundoff'] == 2
    assert error == pytest.approx(1.4901161138336505e-9)
    assert counts['outside_knot_interval'] == 1
    assert counts['text_positions'] - counts['blank_positions'] == len('[0, 0.1, 0.1, null][][-2][0.5]') - 4


@pytest.mark.parametrize('corruption', ['raw', 'observed', 'slots', 'cell_ids', 'unit', 'text', 'blank'])
def test_rejects_corrupted_layout(corruption):
    render = fidelity.object_layout

    def corrupt(obj, tokenizer, arm, before):
        layout = render(obj, tokenizer, arm, before)
        if corruption == 'unit' and arm == 'text':
            layout.ids[layout.ids.index(ord('U'))] = ord('x')
        elif corruption in ('text', 'blank') and arm == corruption:
            layout.ids[layout.boundaries[0] - 2] = ord('x')
        elif arm == 'soft' and corruption in ('raw', 'observed', 'slots', 'cell_ids'):
            getattr(layout, corruption)[0] = {'raw': 0.5, 'observed': False, 'slots': 0, 'cell_ids': 1}[corruption]
        return layout

    with patch.object(fidelity, 'object_layout', corrupt), pytest.raises(ValueError):
        fidelity.audit_object(BAGS, Characters(), '')


def test_probe_reports_exact_collisions_after_bf16_cast():
    table = torch.empty(2, 2, WIDTH)
    table[0].fill_(1.)
    table[1].fill_(1.00001)
    adapter = ValueAdapter(torch.tensor([-1., 1.]), table, torch.zeros(2, WIDTH))
    result = fidelity.probe_slots(adapter, Characters(), '')
    assert result['zero_and_missing_distinct']
    assert [1, -1] in result['collisions']
    assert all(None not in collision for collision in result['collisions'])
