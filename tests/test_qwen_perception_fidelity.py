import json
from types import SimpleNamespace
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

    def corrupt(obj, tokenizer, arm, before, **kwargs):
        layout = render(obj, tokenizer, arm, before, **kwargs)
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


FRAMED = SimpleNamespace(field_frame=fidelity.DECIMAL_FRAME)
NAMED = dict(kind='matrix', field='annual measure', unit='USD', axes=[
    dict(name='survey year', type='temporal', labels=['2020', '2021', '2022']),
    dict(name='city', type='nominal', labels=['N | "Ω"'])], values=[[100], [100.1234567891], [101]])
FINANCIAL = dict(dates=['2002-01-02'], assets=['A', 'B', 'C'], axes=['date', 'asset', 'unordered broker'], fields=[
    dict(kind='matrix', name='close', definition='Closing price.', unit='USD',
         values=[[0, 999, None]], mask=[[True, False, True]]),
    dict(kind='set', name='estimates', definition='Broker estimates.', unit='USD',
         values=[[[1000], [2, 0, 2, 555, 777], [999]]],
         mask=[[[True], [True, True, True, False, True], [False]]], lengths=[[0, 4, 1]])])


def test_native_correction_cannot_hide_wrong_residual():
    render = fidelity.object_layout

    def corrupt(obj, tokenizer, arm, before, **kwargs):
        layout = render(obj, tokenizer, arm, before, **kwargs)
        if arm == 'soft':
            layout.raw[1] = 0.
        return layout

    with patch.object(fidelity, 'object_layout', corrupt), pytest.raises(ValueError, match='binary32 residual'):
        fidelity.audit_object(NAMED, Characters(), '', adapter=FRAMED)


@pytest.mark.parametrize('old,new', [('raw = 100 +', 'raw = 200 +'), ('1 * z', '2 * z'), ('1e-10,', '1e+01,'),
                                     ('(raw 100.1234567891)', '(raw 100.1234567892)'), ('survey year', 'survey date')])
def test_framed_audit_uses_rendered_header_and_literal(old, new):
    render = fidelity.object_layout

    def corrupt(obj, tokenizer, arm, before, **kwargs):
        layout = render(obj, tokenizer, arm, before, **kwargs)
        if arm == 'soft':
            text = tokenizer.decode(layout.ids)
            assert old in text
            layout.ids = list(map(ord, text.replace(old, new)))
        return layout

    with patch.object(fidelity, 'object_layout', corrupt), pytest.raises(ValueError):
        fidelity.audit_object(NAMED, Characters(), '', adapter=FRAMED)


def test_multifield_partial_masks_lengths_empty_bags_and_zero():
    counts, _ = fidelity.audit_object(FINANCIAL, Characters(), '<user>', [-6, 6], adapter=FRAMED)
    assert counts['objects'] == 1 and counts['framed_fields'] == 2 and counts['cells'] == 6
    assert counts['observed'] == counts['exact_source_reconstructions'] == counts['missing'] == 4
    assert counts['observed_zero'] == 2 and counts['empty_cells'] == 1 and counts['numeric_positions'] == 16
    assert counts['literal_corrections'] == counts['outside_knot_residuals'] == 0
    render = fidelity.render_object

    def truncate(*args, **kwargs):
        return render(*args, **kwargs)[:-1]

    with patch.object(fidelity, 'render_object', truncate), pytest.raises(ValueError, match='complete financial'):
        fidelity.audit_object(FINANCIAL, Characters(), '<user>', adapter=FRAMED)


def test_cli_counts_both_worlds_and_complete_framed_positions(tmp_path, monkeypatch):
    path, checkpoint, out = (tmp_path / name for name in ('objects.jsonl', 'adapter.pt', 'audit.json'))
    changed = dict(NAMED, values=list(reversed(NAMED['values'])))
    path.write_text(''.join(json.dumps(dict(world=w, obj=o)) + '\n' for w, o in
                            [('original', NAMED), ('changed', changed)]), encoding='utf8')
    adapter = ValueAdapter(torch.tensor([-.2, .2]), torch.zeros(2, 2, WIDTH), torch.zeros(2, WIDTH))
    torch.save(dict(base=fidelity.MODEL_9B, revision=fidelity.REVISIONS[fidelity.MODEL_9B],
                    adapter=adapter.state_dict(), field_frame=fidelity.DECIMAL_FRAME), checkpoint)
    tokenizer = Characters()
    monkeypatch.setattr(fidelity, 'checked_tokenizer', lambda _: tokenizer)
    monkeypatch.setattr(fidelity, 'chat_frame', lambda _: ('<user>', ''))
    monkeypatch.setattr('sys.argv', ['audit', '--tokenizer-dir', str(tmp_path), '--objects', str(path),
                                     '--adapter', str(checkpoint), '--out', str(out)])
    fidelity.main()
    report = json.loads(out.read_text())
    split, = report['splits']
    assert report['field_frame'] == fidelity.DECIMAL_FRAME
    assert report['bf16_probe']['rendered_residuals'][:2] == [0., 0.]
    assert report['bf16_probe']['rendered_observed'][:2] == [False, True]
    assert split['exact_source_reconstructions'] == split['observed'] == 6
    assert split['literal_corrections'] == split['outside_knot_residuals'] == 2
    for world, obj in [('original', NAMED), ('changed', changed)]:
        local = split['by_world'][world]
        assert local['observed'] == 3 and local['literal_corrections'] == 1
        for arm in ('soft', 'text'):
            layout = fidelity.object_layout(obj, tokenizer, arm, '<user>', adapter=FRAMED)
            assert local[f'{arm}_positions'] == len(layout.ids)


def test_native_fidelity_counts_decimal_and_exponent_digits_in_their_displayed_places():
    from scripts.qwen_perception_places import PlaceCodec

    codec = PlaceCodec(native_notation=True)
    with torch.no_grad():
        codec.linear.weight.zero_()
    obj = dict(kind='matrix', values=[[0.003, 100, 1e-7, None]])
    counts = fidelity.audit_places(obj, codec)
    assert counts == dict(native_decimal_values=3, digit_positions=10, correct_argmax_digits=6, correct_argmax_values=0)
