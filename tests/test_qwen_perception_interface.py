import copy
from hashlib import sha256
import json
import random

import pytest

torch = pytest.importorskip('torch')
from scripts.qwen_literal_alignment import load_value_adapter
from scripts.qwen_perception_fit import HISTORICAL_SHA256, readback, schedule, training_pool
from scripts.qwen_perception_interface import (DECIMAL_FRAME, FORMAT, LITERAL_CHECKPOINT, ObjectAdapter,
                                               cell_text, load_adapter, object_layout, render_object)
from tensor_semantics.qwen import MODEL_9B, REVISIONS


class ByteTokenizer:
    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return {'input_ids': list(text.encode())}


def sample(kind='matrix'):
    return dict(kind=kind, dates=['2005-01-11', '2005-01-12'], assets=['store', 'lab'],
                field='meter reading', unit='millivolts', values=(
                    [[-12.375, None], [0, 421.75]] if kind == 'matrix' else
                    [[[3, None, -5, 3], []], [[None], [0]]]))


def byte_embedding():
    return torch.nn.Embedding.from_pretrained(torch.arange(256, dtype=torch.float64)[:, None], freeze=True)


def bytes_text(embedded):
    return bytes(embedded[:, 0].long().tolist()).decode()


def test_each_scalar_replaced_in_place_with_raw_value_and_mask_no_question_leakage():
    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.))

        def forward(self, values, observed):
            return torch.stack((self.scale * values, observed.float()), dim=1).unsqueeze(-1)

    tok, emb, obj, adapter = ByteTokenizer(), byte_embedding(), sample(), Probe()
    native = bytes_text(render_object(obj, tok, 'text', adapter=None, embedding=emb, before='<user>'))
    assert native.startswith('<user>Field: "meter reading". Unit: "millivolts".')
    assert 'Date | "store" | "lab" |\n2005-01-11 | -12.375 |null |\n2005-01-12 | 0 |421.75 |' in native
    layout = object_layout(obj, tok, 'soft', '<user>')
    scaffold = bytes(layout.ids).decode()
    assert '-12.375' not in scaffold and '421.75' not in scaffold
    slots = torch.tensor(layout.slots)
    # Non-contract fields must never enter the soft payload, even if added upstream.
    output = render_object(dict(obj, gold='LEAK', question='LEAK', facts='LEAK'), tok, 'soft', adapter=adapter,
                           embedding=emb, before='<user>')
    assert output.dtype == emb.weight.dtype
    assert output[slots].flatten().tolist() == [-12.375, 0., 0., 421.75]
    assert output[slots + 1].flatten().tolist() == [1., 0., 1., 1.]
    keep = torch.ones(len(layout.ids), dtype=torch.bool)
    keep[slots] = keep[slots + 1] = False
    assert torch.equal(output[keep], emb(torch.tensor(layout.ids))[keep])
    output[slots].sum().backward()
    assert adapter.scale.grad.item() == pytest.approx(409.375)
    assert emb.weight.grad is None
    with pytest.raises(ValueError, match='requires an adapter'):
        render_object(obj, tok, 'soft', adapter=None, embedding=emb, before='')


def test_bags_keep_multiplicity_masks_empty_and_permutation_invariance():
    tok, emb, obj = ByteTokenizer(), byte_embedding(), sample('set')
    reordered = copy.deepcopy(obj)
    reordered['values'][0][0].reverse()
    for arm in ('text', 'soft'):
        a, b = (object_layout(x, tok, arm, 'USER') for x in (obj, reordered))
        assert a == b
    text = bytes_text(render_object(obj, tok, 'text', adapter=None, embedding=emb, before='USER'))
    assert '[-5, 3, 3, null] |[] |' in text and '[null] |[0] |' in text
    layout = object_layout(obj, tok, 'soft', 'USER')
    assert layout.raw == [-5, 3, 3, 0, 0, 0]
    assert layout.observed == [True, True, True, False, False, True]
    assert layout.cell_ids == [0, 0, 0, 0, 2, 3]
    altered = dict(obj, values=[[[], [1, 200]], [[12, None], []]])
    kwargs = dict(adapter=None, embedding=emb, before='USER')
    blank = render_object(obj, tok, 'blank', **kwargs)
    assert torch.equal(blank, render_object(altered, tok, 'blank', **kwargs))
    prefix = text.split('\n2005-01-11')[0]
    assert bytes_text(blank).startswith(prefix)
    assert '?' in bytes_text(blank).split('\n2005-01-11')[1]


def test_archived_checkpoint_exact_and_trained_object_export_roundtrips(tmp_path):
    assert sha256(LITERAL_CHECKPOINT.read_bytes()).hexdigest() == HISTORICAL_SHA256
    reference = load_value_adapter(LITERAL_CHECKPOINT, 'cpu')
    old = load_adapter(None, 'cpu')
    x = torch.tensor([0., 1.237, -17.5, 32., 0.])
    visible = torch.tensor([True, True, True, True, False])
    expected = reference(x, visible)
    assert torch.equal(old(x, visible), expected)
    with torch.random.fork_rng():
        torch.manual_seed(17)
        trained = ObjectAdapter(old).requires_grad_(True)
    # Zero initialization reproduces historical weights exactly, including extrapolation.
    cell_ids = torch.tensor([0, 0, 1, 2, 3])
    assert torch.equal(trained(x, visible, cell_ids, (2, 2)), expected)
    with torch.no_grad():
        trained.decode.weight.fill_(0.01)
    y = trained(x, visible, cell_ids, (2, 2))
    changed = x.clone()
    changed[2] = 6.75  # Same date, different cell. A scalar-only adapter could not react.
    assert not torch.equal(trained(changed, visible, cell_ids, (2, 2))[0], y[0])
    permutation = torch.tensor([1, 0, 2, 3, 4])
    permuted = trained(x[permutation], visible[permutation], cell_ids[permutation], (2, 2))
    torch.testing.assert_close(permuted, y[permutation])
    path = tmp_path / 'adapter.pt'
    torch.save(dict(format=FORMAT, base=MODEL_9B, revision=REVISIONS[MODEL_9B], adapter=trained.state_dict()), path)
    loaded = load_adapter(path, 'cpu')
    assert not any(p.requires_grad for p in loaded.parameters())
    torch.testing.assert_close(loaded(x, visible, cell_ids, (2, 2)), y, rtol=0, atol=0)
    torch.save(dict(format=FORMAT, base=MODEL_9B, revision=REVISIONS[MODEL_9B], field_frame=DECIMAL_FRAME,
                    adapter=trained.state_dict()), path)
    framed = load_adapter(path)
    assert framed.field_frame == framed.literal.field_frame == DECIMAL_FRAME
    assert old.field_frame == loaded.field_frame == 'raw'


def test_framed_rendering_preserves_large_adjacent_values_masks_and_native_cells():
    class Probe(torch.nn.Module):
        field_frame = DECIMAL_FRAME

        def forward(self, values, observed):
            return torch.stack((values, observed.float()), dim=1).unsqueeze(-1)

    obj = sample('set')
    obj['values'] = [[[-10**17, 10**17, 10**17 + 1, None], []], [[0], [None]]]
    adapter, tok, emb = Probe(), ByteTokenizer(), byte_embedding()
    layout = object_layout(obj, tok, 'soft', '', adapter=adapter)
    payload = render_object(obj, tok, 'soft', adapter=adapter, embedding=emb, before='')
    assert payload[layout.slots, 0].tolist() == [-1., 1., 1., 0., 0., 0.]
    assert layout.observed == [True, True, True, False, True, False]
    scaffold = bytes(layout.ids).decode()
    assert scaffold.count('(raw 100000000000000001)') == 1 and '[] |' in scaffold
    assert 'nearest multiple of 1,' in scaffold and 'Rows are dates.' in scaffold
    text = bytes_text(render_object(obj, tok, 'text', adapter=adapter, embedding=emb, before=''))
    assert '100000000000000000, 100000000000000001, null' in text and 'numerical slot' not in text
    shuffled = copy.deepcopy(obj)
    shuffled['values'][0][0].reverse()
    assert torch.equal(payload, render_object(shuffled, tok, 'soft', adapter=adapter, embedding=emb, before=''))


def test_fit_targets_and_balanced_schedule_use_only_raw_training_objects(tmp_path):
    rows = [dict(id='not an input', obj=sample(kind), facts='private', caption='private')
            for kind in ('matrix', 'set', 'matrix', 'set')]
    path = tmp_path / 'train.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    pool, excluded = training_pool(path)
    assert not excluded
    order = list(schedule(pool, 8, 313))
    assert order == list(schedule(pool, 8, 313))
    assert sorted(row for step, row, obj, task in order[:4]) == [1, 2, 3, 4]
    assert {(obj['kind'], task) for step, row, obj, task in order[:4]} == {
        ('matrix', 'readback'), ('matrix', 'open'), ('set', 'readback'), ('set', 'open')}
    for _, _, obj, _ in order[:4]:
        question, target, coords = readback(obj, random.Random(17))
        assert 'private' not in question and len(coords) == len(set(coords)) == 3
        expected = [json.loads(cell_text(obj['values'][r][c], obj['kind'])) for r, c in coords]
        assert json.loads(target) == expected
        for r, c in coords:
            assert obj['dates'][r] in question and obj['assets'][c] in question


def test_native_financial_fields_apply_masks_lengths_and_keep_both_definitions():
    mat = dict(kind='matrix', name='close', unit='USD', definition='Closing price.',
               values=[[12.5, 900]], mask=[[True, False]])
    bag = dict(kind='set', name='forecasts', unit='USD', definition='Unordered broker estimates.',
               values=[[[0, 40, 999], [123]]], mask=[[[True, False, True], [True]]], lengths=[[2, 0]])
    obj = dict(dates=['2002-01-02'], assets=['a', 'b'], axes=['date', 'asset', 'unordered broker'], fields=[mat, bag])
    kwargs = dict(adapter=None, embedding=byte_embedding(), before='<user>')
    text = bytes_text(render_object(obj, ByteTokenizer(), 'text', **kwargs))
    assert text.count('<user>') == 1 and all(s in text for s in (mat['definition'], bag['definition'], 'unordered broker'))
    assert '12.5 |null |' in text and '[0, null] |[] |' in text
    assert all(s not in text for s in ('900', '999', '123'))
    with pytest.raises(ValueError, match='unsupported field kind'):
        render_object(dict(obj, fields=[dict(bag, kind='ordered')]), ByteTokenizer(), 'text', **kwargs)


def test_named_nominal_axes_keep_category_coordinates_and_observed_zero():
    obj = dict(kind='matrix', field='Registrations', unit='thousands', values=[[0], [None], [12.5]],
               axes=[dict(name='market segment', type='nominal', labels=['Small', 'Two\nlines', 'Compact']),
                     dict(name='measure', type='nominal', labels=['Registrations in thousands'])])
    kw = dict(adapter=None, embedding=byte_embedding(), before='')
    text = bytes_text(render_object(obj, ByteTokenizer(), 'text', **kw))
    assert 'Row axis: "market segment" (nominal).' in text and 'Rows are dates' not in text
    assert '\n"Small" | 0 |' in text and '\n"Two\\nlines" | null |' in text and '\n"Compact" | 12.5 |' in text
    soft = object_layout(obj, ByteTokenizer(), 'soft', '')
    assert soft.raw == [0, 0, 12.5] and soft.observed == [True, False, True] and soft.shape == (3, 1)
    broken = dict(obj, axes=[obj['axes'][0]])
    with pytest.raises(ValueError, match='two named axes'):
        render_object(broken, ByteTokenizer(), 'text', **kw)
