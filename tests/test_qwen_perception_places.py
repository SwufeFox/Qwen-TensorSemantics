from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
import json

import pytest

torch = pytest.importorskip('torch')
from scripts.qwen_perception_places import (PlaceCodec, coefficient_object, fit_places,
                                           load_places, render_places)
from tensor_semantics.qwen import MODEL_9B, REVISIONS


class Bytes:
    def __init__(self):
        self.pieces = []

    def __call__(self, text, *, add_special_tokens):
        assert not add_special_tokens
        self.pieces.append(text)
        return {'input_ids': list(text.encode())}


def panel(kind, rows):
    return dict(kind=kind, dates=[f'row{r}' for r in range(len(rows))],
                assets=[f'axis{c}' for c in range(len(rows[0]))], values=rows,
                field='station offsets', unit='milliseconds')


def native_basis():
    return torch.nn.Embedding.from_pretrained(torch.eye(128, dtype=torch.float64), freeze=True)


def render(obj, arm, embedding, adapter=None):
    tokenizer = Bytes()
    values = render_places(obj, tokenizer, arm, adapter=adapter, embedding=embedding, before='Input.\n')
    return values, tokenizer.pieces


def decoded(values):
    return bytes(values.argmax(dim=-1).tolist()).decode()


def rows(text):
    return [[cell.strip() for cell in line.split('|')[:-1]] for line in text.splitlines() if line.startswith('row')]


def test_exact_shared_power_including_float_integer_alias_and_decimal_beyond_context():
    large = 1e23
    precise = Decimal('0.1234567890123456789012345678901234567')
    obj = panel('matrix', [[-12.10, 0.0, 7, None, precise, large, int(large)]])
    original = deepcopy(obj)
    power, mapped = coefficient_object(obj)
    assert power == -37
    assert mapped['values'] == [[-121 * 10**36, 0, 7 * 10**37, None,
                                 1234567890123456789012345678901234567,
                                 10**60, int(large) * 10**37]]
    assert obj == original
    assert {k: v for k, v in mapped.items() if k != 'values'} == {
        k: v for k, v in obj.items() if k != 'values'}


def test_scientific_notation_and_large_shared_scale_are_exact():
    obj = panel('matrix', [[1e308, -5e-324, 0]])
    power, mapped = coefficient_object(obj)
    assert power == -324
    assert mapped['values'] == [[10**632, -5, 0]]
    blank, _ = render(obj, 'place_blank', native_basis())
    assert torch.isfinite(blank).all()


def test_multiset_order_multiplicity_axes_native_ceiling_and_blank_digit_mask():
    obj = panel('set', [[[None, 1.25, -0.3, 0, 1.25], []], [[None], [10.2]]])
    embedding = native_basis()
    native, _ = render(obj, 'coefficients', embedding)
    text = decoded(native)
    header = text.split('\nrow0 |', 1)[0]
    assert 'Input.\n' in header and '10^-2' in header
    assert 'Field: "station offsets". Unit: "milliseconds".' in header
    assert header.endswith('Date | "axis0" | "axis1" |')
    assert rows(text) == [['row0', '[-30, 0, 125, 125, null]', '[]'], ['row1', '[null]', '[1020]']]
    masked, pieces = render(obj, 'place_blank', embedding)
    assert masked.shape == native.shape
    expected = native.clone()
    mean_digit = embedding.weight[ord('0'):ord('9') + 1].mean(dim=0)
    for spelling, start in [('[-30, 0, 125, 125, null]', text.index('[-30')),
                            ('[1020]', text.index('[1020]'))]:
        for j, char in enumerate(spelling, start=start):
            if char.isdigit():
                expected[j] = mean_digit
    torch.testing.assert_close(masked, expected, rtol=0, atol=0)
    assert set(pieces).isdisjoint({'-30', '125', '1020'})
    permuted = deepcopy(obj)
    permuted['values'][0][0].reverse()
    for arm in ('place_blank', 'coefficients'):
        torch.testing.assert_close(render(permuted, arm, embedding)[0], render(obj, arm, embedding)[0],
                                   rtol=0, atol=0)


@pytest.mark.parametrize('kind,row,body', [('set', [[], [None, None]], ['[]', '[null, null]']),
                                           ('matrix', [None, None], ['null', 'null'])])
def test_no_observations_has_neutral_scale_and_retains_empty_or_missing(kind, row, body):
    obj = panel(kind, [row])
    basis = native_basis()
    native, _ = render(obj, 'coefficients', basis)
    assert '10^0' in decoded(native)
    assert rows(decoded(native)) == [['row0', *body]]
    for arm, adapter in [('place', PlaceCodec()), ('place_blank', None)]:
        torch.testing.assert_close(render(obj, arm, basis, adapter)[0], native, rtol=0, atol=0)


def test_spelling_only_fit_replays_and_generalizes_from_integers_to_unseen_decimals(tmp_path):
    # Train on integers 0..99. The held-aside object here is constructed solely
    # for this unit test, and its coefficient magnitudes do not occur in train.
    train = tmp_path / 'train.jsonl'
    records = [dict(obj=panel('matrix', [list(range(100))]), caption='187 is immaterial'),
               dict(obj=panel('set', [[[0, None, 0, 99], []]]), question='968?')]
    train.write_bytes(b''.join((json.dumps(row) + '\n').encode() for row in records))
    out = tmp_path / 'fit'
    summary = fit_places(train, out)
    assert summary == json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    assert summary['train_sha256'] == sha256(train.read_bytes()).hexdigest()
    assert (summary['base'], summary['revision']) == (MODEL_9B, REVISIONS[MODEL_9B])
    assert (summary['objects'], summary['observed_coefficients'], summary['digit_positions']) == (2, 103, 194)
    assert summary['train_digit_accuracy'] > 0.99
    assert 0 < summary['train_entropy_nats'] < 0.3
    codec = load_places(out / 'codec.pt', 'cpu')
    assert not codec.training and all(not p.requires_grad for p in codec.parameters())
    basis = native_basis()
    obj = panel('matrix', [[-73.4, 28.6, None]])
    learned, pieces = render(obj, 'place', basis, codec)
    # Only the fixed ten-token codebook is tokenized, never a true observed digit.
    assert [p for p in pieces if p.lstrip('-').isdigit()] == list('0123456789')
    text = decoded(learned)
    assert rows(text) == [['row0', '-734', '286', 'null']] and '10^-1' in text
    i = text.index('-734') + 1
    digit_weights = learned[i:i + 3, ord('0'):ord('9') + 1]
    # The first three places of 734 have divisors 100, 10, 1.
    phases = torch.tensor([0.7345, 0.345, 0.45], dtype=torch.float64)
    expected = codec(phases).softmax(dim=-1)
    torch.testing.assert_close(digit_weights, expected)
    assert (digit_weights > 0).sum(dim=-1).min() > 1
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(summary['settings']['seed'])
        fresh = PlaceCodec()
    untrained, _ = render(obj, 'place', basis, fresh)
    assert untrained[i:i + 3, ord('0'):ord('9') + 1].max() < 0.5
    assert (digit_weights.max(dim=-1).values > 0.8).all()
    replay, _ = render(obj, 'place', basis, load_places(out / 'codec.pt', 'cpu'))
    torch.testing.assert_close(replay, learned, rtol=0, atol=0)


def test_symmetric_digit_fit_preserves_unseen_coefficients_near_phase_edges(tmp_path):
    train = tmp_path / 'train.jsonl'
    train.write_text(json.dumps({'obj': panel('matrix', [list(range(50))])}) + '\n', encoding='utf-8')
    out = tmp_path / 'symmetric'
    summary = fit_places(train, out, symmetric_digits=True)
    assert summary['fitted_shared_scale'] > 0
    held = panel('matrix', [[9000, -299999, 8000000, 0, None]])
    basis = native_basis()
    learned, _ = render(held, 'place', basis, load_places(out / 'codec.pt', 'cpu'))
    exact, _ = render(held, 'coefficients', basis)
    assert rows(decoded(learned)) == rows(decoded(exact)) == [['row0', '9000', '-299999', '8000000', '0', 'null']]


def test_native_notation_learns_all_digits_and_preserves_exact_text_structure(tmp_path):
    from scripts.qwen_perception_interface import render_object

    train = tmp_path / 'train.jsonl'
    train.write_text(json.dumps({'obj': panel('matrix', [list(range(50))])}) + '\n', encoding='utf-8')
    for mode in ('shared', 'native'):
        fit_places(train, tmp_path / mode, symmetric_digits=True, native_notation=mode == 'native')
    shared, native = [load_places(tmp_path / mode / 'codec.pt', 'cpu') for mode in ('shared', 'native')]
    torch.testing.assert_close(native.linear.weight, shared.linear.weight, atol=0, rtol=0)
    obj = panel('set', [[[-0.037, 0, 1e-7, 1.2e20, 0.0006, 10.0, None, 0], [], [None]]])
    basis = native_basis()
    ordinary = render_object(obj, Bytes(), 'text', adapter=None, embedding=basis, before='Input.\n')
    learned, pieces = render(obj, 'place', basis, native)
    assert learned.shape == ordinary.shape and decoded(learned) == decoded(ordinary)
    assert rows(decoded(learned)) == [['row0', '[-0.037, 0, 0, 1e-07, 0.0006, 10, 1.2e+20, null]', '[]', '[null]']]
    assert not torch.equal(learned, ordinary)
    assert [piece for piece in pieces if piece.isdigit()] == list('0123456789')
    masked, _ = render(obj, 'place_blank', basis, native)
    expected = ordinary.clone()
    start = decoded(ordinary).index('[-0.037')
    for i, ch in enumerate(decoded(ordinary)[start:], start):
        if ch.isdigit():
            expected[i] = basis.weight[ord('0'):ord('9') + 1].mean(dim=0)
    torch.testing.assert_close(masked, expected, rtol=0, atol=0)


def test_bidirectional_digit_patch_changes_only_disagreements_in_complete_bags():
    from scripts.qwen_perception_digit_patch import swap_prefixes

    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        basis = native_basis()
        old, new = (PlaceCodec(native_notation=True) for _ in range(2))
        # A shifted decision boundary changes the leading digit of 0.98. A different
        # scale also changes the mixture at 0.97, without changing its leading digit.
        for codec, scale, shift in [(old, 120, -0.002), (new, 150, 0)]:
            angles = ((torch.arange(10, dtype=torch.float64) + 0.5) / 10 + shift) * (2 * torch.pi)
            codec.linear.weight.copy_(scale * torch.stack([angles.cos(), angles.sin()], dim=-1))
        obj = panel('set', [[[None, 0.98, -0.98, 0.97], []]])
        views, at = swap_prefixes(lambda c: render(obj, 'place', basis, c)[0], old, new)
        plain = decoded(views['calibrated'])
        assert rows(plain) == [['row0', '[-0.98, 0.97, 0.98, null]', '[]']]
        assert at == [plain.index('0.98'), plain.rindex('0.98')]
        assert rows(decoded(views['parent'])) == [['row0', '[-1.98, 0.97, 1.98, null]', '[]']]
        assert decoded(views['patched']) == plain
        assert decoded(views['restored']) == decoded(views['parent'])
        assert not torch.equal(views['parent'][plain.index('0.97')], views['calibrated'][plain.index('0.97')])
        for name, baseline in [('patched', 'parent'), ('restored', 'calibrated')]:
            assert (views[name] != views[baseline]).any(dim=1).nonzero().flatten().tolist() == at
        assert decoded(render(obj, 'place', basis, old)[0]) == decoded(views['parent'])
