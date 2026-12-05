import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers')
from scripts.qwen_generic_readout import measure, native_boolean, tagged_payload
from scripts.qwen_patch_transfer import injected


def test_actual_json_token_spelling_can_include_whitespace():
    assert native_boolean(' false') is False
    assert native_boolean('\ntrue}') is True
    assert native_boolean('falsehood') is None
    assert native_boolean(' true or false') is None


def test_tagged_layout_exposes_each_quote_and_every_block_without_a_query():
    from datetime import date, timedelta
    from decimal import Decimal

    days = [date(2024, 1, 1) + timedelta(days=i) for i in range(60)]
    values = [[None if (i+j) % 11 == 0 else Decimal(i-j).scaleb(-2) for j in range(30)] for i in range(60)]
    names = [f'Field{j}' for j in range(30)]
    prefix, positions, text = tagged_payload(names, days, values, lambda s: list(s.encode()), [0])
    assert [i for i,b in enumerate(prefix) if b == ord('@')] == positions
    reconstructed = []
    for pos, line in enumerate(text.strip().splitlines()):
        column, block = divmod(pos, 6)
        name, entries = line.split(' | ')
        assert name == names[column]
        cells = [part.split('=') for part in entries.split(', ')]
        assert [d for d,_ in cells] == [d.isoformat() for d in days[block*10:block*10+10]]
        reconstructed.extend(None if v == 'null' else Decimal(v) for _,v in cells)
    assert reconstructed == [row[j] for j in range(30) for row in values]
    assert len(positions) == len(text.strip().splitlines()) == 180


def test_question_only_decisions_separate_from_tensor_use_and_invalid_answers():
    rows = []
    for variant in (0, 1):
        for question in (0, 1):
            gold = variant == question
            rows.append(dict(day='2023-04-03', task='level', variant=variant, question=question,
                             gold=gold, native=question == 0, margin=1. if question == 0 else -1.))
    m = measure(rows)['level']
    assert (m['correct'], m['numeric_pairs'], m['query_pairs'], m['all_four']) == (2, 0, 1, 0)
    assert m['numeric_margin_ties'] == 2
    for row in rows:
        row['native'] = row['gold']; row['margin'] = 2 if row['gold'] else -2
    rows[0]['native'] = None
    m = measure(rows)['level']
    assert (m['invalid'], m['correct'], m['numeric_pairs'], m['numeric_margin_order']) == (1, 3, 1, 2)
    with pytest.raises(ValueError, match='incomplete'):
        measure(rows[:-1])


def test_width_transfer_preserves_the_frozen_patch_and_its_scale():
    patch = torch.tensor([[1., 2., -4.], [-1., 0., 2.]])
    transform = torch.tensor([[0., 0., -1., 0.], [1., 0., 0., 0.], [0., 0., 0., 1.]])
    old = injected(torch.nn.Identity(), patch, 2.0, 2.0)
    moved = injected(torch.nn.Identity(), patch, 2.0, 5.0, transform)
    assert moved.dtype == torch.bfloat16 and moved.shape == (2, 4)
    torch.testing.assert_close(moved.float().norm(dim=-1), torch.full((2,), 5.), atol=.02, rtol=0)
    torch.testing.assert_close(torch.nn.functional.normalize(moved.float() @ transform.T),
                               torch.nn.functional.normalize(old.float()), atol=.004, rtol=0)
