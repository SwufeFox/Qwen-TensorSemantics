from datetime import date
from decimal import Decimal
from random import Random

import pytest

torch = pytest.importorskip('torch')
from scripts.qwen_literal_alignment import (
    MODEL_9B, REVISIONS, WIDTH, ValueAdapter, grade, held_out, initialize, load_value_adapter,
    teacher_inputs, training_draw, training_pool,
)


def test_cellwise_interpolation_mask_and_checkpoint(tmp_path):
    knots = torch.tensor([-1., 0., 1.])
    table = torch.tensor([[0., 4.], [2., 0.], [8., 6.]])[:, :, None].expand(-1, -1, WIDTH).clone()
    missing = torch.tensor([-3., -5.])[:, None].expand(-1, WIDTH).clone()
    adapter = ValueAdapter(knots, table, missing)
    values = torch.tensor([[-1.5, -.5, 0., .5], [2., float('nan'), 0., 1.]])
    observed = torch.tensor([[True] * 4, [True, True, False, True]])
    pairs = adapter(values, observed)
    assert pairs.shape == (2, 4, 2, WIDTH) and pairs.dtype == torch.float32
    expected = torch.tensor([[[-1., 6.], [1., 2.], [2., 0.], [5., 3.]],
                             [[14., 12.], [-3., -5.], [-3., -5.], [8., 6.]]])
    torch.testing.assert_close(pairs, expected[..., None].expand_as(pairs))
    values[0, 2] = 1.
    changed = (adapter(values, observed) != pairs).any(-1).any(-1)
    assert torch.nonzero(changed).tolist() == [[0, 2]]

    adapter(torch.tensor([.25]), torch.tensor([True])).sum().backward()
    torch.testing.assert_close(adapter.table.grad[:, 0, 0], torch.tensor([0., .75, .25]))
    assert torch.count_nonzero(adapter.missing.grad) == 0
    path = tmp_path / 'adapter.pt'
    torch.save(dict(base=MODEL_9B, revision=REVISIONS[MODEL_9B], adapter=adapter.state_dict()), path)
    restored = load_value_adapter(path, 'cpu')
    assert not restored.training and all(not p.requires_grad for p in restored.parameters())
    torch.testing.assert_close(restored(values, observed), adapter(values, observed))


def test_native_initialization_equalizes_norms_and_keeps_teacher_frozen():
    class Tokenizer:
        def encode(self, text, add_special_tokens):
            return [ord(c) for c in text]

    embedding = torch.nn.Embedding(128, WIDTH).requires_grad_(False)
    before = embedding.weight.detach().clone()
    adapter, mean_norm = initialize([-110, 0, 112], Tokenizer(), embedding)
    torch.testing.assert_close(adapter.knots, torch.tensor([-1.1, 0., 1.12]))
    for i, parts in enumerate((('-1', '.10'), ('0', '.00'), ('1', '.12'), (' ', 'null'))):
        pair = adapter.table[i] if i < 3 else adapter.missing
        for j, part in enumerate(parts):
            native = before[[ord(c) for c in part]].mean(0)
            torch.testing.assert_close(pair[j], native / native.norm() * mean_norm)
    assert mean_norm == pytest.approx(before.norm(dim=1).mean().item())
    adapter.missing.sum().backward()
    assert embedding.weight.grad is None
    torch.testing.assert_close(embedding.weight, before)


def test_quantiles_and_draws_exclude_held_digits_and_later_dates():
    values = [Decimal(i).scaleb(-2) for i in range(-150, 151)] + [None]
    rows = [(date(2014, 12, 31), values), (date(2015, 1, 2), [Decimal('93.44')])]
    pool, knots, zeros = training_pool(rows)
    assert zeros == 1 and 0 not in pool
    assert knots == sorted(set(knots)) and (min(knots), max(knots)) == (-150, 150)
    assert all(c in pool or c == 0 for c in knots)
    assert not any(map(held_out, [*pool, *knots])) and 9344 not in pool
    draw = training_draw(pool, Random(741), 0, 32)
    assert draw.count(None) == draw.count(0) == 4
    assert all(c in (None, 0) or c in pool for c in draw)


def test_teacher_forcing_and_strict_terminated_readback():
    # After the prompt predicts token 11, only 11 can enter the state used to predict 22.
    previous, targets = teacher_inputs([[11, 22, 33], [44]], 'cpu')
    assert previous.tolist() == [[11, 22], [0, 0]]
    assert targets.tolist() == [[11, 22, 33], [44, -100, -100]]
    assert grade(-37, ' \r\n-0.37\t} \n')['exact_hundredth']
    assert grade(100, '1}')['exact_hundredth'] and not grade(100, '1}')['exact_spelling']
    assert grade(None, 'null }')['exact_hundredth'] and not grade(0, 'null}')['exact_hundredth']
    for text in ('0.37', '00.37}', 'null}tail', '1.00} \n{', 'NaN}', '0.00}\u00a0'):
        assert not grade(37, text)['valid']
