from itertools import product
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
from scripts.qwen_axis_train import answer_loss, gold_routes, selector_loss


def test_all_three_interventions_penalize_the_wrong_direction():
    corners = list(product((0, 1), repeat=3))
    labels = torch.tensor([bool(a ^ b ^ c) for a, b, c in corners])
    margins = torch.where(labels, 3., -3.)
    logits = torch.stack((-margins, margins, torch.zeros_like(margins)), dim=1)
    vocab, paired = answer_loss(logits, labels, 1, 0)
    for axis in range(3):
        # A model that ignores any intervention answers opposite golds identically.
        indices = [corners.index(tuple(0 if i == axis else x for i, x in enumerate(row))) for row in corners]
        wrong_vocab, wrong_paired = answer_loss(logits[indices], labels, 1, 0)
        assert wrong_paired > paired and wrong_vocab > vocab
    invalid = logits.clone()
    invalid[:, 2] = 8.
    invalid_vocab, same_paired = answer_loss(invalid, labels, 1, 0)
    assert invalid_vocab > vocab and torch.equal(same_paired, paired)


def test_pointer_supervision_uses_physical_slots_and_unary_null():
    schema = ('Other', 'A', 'B')
    batch = [SimpleNamespace(assets=schema, fields=('B', 'A'), question='Compare B with A'),
             SimpleNamespace(assets=schema[::-1], fields=('B',), question='How did B move?')]
    gold = gold_routes(batch, torch.device('cpu'))
    assert gold.tolist() == [[2, 1], [0, -1]]
    scores = torch.zeros(2, 2, 4)
    scores[0, 0, 2] = scores[1, 0, 0] = 12.
    scores[0, 1, 1] = scores[1, 1, 3] = 12.
    scores[0, 1, 2] = scores[1, 1, 0] = 30.
    model = SimpleNamespace(pointer_logits=lambda schemas, questions: scores)
    assert selector_loss(model, batch, gold) < 0.001
    scores[1, 1, 1] = 30.
    assert selector_loss(model, batch, gold) > 1.
