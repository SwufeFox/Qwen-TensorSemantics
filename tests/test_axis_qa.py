import pytest

torch = pytest.importorskip("torch")

from tensor_semantics.axis_qa import AxisTensorQwen
from test_tensor_qa import tiny_model


@pytest.fixture
def axis(tiny_model):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(938)
        return AxisTensorQwen(tiny_model).eval()


def test_literal_mentions_and_max_over_repeated_names(axis):
    names = ("C1", "C10", "Gas+", "New.Field", "Oil")
    question = "Did c10 rise over GAS+? Check C10 again. Skip C100, Oilseed, _Oil and xC1."
    split = question.replace("Check C10", "Check New.Field")
    scores, separate = axis.pointer_logits([names, names], [question, split])
    # Splitting two occurrences across aliases leaves the redacted token sequence identical.
    torch.testing.assert_close(scores[:, 1], torch.maximum(separate[:, 1], separate[:, 3]))
    torch.testing.assert_close(scores[:, 2], separate[:, 2])
    torch.testing.assert_close(scores[:, -1], separate[:, -1])
    assert scores[:, [1, 2]].isfinite().all()
    assert scores[:, [0, 3, 4]].isneginf().all()
    assert scores[0, -1].isneginf() and scores[1, -1].isfinite()
    assert scores.dtype == torch.float32


def test_selector_gradients_include_decoy_competition_and_null(axis):
    names = [("Oil", "Gold", "Steel", "Coal"), ("C1", "C10")]
    questions = ["Did Oil rise over Gold? Check Steel again.", "C10 or C1?"]
    scores = axis.pointer_logits(names, questions)
    assert scores.shape == (2, 2, 5)
    assert scores[0, :, :3].isfinite().all()  # Mentioned decoys compete with the requested fields.
    assert scores[0, :, 3].isneginf().all() and scores[1, :, 2:4].isneginf().all()
    for row in range(2):
        alone = axis.pointer_logits([names[row]], [questions[row]])[0]
        torch.testing.assert_close(scores[row, :, :len(names[row])], alone[:, :-1])
        torch.testing.assert_close(scores[row, :, -1], alone[:, -1])
    loss = (torch.nn.functional.cross_entropy(scores[:, 0], torch.tensor([0, 1]))
            + torch.nn.functional.cross_entropy(scores[:, 1], torch.tensor([1, 4])))
    loss.backward()
    for layer in (axis.router.projection, axis.router.roles, axis.router.null):
        assert layer.weight.grad.isfinite().all() and layer.weight.grad.abs().sum() > 0
    for weight in (axis.router.context.weight_ih_l0, axis.router.context.weight_ih_l0_reverse):
        assert weight.grad.isfinite().all() and weight.grad.abs().sum() > 0
    embedding = axis.qa.lm.get_input_embeddings().weight
    assert not embedding.requires_grad and embedding.grad is None
    assert all(parameter is not embedding for parameter in axis.router.parameters())
    assert axis.qa.connector.weight.grad is None


def test_joint_permutation_preserves_routes_and_native_logits(axis):
    names = ("Steel", "C1", "C10", "Unseen+Name")
    question = "Did C10 rise over C1? Check Unseen+Name."
    values = torch.randn(1, 60, 4)
    order = torch.tensor([3, 2, 0, 1])
    reordered = tuple(names[index] for index in order.tolist())
    with torch.no_grad():
        before = axis.pointer_logits([names], [question])
        after = axis.pointer_logits([reordered], [question])
        logits, routes = axis(values, [names], [question])
        new_logits, new_routes = axis(values[:, :, order], [reordered], [question])
    torch.testing.assert_close(before[:, :, order], after[:, :, :-1])
    torch.testing.assert_close(before[:, :, -1], after[:, :, -1])
    torch.testing.assert_close(routes, torch.where(new_routes == -1, -1, order[new_routes]))
    torch.testing.assert_close(logits, new_logits)
    assert logits.shape == (1, axis.qa.lm.config.vocab_size)
    assert (axis.true_id, axis.false_id) == (axis.qa.true_id, axis.qa.false_id)


def test_unary_forward_supplies_missing_second_channel_and_passes_blank(axis):
    names = [("C1", "C10", "Oil")]
    questions = ["Did c10 rise over these sessions?"]
    values = torch.randn(1, 60, 3)
    seen = []
    with axis.qa.register_forward_pre_hook(lambda module, args, kwargs: seen.append((args, kwargs)),
                                           with_kwargs=True):
        _, routes = axis(values, names, questions)
        blank, _ = axis(values, names, questions, blank=True)
        other_blank, _ = axis(values * 2, names, questions, blank=True)
    assert routes.tolist() == [[1, -1]]
    (selected, pairs, unchanged), _ = seen[0]
    torch.testing.assert_close(selected[:, :, 0], values[:, :, 1])
    assert selected[:, :, 1].isnan().all()
    assert pairs == [("C10", "")] and unchanged == questions
    assert [kwargs["blank"] for _, kwargs in seen] == [False, True, True]
    torch.testing.assert_close(blank, other_blank)


def test_ambiguous_routes_and_unsupported_questions_fail_clearly(axis):
    with pytest.raises(ValueError, match="explicitly mention"):
        axis.pointer_logits([("C1",)], ["Did C10 rise?"])
    with pytest.raises(ValueError, match="unique"):
        axis.pointer_logits([("Oil", "OIL")], ["Oil?"])
    with pytest.raises(ValueError, match="unique"):
        axis.choose(torch.zeros(1, 2, 3))
    scores = torch.tensor([[[1., 0., -torch.inf], [2., 1., 0.]]])
    assert axis.choose(scores).tolist() == [[0, 1]]
