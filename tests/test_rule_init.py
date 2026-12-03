import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from tensor_semantics.model import BASE, REVISION
from tensor_semantics.train import initialize_language


class Parameters:
    device = "cpu"
    model_spec = {"base": BASE, "revision": REVISION}

    def __init__(self):
        self.params = {
            "lm.weight": torch.nn.Parameter(torch.zeros(2)),
            "numeric.weight": torch.nn.Parameter(torch.ones(3)),
        }

    def trainable(self):
        return self.params


def packet():
    return {"kind": "rule_language_init", "model_spec": Parameters.model_spec, "layers": 4,
            "weights": {"lm.weight": torch.tensor([2.0, 3.0])}}


def test_shared_init_copies_only_language_tensors(tmp_path):
    path = tmp_path / "init.pt"
    torch.save(packet(), path)
    a, b = Parameters(), Parameters()
    assert initialize_language(a, path, 4) == initialize_language(b, path, 4)
    assert torch.equal(a.params["lm.weight"], torch.tensor([2.0, 3.0]))
    assert torch.equal(b.params["lm.weight"], a.params["lm.weight"])
    assert torch.equal(b.params["numeric.weight"], torch.ones(3))


@pytest.mark.parametrize("damage", ["revision", "numeric", "shape", "dtype"])
def test_shared_init_rejects_incompatible_packet_before_copy(tmp_path, damage):
    path = tmp_path / "init.pt"
    data = packet()
    if damage == "revision":
        data["model_spec"] = dict(data["model_spec"], revision="wrong")
    elif damage == "numeric":
        data["weights"]["numeric.weight"] = torch.full((3,), 5.0)
    elif damage == "shape":
        data["weights"]["lm.weight"] = torch.ones(1)
    else:
        data["weights"]["lm.weight"] = torch.ones(2, dtype=torch.int64)
    torch.save(data, path)
    model = Parameters()
    with pytest.raises(ValueError):
        initialize_language(model, path, 4)
    assert torch.equal(model.params["lm.weight"], torch.zeros(2))
    assert torch.equal(model.params["numeric.weight"], torch.ones(3))


def test_replay_keeps_the_warmup_and_varied_sampling_sequence():
    from scripts.train_rule_curriculum import batches
    from tensor_semantics.rule_curriculum import rule_splits

    rows = rule_splits()
    warmup = 104
    plain = batches(rows, warmup, 741)
    replay = batches(rows, warmup, 741, replay_every=4)
    assert [replay(i) for i in range(1, warmup + 1)] == [plain(i) for i in range(1, warmup + 1)]
    varied = [replay(warmup + i) for i in range(1, 182) if i % 4]
    assert varied == [plain(warmup + i) for i in range(1, 137)]
    expected = {row["id"] for row in rows["canonical"]}
    for i in range(4, 182, 4):
        assert {row["id"] for row in replay(warmup + i)} == expected
