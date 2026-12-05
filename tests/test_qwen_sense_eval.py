import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.qwen_sense_data import question_for
from scripts.qwen_sense_eval import evaluate


class FixedScores(torch.nn.Module):
    true_id = 2
    false_id = 1

    def forward(self, values, names, questions, *, blank):
        assert len(questions) <= 2
        result = torch.zeros(len(values), 4)
        for i, (fields, question) in enumerate(zip(names, questions)):
            if question == question_for("correlation", fields, wording=2):
                score = values[i, 0, 0]
            else:
                assert question == question_for("trend", fields, wording=2)
                score = values[i, 0, 1]
            if blank:
                score = 0
            result[i, self.true_id] = 3 + score
            result[i, self.false_id] = 3 - score
            if score == 2:
                result[i, 3] = 7
        return result


def sample(group, variant, scores):
    return SimpleNamespace(group=group, variant=variant, names=("A", "B"), day="2020-01-01",
                           values=np.tile(np.array(scores, dtype=np.float32), (60, 1)),
                           labels=tuple(x > 0 for x in scores))


def test_invalid_greedy_and_task_specific_pair_eligibility(tmp_path):
    samples = [sample("flip", "a", (2, -1)), sample("flip", "b", (-1, -1)),
               sample("fixed", "a", (1, 1)), sample("fixed", "b", (1, -1)),
               sample("partial", "a", (1, 1))]
    model = FixedScores()
    path = tmp_path / "scores.jsonl"
    report = evaluate(model, {"paired": samples, "natural": samples[:1], "empty": []},
                      batch_size=2, device="cpu", output_path=path)
    assert model.training
    paired = report["panels"]["paired"]
    corr = paired["tasks"]["correlation"]["tensor"]
    assert (corr["coverage"], corr["accuracy"], corr["choice_accuracy"]) == (0.8, 0.8, 1.0)
    pairs = corr["pairs"]
    assert (pairs["complete"], pairs["incomplete"], pairs["non_opposite"], pairs["eligible"]) == (2, 1, 1, 1)
    assert (pairs["strict_accuracy"], pairs["choice_strict_accuracy"], pairs["ordering_accuracy"]) == (0, 1, 1)
    assert paired["tasks"]["trend"]["tensor"]["pairs"]["strict_accuracy"] == 1
    assert paired["tasks"]["trend"]["blank"]["pairs"]["tied"] == 1
    disagree = paired["disagreeing_questions"]["tensor"]
    assert (disagree["eligible"], disagree["both_correct"], disagree["choice_both_correct"]) == (2, 1, 2)
    assert report["panels"]["natural"]["tasks"]["trend"]["tensor"]["pairs"]["strict_accuracy"] is None
    assert report["panels"]["empty"]["tasks"]["trend"]["tensor"]["accuracy"] is None
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 12
    assert records[0]["tensor"]["prediction"] is None
    assert records[0]["tensor"]["argmax_id"] == 3
    assert records[0]["tensor"]["margin"] == 4
    assert records[0]["blank"]["argmax_id"] == model.false_id
    metrics_only = evaluate(model, {"paired": samples}, batch_size=1, device="cpu")
    assert metrics_only["panels"]["paired"] == paired
