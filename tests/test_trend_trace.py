import copy

from tensor_semantics.dataset import compact, records
from tensor_semantics.scoring import score
from tensor_semantics.tasks import oracle
from tensor_semantics.trend_trace import score_trace, trace_target, trend_guide


def test_trace_follows_definition_and_question_and_preserves_base_rows():
    rows = {(r["family"], r["condition"]): r for r in records("core", {"train": 1})}
    direct = rows["joint", "quad_0_identity"]
    inverse = rows["joint", "quad_0_inverse"]
    observed = rows["observed", "quad_0_inverse"]
    assert trend_guide(direct) == trend_guide(inverse) == trend_guide(observed)
    assert trace_target(direct)["evidence"][2:] == [
        ["x_direction", "up"], direct["target"]["evidence"][2], ["q_direction", "up"]]
    assert trace_target(inverse)["evidence"][-1] == ["q_direction", "down"]
    assert trace_target(observed)["evidence"][-1] == ["x_direction", "up"]
    for row in (direct, inverse, observed):
        target = trace_target(row)
        assert target["evidence"][:2] == row["target"]["evidence"][:2]
        target["evidence"].reverse()
        assert score_trace(row, compact(target))["joint"]
    assert not score_trace(direct, compact(direct["target"]))["evidence"]
    baseline = rows["paired", "aligned"]
    assert trace_target(baseline) == baseline["target"]
    assert score_trace(baseline, compact(baseline["target"])) == score(baseline, compact(baseline["target"]))


def test_trace_verifies_steps_even_with_correct_answer_and_coordinates():
    original = next(r for r in records("core", {"train": 1})
                    if r["family"] == "joint" and r["condition"] == "quad_0_inverse")
    correct = trace_target(original)
    for steps in (
        [["x_direction", "down"], ["q_direction", "down"]],
        [["x_direction", "up"], ["q_direction", "up"]],
        [["x_direction", "up"], ["q_direction", "down"], ["q_direction", "down"]],
        [["x_direction", "up"], ["q_direction", "down", "unused"]],
        [["x_direction", "up"]],
    ):
        body = original["target"]["evidence"] + steps
        assert score_trace(original, compact(dict(correct, evidence=body))) == {
            "json": True, "answer": True, "evidence": False, "joint": False}
    bad_number = compact(correct).replace('"answer":false', '"answer":1e999')
    assert not score_trace(original, bad_number)["joint"]
    wrong_answer = dict(correct, answer=True)
    assert score_trace(original, compact(wrong_answer)) == {
        "json": True, "answer": False, "evidence": True, "joint": False}


def test_flat_and_missing_endpoints():
    rows = list(records("core", {"train": 1}))
    masked = next(r for r in rows if r["family"] == "joint" and r["condition"] == "masked")
    target = trace_target(masked)
    assert target["evidence"][2] == ["x_direction", None]
    assert target["evidence"][-1] == ["q_direction", None]
    assert score_trace(masked, compact(target))["joint"]
    flat = copy.deepcopy(next(r for r in rows if r["family"] == "joint" and
                              r["condition"] == "quad_0_inverse"))
    values = flat["input"]["fields"][0]["values"]
    values[-1][0] = values[0][0]
    flat["target"] = oracle(flat["input"], flat["query"])
    target = trace_target(flat)
    assert target["evidence"][2] == ["x_direction", "flat"]
    assert target["evidence"][-1] == ["q_direction", "flat"]
    assert score_trace(flat, compact(target))["joint"]


def test_question_last_only_relocates_the_public_question():
    from tensor_semantics.dataset import compact, records
    from tensor_semantics.render import prompt_parts, raw_cell

    row = next(records("core", {"train": 1}))
    query = {key: value for key, value in row["query"].items() if key != "kind"}
    question = row["question"] + " " + compact(query) + "\n"

    def serialized(question_last):
        return "".join(part if isinstance(part, str) else raw_cell(part)
                       for part in prompt_parts(row, "evidence_first", True, question_last))

    before, after = serialized(False), serialized(True)
    assert before.count(question) == after.count(question) == 1
    assert before.replace(question, "") == after.replace(question, "")
    assert after.endswith(question + "JSON:")
