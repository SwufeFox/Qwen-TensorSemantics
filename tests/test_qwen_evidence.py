import copy

import pytest

from tensor_semantics.dataset import compact, load_rows
from tensor_semantics.evidence import coordinate_target, evaluate_certificate
from tensor_semantics.evidence_data import CASES, prepare_data, sample_order, verify_data
from tensor_semantics.render import prompt_parts
from tensor_semantics.trend_trace import trace_target


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    root = tmp_path_factory.mktemp("qwen-evidence")
    prepare_data(root)
    return root


def test_sampling_keeps_quartets_together_at_identical_exposure(frozen):
    train = load_rows(frozen / "train.jsonl")
    grouped = sample_order(train, 741, "grouped")
    shuffled = sample_order(train, 741, "shuffled")
    assert sorted(grouped) == sorted(shuffled) == list(range(len(train)))
    assert grouped == sample_order(train, 741, "grouped")
    for start in range(0, len(grouped), 4):
        batch = [train[i] for i in grouped[start:start + 4]]
        assert len({(row["group"], row["family"]) for row in batch}) == 1
        assert {row["condition"] for row in batch} == set(CASES)
    assert any(len({train[i]["group"] for i in shuffled[start:start + 4]}) > 1 for start in range(0, len(shuffled), 4))


def test_data_freezer_checks_split_bytes_and_keeps_scale_ranges_disjoint(frozen, tmp_path):
    manifest = verify_data(frozen)
    assert set(manifest["splits"]) == {"train", "calibration", "dev"}
    assert sorted(p.name for p in frozen.iterdir()) == ["calibration.jsonl", "dev.jsonl", "manifest.json", "train.jsonl"]
    train = load_rows(frozen / "train.jsonl")
    shifted = [r for r in load_rows(frozen / "dev.jsonl") if r["panel"] == "shifted"]

    def values(rows):
        return [v for r in rows for f in r["input"]["fields"] for time in f["values"] for v in time]

    assert max(values(train)) < min(values(shifted))
    for path in frozen.iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())
    with (tmp_path / "dev.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="invalid manifest digest for dev"):
        verify_data(tmp_path)


def test_text_exposes_dates_and_omits_structured_query(frozen):
    rows = load_rows(frozen / "train.jsonl")
    by_case = {r["condition"]: r for r in rows[:8] if r["family"] == "joint"}
    a, b = (by_case[key] for key in ("quad_0_inverse", "quad_1_inverse"))

    def nonnumeric(row):
        return "".join(p for p in prompt_parts(row, evidence_coordinates=True, include_query=False) if isinstance(p, str))

    text = nonnumeric(a)
    assert text == nonnumeric(b)
    assert compact(a["query"]) not in text
    assert '"start"' not in text and '"stop"' not in text
    for t in (a["query"]["start"], a["query"]["stop"] - 1):
        assert a["input"]["dates"][t] in a["question"]


def test_lookup_never_corrects_wrong_coordinates_or_answers(frozen):
    row = next(r for r in load_rows(frozen / "dev.jsonl") if r["panel"] == "base" and r["family"] == "joint")
    target = coordinate_target(row["target"])

    def grade(attempt):
        return evaluate_certificate(row, compact(attempt), coordinates=True, trace=False)["score"]

    assert grade(target)["joint"]
    wrong = copy.deepcopy(target)
    wrong["evidence"][0][1] = next(a for a in row["input"]["assets"] if a != row["query"]["asset"])
    assert grade(wrong)["answer"] and not grade(wrong)["evidence"]
    assert not grade({**target, "answer": not target["answer"]})["joint"]
    more = {**target, "evidence": [*target["evidence"], row["target"]["evidence"][0]]}
    assert not grade(more)["evidence"]


def test_raw_and_component_rescoring_only_changes_the_stated_output(frozen):
    row = next(r for r in load_rows(frozen / "dev.jsonl")
               if r["panel"] == "base" and r["family"] == "joint" and r["condition"] == "quad_0_inverse")
    raw = copy.deepcopy(row["target"])
    raw["evidence"][0][3] += 100
    evaluated = evaluate_certificate(row, compact(raw), coordinates=False, trace=False)
    assert not evaluated["score"]["joint"] and evaluated["lookup_score"]["joint"]
    trace = coordinate_target(trace_target(row))
    trace["answer"] = not trace["answer"]
    evaluated = evaluate_certificate(row, compact(trace), coordinates=True, trace=True)
    assert not evaluated["score"]["joint"] and evaluated["composed_score"]["joint"]
    mapping = next(item for item in trace["evidence"] if item[0] == "mapping")
    mapping[2] = "identity"
    assert not evaluate_certificate(row, compact(trace), coordinates=True, trace=True)["composed_score"]["joint"]
