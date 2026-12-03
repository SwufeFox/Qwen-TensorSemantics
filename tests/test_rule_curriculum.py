from hashlib import sha256

import pytest

from tensor_semantics.dataset import compact
from tensor_semantics.rule_curriculum import audit_rules, evaluate_rules, rule_splits, score_rule


def predictions(rows, wrong=()):
    wrong = set(wrong)
    return [{"id": row["id"], "decoded": compact({"answer": row["target"]["answer"] != (i in wrong)})}
            for i, row in enumerate(rows)]


def test_frozen_rule_splits_and_component_wording():
    splits = rule_splits()
    expected = {
        "canonical": (1, 8, "11ce37bfb54305055a1e8123c1eff9081a59306a03f73f3898b78c592b1caf67"),
        "train": (8, 64, "d976b7002c47b0a3648240d5f8ae69994541cdac7f3a40a29c6d7df114b93c49"),
        "dev": (16, 128, "4a251a2fd4621b8b2f74c9a1c8f0763dde23606b213f8cfbb6cf4b7737f967fd"),
    }
    for split, (groups, n, frozen) in expected.items():
        rows = splits[split]
        assert audit_rules(rows) == {"groups": groups, "rows": n, "balanced_views": groups * 6}
        assert sha256(compact(rows).encode()).hexdigest() == frozen
        assert all(row["id"] not in row["prompt"] for row in rows)
        assert all("true" not in row["prompt"].casefold() and "false" not in row["prompt"].casefold()
                   for row in rows)
    assert splits["canonical"] == splits["train"][:8]
    assert splits["canonical"][0] is not splits["train"][0]
    assert {row["id"] for row in splits["train"]}.isdisjoint(row["id"] for row in splits["dev"])
    for axis in ("direction", "mapping", "question"):
        train = {row["surface"][axis].casefold() for row in splits["train"]}
        dev = {row["surface"][axis].casefold() for row in splits["dev"]}
        assert len(train) == 16 and len(dev) == 32
        assert not train & dev


def test_truth_table_and_group_audit_reject_imbalanced_surfaces():
    canonical = rule_splits()["canonical"]
    assert [r["target"]["answer"] for r in canonical] == [
        True, True, True, False, False, False, False, True,
    ]
    with pytest.raises(ValueError, match="complete groups"):
        audit_rules(canonical[:-1])
    canonical[1]["surface"]["direction"] = "unique sign wording"
    with pytest.raises(ValueError, match="unbalanced"):
        audit_rules(canonical)


@pytest.mark.parametrize("invalid", (
    '{"answer":1}', '{"answer":null}', '{"answer":"true"}', '{"answer":true,"answer":false}',
    '{"answer":true,"evidence":[]}', '{"answer":NaN}', 'true', 'answer: true',
))
def test_rule_scorer_requires_single_boolean_key(invalid):
    row = rule_splits()["canonical"][0]
    assert score_rule(row, invalid) == {"json": False, "answer": False}
    assert score_rule(row, '{"answer": true}') == {"json": True, "answer": True}
    assert score_rule(row, '{"answer": false}') == {"json": True, "answer": False}


def test_dev_gate_checks_answer_and_complete_groups():
    rows = rule_splits()["dev"]
    perfect = evaluate_rules(rows, predictions(rows))
    assert perfect["passed"]
    assert perfect["flips"] == {
        key: {"n": 32, "correct": 32}
        for key in ("definition_flip", "numeric_flip", "question_flip")
    }

    # Seven errors in one group preserve the group and edge thresholds.
    low_answer = evaluate_rules(rows, predictions(rows, range(7)))
    assert low_answer["overall"]["answer"] == 121 and low_answer["groups"]["correct"] == 15
    assert all(v["correct"] >= 24 for v in low_answer["flips"].values()) and not low_answer["passed"]
    assert evaluate_rules(rows, predictions(rows, range(6)))["passed"]

    # Spreading five errors across different groups passes 95% but fails complete groups.
    low_groups = evaluate_rules(rows, predictions(rows, (0, 8, 16, 24, 32)))
    assert low_groups["accuracy"] >= .95 and low_groups["groups"]["correct"] == 11
    assert not low_groups["passed"]


def test_canonical_gate_and_evaluation_coverage():
    splits = rule_splits()
    rows = splits["canonical"]
    assert evaluate_rules(rows, predictions(rows))["passed"]
    assert not evaluate_rules(rows, predictions(rows, (6,)))["passed"]
    missing = predictions(rows)[:-1]
    with pytest.raises(ValueError, match="one prediction"):
        evaluate_rules(rows, missing)
    with pytest.raises(ValueError, match="one prediction"):
        evaluate_rules(rows, missing + missing[:1])
    dev_subset = splits["dev"][:8]
    assert not evaluate_rules(dev_subset, predictions(dev_subset))["passed"]


def test_explicit_rule_is_identical_for_every_state_and_split():
    from tensor_semantics.rule_curriculum import EXPLICIT_RULE, explicit_rule_splits

    original, guided = rule_splits(), explicit_rule_splits()
    assert original.keys() == guided.keys()
    for split, rows in original.items():
        for row, guided_row in zip(rows, guided[split], strict=True):
            assert guided_row == dict(row, prompt=EXPLICIT_RULE + row["prompt"])
