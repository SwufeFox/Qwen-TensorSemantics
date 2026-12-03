from collections import Counter, defaultdict

from tensor_semantics.dataset import compact, leakage_check, records
from tensor_semantics.render import prompt_parts, serialize
from tensor_semantics.scoring import compare, report, score
from tensor_semantics.tasks import oracle


def test_complete_data_controls_and_final_view():
    rows = list(records("core"))
    audit = leakage_check(rows)
    assert audit["quad_groups"] == 544
    assert len({r["group"] for r in rows if r["split"] == "test"}) == 240
    assert len({r["group"] for r in rows if r["region"] == "holdout"}) == 60
    units = Counter(r["target"]["answer"] for r in rows if r["family"] == "metadata")
    assert set(units.values()) == {136}
    votes = defaultdict(Counter)
    for r in rows:
        text = serialize(r)
        assert r["id"] not in text and r["group"] not in text
        if r["family"] != "joint" or not r["condition"].startswith("quad_"):
            continue
        parts = list(prompt_parts(r))
        names = tuple(p for p in parts if isinstance(p, str) and '"definition"' not in p)
        cells = tuple(compact(p) for p in parts if not isinstance(p, str))
        votes["numeric", r["split"], names, cells][r["target"]["answer"]] += 1
        # The norm is numerically derived, and belongs to the numeric view.
        meta = tuple(p.split(',"norm"')[0] if '"definition"' in p else p
                     for p in parts if isinstance(p, str))
        votes["meta", r["split"], meta][r["target"]["answer"]] += 1
    assert all(c[True] == c[False] for c in votes.values())


def test_counterfactuals_update_program_labels_and_use_question():
    rows = {(r["family"], r["condition"]): r for r in records("core", {"dev": 1})}
    def answer(f, c):
        return rows[f, c]["target"]["answer"]

    assert answer("joint", "quad_0_identity") != answer("joint", "quad_0_inverse")
    assert answer("joint", "quad_0_identity") != answer("joint", "quad_1_identity")
    left, right = rows["joint", "quad_0_inverse"], rows["observed", "quad_0_inverse"]
    assert left["input"] == right["input"]
    assert left["target"]["answer"] != right["target"]["answer"]
    for variant in ("anonymous", "paraphrase", "wording"):
        assert answer("joint", "quad_0_identity") == answer("joint", variant + "_quad_0_identity")
    assert answer("paired", "aligned") != answer("paired", "shuffled")
    aligned = rows["paired", "aligned"]["input"]["fields"]
    shuffled = rows["paired", "shuffled"]["input"]["fields"]
    assert aligned[0] == shuffled[0]
    assert sorted(v[0] for v in aligned[1]["values"]) == sorted(v[0] for v in shuffled[1]["values"])
    assert aligned[1]["norm"] == shuffled[1]["norm"]
    assert answer("paired", "shuffled") == answer("paired", "assets_shuffled")
    assert rows["joint", "masked"]["target"]["status"] == "insufficient"


def test_score_accepts_equivalent_evidence_and_rejects_wrong_values():
    rows = list(records("core", {"dev": 1}))
    trend = next(r for r in rows if r["family"] == "joint")
    correct = oracle(trend["input"], trend["query"])
    correct["evidence"].reverse()
    assert score(trend, compact(correct))["joint"]
    correct["evidence"][1][-1] += 1
    assert score(trend, compact(correct)) == {"json": True, "answer": True, "evidence": False, "joint": False}
    assert not score(trend, '{"answer":false,"answer":true,"evidence":[],"status":"ok"}')["json"]


def test_oracle_covers_extension_and_grouped_report():
    rows = list(records("extension", {"train": 2, "dev": 2, "test": 2}))
    preds = [dict(r, score=score(r, compact(r["target"]))) for r in rows]
    assert all(r["score"]["joint"] for r in preds)
    assert report(preds)["interventions"]["element_reorder"]["joint_both"] == 1
    assert compare(preds, preds, draws=30)["ci95"] == [0, 0]


def test_evidence_first_changes_order_without_changing_the_example_or_score():
    import json

    from tensor_semantics.render import JSON_ORDERS, ordered_target

    row = next(records("core", {"train": 1}))
    original = list(prompt_parts(row))
    evidence_first = list(prompt_parts(row, "evidence_first"))
    assert original[1:] == evidence_first[1:]
    assert original[0].replace("answer,evidence,status", "evidence,answer,status") == evidence_first[0]
    assert ordered_target(row["target"], "answer_first") == compact(row["target"])
    reordered = ordered_target(row["target"], "evidence_first")
    assert tuple(json.loads(reordered)) == JSON_ORDERS["evidence_first"]
    assert score(row, reordered) == score(row, compact(row["target"]))
    assert score(row, reordered)["joint"]
