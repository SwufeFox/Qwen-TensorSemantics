"""Audit free trend predictions against a frozen dataset, without using logged scores."""
import argparse
import json
from collections import defaultdict

from tensor_semantics.dataset import load_rows
from tensor_semantics.protocol import field
from tensor_semantics.scoring import equal, invalid_constant, unique_keys
from tensor_semantics.trend_trace import DIRECTION_TAGS, TREND_KINDS, score_trace, trace_target

COMPONENTS = ("json", "endpoints", "mapping", "x_direction", "q_direction",
              "answer", "status", "strict_joint")


def parse(decoded):
    try:
        obj = json.loads(decoded, object_pairs_hook=unique_keys, parse_constant=invalid_constant)
    except (ValueError, TypeError, RecursionError):
        return {}
    return obj if isinstance(obj, dict) else {}


def endpoints_match(items, expected):
    for endpoint in expected:
        values = [item[3] for item in items if len(item) == 4 and item[:3] == endpoint[:3]]
        if not values or not all(equal(value, endpoint[3]) for value in values):
            return False
    return True


def components(row, decoded):
    query = row["query"]
    target = trace_target(row)
    obj = parse(decoded)
    evidence = obj.get("evidence")
    items = [item for item in evidence if isinstance(item, list) and item] if isinstance(evidence, list) else []
    target_items = target["evidence"]
    strict = score_trace(row, decoded)
    supported = target["status"] != "unsupported"
    mapping = None
    endpoints = None
    if supported:
        expected_endpoints = [item for item in target_items if len(item) == 4]
        endpoints = isinstance(evidence, list) and endpoints_match(items, expected_endpoints)
        claimed_mapping = [item for item in items if item[0] == "mapping"]
        grounded_mapping = ["mapping", query["field"], field(row["input"], query["field"])["mapping"]]
        mapping = (isinstance(evidence, list)
                   and all(item == grounded_mapping for item in claimed_mapping)
                   and (query["kind"] == "observed" or bool(claimed_mapping)))

    directions = {}
    for tag in DIRECTION_TAGS:
        expected = [item for item in target_items if item[0] == tag]
        claimed = [item for item in items if item[0] == tag]
        directions[tag] = claimed == expected if expected else None
    raw_answer = obj.get("answer")
    answer = "answer" in obj and equal(raw_answer, target["answer"])
    status = "status" in obj and obj["status"] == target["status"]
    return {
        "id": row["id"], "group": row["group"], "family": row["family"],
        "condition": row["condition"], "json": strict["json"],
        "endpoints": endpoints, "mapping": mapping, **directions,
        "unexpected_q_direction": query["kind"] == "observed" and any(
            item[0] == "q_direction" for item in items),
        "answer": answer, "status": status, "strict_joint": strict["joint"],
        "predicted_answer": raw_answer if type(raw_answer) is bool else None,
        "expected_answer": target["answer"],
    }


def counts(rows):
    result = {}
    for key in COMPONENTS:
        applicable = [r[key] for r in rows if r[key] is not None]
        result[key] = {"n": len(applicable), "correct": sum(applicable)}
    return result


def flip_edges(results):
    """Each physical counterfactual edge is counted once, among canonical controls."""
    by_group = defaultdict(dict)
    for row in results:
        by_group[row["group"]][row["family"], row["condition"]] = row

    directions = (0, 1)
    mappings = ("identity", "inverse")
    edge_specs = {
        "definition_flip": [(("joint", f"quad_{d}_identity"), ("joint", f"quad_{d}_inverse"))
                            for d in directions],
        "numeric_flip": [(("joint", f"quad_0_{m}"), ("joint", f"quad_1_{m}")) for m in mappings],
        "question_flip": [(("joint", f"quad_{d}_inverse"), ("observed", f"quad_{d}_inverse"))
                          for d in directions],
    }
    out = {}
    for kind, specs in edge_specs.items():
        pairs = []
        for group in by_group.values():
            for left, right in specs:
                if left in group and right in group:
                    a, b = group[left], group[right]
                    if (type(a["expected_answer"]) is bool and type(b["expected_answer"]) is bool
                            and a["expected_answer"] != b["expected_answer"]):
                        pairs.append((a, b))
        out[kind] = {
            "n": len(pairs),
            "answers_flip": sum(type(a["predicted_answer"]) is bool and type(b["predicted_answer"]) is bool
                                and a["predicted_answer"] != b["predicted_answer"] for a, b in pairs),
            "answers_both_correct": sum(a["answer"] and b["answer"] for a, b in pairs),
            "strict_joint_both_correct": sum(a["strict_joint"] and b["strict_joint"] for a, b in pairs),
        }
    return out


def by_id(rows, name):
    indexed = {r["id"]: r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"duplicate row IDs in {name}")
    return indexed


def analyze(rows, predictions):
    data = by_id(rows, "dataset")
    preds = by_id(predictions, "predictions")
    if missing := preds.keys() - data.keys():
        raise ValueError(f"{len(missing)} predictions have no frozen dataset row")
    results = [components(data[rid], p["decoded"]) for rid, p in preds.items()
               if data[rid]["query"]["kind"] in TREND_KINDS]
    if not results:
        raise ValueError("no trend predictions to analyze")
    wrong_inputs = [r for r in results if r["json"] and r["endpoints"] and r["mapping"] and not r["answer"]]
    wrong_trace = [r for r in wrong_inputs if r["x_direction"]
                   and (r["q_direction"] is True or
                        (r["family"] == "observed" and not r["unexpected_q_direction"]))]
    return {
        "predictions": len(predictions), "nontrend_ignored": len(predictions) - len(results),
        "overall": counts(results),
        "by_family": {family: counts([r for r in results if r["family"] == family])
                      for family in ("joint", "observed")},
        "flip_edges": flip_edges(results),
        "wrong_answer_with_correct_endpoints_and_mapping": [r["id"] for r in wrong_inputs],
        "wrong_answer_with_correct_trace": [r["id"] for r in wrong_trace],
        "rows": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="frozen dataset JSONL")
    parser.add_argument("--predictions", required=True, help="trainer predictions JSONL")
    args = parser.parse_args()
    print(json.dumps(analyze(load_rows(args.data), load_rows(args.predictions)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
