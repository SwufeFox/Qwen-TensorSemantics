"""Score generated trend certificates and read values only at their stated coordinates."""
import json
from collections import defaultdict

from .dataset import compact
from .protocol import cell, field, number
from .scoring import equal, invalid_constant, report, score, unique_keys
from .tasks import endpoint_refs
from .trend_trace import score_trace


def reference(item, length):
    if len(item) == length and type(item[0]) is str and type(item[1]) is str and type(item[2]) is int:
        return tuple(item[:3])
    return None


def coordinate_target(target):
    return {**target, "evidence": [item[:3] if reference(item, 4) else item for item in target["evidence"]]}


def parse_certificate(decoded):
    try:
        output = json.loads(decoded, object_pairs_hook=unique_keys, parse_constant=invalid_constant)
    except (ValueError, TypeError, RecursionError):
        return None
    if (not isinstance(output, dict) or set(output) != {"answer", "status", "evidence"}
            or not isinstance(output["evidence"], list)
            or any(not isinstance(item, list) or not item for item in output["evidence"])):
        return None
    return output


def read_values(inp, evidence, length):
    values = []
    for item in evidence:
        ref = reference(item, length)
        if ref is None:
            values.append(item)
            continue
        try:
            raw = cell(inp, *ref)
        except (KeyError, ValueError, TypeError):
            values.append(item)
            continue
        values.append(item if isinstance(raw, tuple) else [*ref, number(raw)])
    return values


def composed_answer(output, mappings):
    """Compose only emitted components. The predicted status and all evidence remain in place."""
    directions = [item[1] for item in output["evidence"] if len(item) == 2 and item[0] == "x_direction"]
    if len(directions) != 1 or directions[0] not in ("up", "down", "flat", None):
        return None
    if len(mappings) > 1 or (mappings and mappings[0][2] not in ("identity", "inverse")):
        return None
    direction = directions[0]
    inverse = bool(mappings and mappings[0][2] == "inverse")
    return None if direction is None or output["status"] != "ok" else direction == ("down" if inverse else "up")


def evaluate_certificate(row, decoded, *, coordinates, trace):
    grader = score_trace if trace else score
    length = 3 if coordinates else 4
    output = parse_certificate(decoded)
    evidence = output["evidence"] if output is not None else []
    refs = [ref for item in evidence if (ref := reference(item, length)) is not None]
    query = row["query"]
    coordinates_correct = len(refs) == 2 and set(refs) == set(endpoint_refs(query))
    mappings = [item for item in evidence if len(item) == 3 and item[0] == "mapping" and reference(item, 3) is None]
    if query["kind"] == "observed":
        mapping_correct = output is not None and not mappings
    else:
        mapping_correct = mappings == [["mapping", query["field"], field(row["input"], query["field"])["mapping"]]]
    expected_items = 2 + int(query["kind"] == "target")
    if trace:
        expected_items += 1 + int(query["kind"] == "target")
    expected_refs = coordinates_correct and mapping_correct and len(evidence) == expected_items
    resolved = {**output, "evidence": read_values(row["input"], evidence, length)} if output is not None else None

    def grade(candidate):
        try:
            result = grader(row, compact(candidate)) if candidate is not None else grader(row, decoded)
        except (ValueError, RecursionError):
            result = grader(row, "")
        if not expected_refs:
            result.update(evidence=False, joint=False)
        return result

    lookup = grade(resolved)
    native = lookup if coordinates else grade(output)
    results = {"score": native, "lookup_score": lookup, "coordinates_correct": coordinates_correct,
               "mapping_correct": mapping_correct,
               "status_correct": output is not None and output["status"] == row["target"]["status"],
               "answer_value_correct": output is not None and equal(output["answer"], row["target"]["answer"])}
    if trace:
        composed = {**resolved, "answer": composed_answer(output, mappings)} if resolved is not None else None
        results["composed_score"] = grade(composed)
    return results


def study_report(predictions):
    panels = defaultdict(list)
    for row in predictions:
        panels[row["panel"]].append(row)
    results = {}
    for panel, rows in panels.items():
        result = {"strict": report(rows),
                  "lookup": report([{**row, "score": row["lookup_score"]} for row in rows]),
                  "generation": {"n": len(rows), "length": sum(r["finish"] == "length" for r in rows),
                                 "generated_tokens": sum(r["generated_tokens"] for r in rows)},
                  "status_correct": sum(r["status_correct"] for r in rows),
                  "answer_value_correct": sum(r["answer_value_correct"] for r in rows),
                  "coordinates_correct": sum(r["coordinates_correct"] for r in rows),
                  "mapping_correct": sum(r["mapping_correct"] for r in rows)}
        if "composed_score" in rows[0]:
            result["composed"] = report([{**row, "score": row["composed_score"]} for row in rows])
        results[panel] = result
    return results
