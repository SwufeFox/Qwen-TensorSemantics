"""Optional, independently verified direction steps for trend evidence."""
import json

from .dataset import compact
from .protocol import cell, field
from .scoring import invalid_constant, score, unique_keys
from .tasks import endpoint_refs

TREND_KINDS = ("target", "observed")
DIRECTION_TAGS = ("x_direction", "q_direction")


def trend_guide(row):
    if row["query"]["kind"] not in TREND_KINDS:
        return ""
    return (
        'After the endpoint rows give ["x_direction",direction]. '
        'For a target trend, follow it with the mapping and ["q_direction",direction]. '
        'Direction is "up", "down", "flat", or null. Compare the last endpoint to the first. '
        'The inverse mapping reverses up and down. Missing endpoints make the direction null. '
        'The target trend requires positive endpoints. Answer true only for an up trend.'
    )


def _direction_steps(inp, q):
    first, last = (cell(inp, *ref) for ref in endpoint_refs(q))
    x_direction = None
    if first is not None and last is not None:
        x_direction = "up" if last > first else "down" if last < first else "flat"
    steps = [["x_direction", x_direction]]
    if q["kind"] == "target":
        mapping = field(inp, q["field"])["mapping"]
        if mapping not in ("identity", "inverse"):
            raise ValueError(f"unknown trend mapping {mapping!r}")
        q_direction = None
        if x_direction is not None and min(first, last) > 0:
            q_direction = ({"up": "down", "down": "up", "flat": "flat"}[x_direction]
                           if mapping == "inverse" else x_direction)
        steps.append(["q_direction", q_direction])
    return steps


def trace_target(row):
    target, q = row["target"], row["query"]
    if q["kind"] not in TREND_KINDS or target["status"] == "unsupported":
        return target
    steps = _direction_steps(row["input"], q)
    # Base certificates put the two endpoints before any target mapping.
    evidence = target["evidence"]
    return dict(target, evidence=[*evidence[:2], *steps[:1], *evidence[2:], *steps[1:]])


def score_trace(row, decoded):
    q, target = row["query"], row["target"]
    if q["kind"] not in TREND_KINDS:
        return score(row, decoded)
    try:
        obj = json.loads(decoded, object_pairs_hook=unique_keys, parse_constant=invalid_constant)
    except (ValueError, TypeError, RecursionError):
        return score(row, decoded)
    if not isinstance(obj, dict) or not isinstance(obj.get("evidence"), list):
        return score(row, decoded)

    base, steps = [], []
    for item in obj["evidence"]:
        is_step = isinstance(item, list) and item and item[0] in DIRECTION_TAGS
        (steps if is_step else base).append(item)

    try:
        base_decoded = compact(dict(obj, evidence=base))
    except (ValueError, RecursionError):
        return score(row, decoded)
    result = score(row, base_decoded)
    expected = [] if target["status"] == "unsupported" else _direction_steps(row["input"], q)
    # Order in evidence is flexible. Every required step must appear once and agree with the input.
    trace_ok = len(steps) == len(expected) and all(step in steps for step in expected)
    if not trace_ok:
        result.update(evidence=False, joint=False)
    return result
