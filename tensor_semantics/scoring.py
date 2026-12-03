"""Verify decoded JSON and semantic certificates against visible input."""
import json
import math
import random
from collections import defaultdict
from statistics import mean

from .protocol import Unsupported, cell, execute, field, number
from .tasks import (endpoint_refs, paired_refs, pair_signs, relation_values, set_values,
                    simple_expression_refs)

TOLERANCE = 1e-6


def equal(a, b):
    if type(b) in (int, float):
        return type(a) in (int, float) and math.isfinite(a) and math.isclose(
            a, b, abs_tol=TOLERANCE, rel_tol=TOLERANCE)
    return type(a) is type(b) and a == b


def equal_list(a, b):
    return isinstance(a, list) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))


def unique_keys(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("duplicate JSON key")
        obj[k] = v
    return obj


def verify_evidence(inp, q, items, status):
    if not isinstance(items, list) or any(not isinstance(x, list) or not x for x in items):
        return False
    if status == "unsupported":
        return not items
    refs, claims = {}, set()
    kind = q["kind"]
    for item in items:
        key = item[0]
        if len(item) == 4:
            f, a, t, v = item
            actual = cell(inp, f, a, t)
            if isinstance(actual, tuple) or not equal(v, number(actual)):
                return False
            refs[(f, a, t)] = v
        elif key in ("unit", "mapping") and len(item) == 3:
            _, f, v = item
            if field(inp, f)[key] != v:
                return False
            claims.add((key, f))
        elif key == "pairs" and kind == "paired" and len(item) == 2:
            signs = pair_signs(relation_values(inp, q, paired_refs(inp, q)))
            if not equal_list(item[1], signs):
                return False
            claims.add(("pairs",))
        elif key == "expr" and kind == "expr" and len(item) == 2:
            if not equal(item[1], number(execute(inp, q["ast"]).value)):
                return False
            claims.add(("expr",))
        elif key == "arg" and kind == "expr" and len(item) == 3:
            i = item[1]
            args = q["ast"].get("args", [])
            if type(i) is not int or not 0 <= i < len(args) or not equal(
                item[2], number(execute(inp, args[i]).value)
            ):
                return False
            claims.add(("arg", i))
        elif key == "set" and kind == "expr" and len(item) == 5:
            _, f, a, t, claimed = item
            actual = cell(inp, f, a, t)
            if not isinstance(actual, tuple) or not isinstance(claimed, list):
                return False
            claimed = sorted(claimed, key=lambda v: (v is None, v if v is not None else 0))
            if not equal_list(claimed, set_values(actual)):
                return False
            claims.add(("set", f, a, t))
        else:
            return False
    if kind in {"target", "observed"}:
        return set(endpoint_refs(q)) <= refs.keys() and (
            kind == "observed" or ("mapping", q["field"]) in claims)
    if kind == "unit":
        return ("unit", q["field"]) in claims
    if kind == "paired":
        return ("pairs",) in claims or (bool(refs) and set(paired_refs(inp, q)) <= refs.keys())
    ast = q["ast"]
    if ast["op"] in {"sub", "safe_div"}:
        return {("arg", 0), ("arg", 1)} <= claims
    if ast["op"] == "vec_mean":
        return ("set", ast["field"], ast["asset"], ast["time"]) in claims
    required = simple_expression_refs(inp, ast)
    return set(required) <= refs.keys() if required else ("expr",) in claims


def invalid_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def score(row, decoded):
    bad = {"json": False, "answer": False, "evidence": False, "joint": False}
    try:
        obj = json.loads(decoded, object_pairs_hook=unique_keys, parse_constant=invalid_constant)
    except (ValueError, TypeError, RecursionError):
        return bad
    if not isinstance(obj, dict) or set(obj) != {"answer", "evidence", "status"}:
        return bad
    inp, q = row["input"], row["query"]
    expected = row["target"]
    answer = obj["status"] == expected["status"] and equal(obj["answer"], expected["answer"])
    try:
        evidence = verify_evidence(inp, q, obj["evidence"], expected["status"])
    except (ValueError, KeyError, TypeError, OverflowError, IndexError):
        evidence = False
    return {"json": True, "answer": answer, "evidence": evidence, "joint": answer and evidence}


def report(predictions):
    buckets = defaultdict(list)
    groups = defaultdict(dict)
    for r in predictions:
        for key in ("overall", r["family"], r["family"] + ":" + r["region"],
                    r["family"] + "/" + r["condition"]):
            buckets[key].append(r)
        groups[r["group"]][r["family"], r["condition"]] = r
    metrics = {k: {"n": len(rs), **{m: mean(r["score"][m] for r in rs)
                                    for m in ("json", "answer", "evidence", "joint")}}
               for k, rs in sorted(buckets.items())}
    interventions = defaultdict(list)
    quad = [f"quad_{d}_{m}" for d in (0, 1) for m in ("identity", "inverse")]
    for rows in groups.values():
        def check(key, pairs):
            if all(p in rows for p in pairs):
                interventions[key].append(all(rows[p]["score"]["joint"] for p in pairs))

        check("quad_all", [("joint", c) for c in quad])
        for c in quad:
            d, m = c.split("_")[1:]
            alt = "inverse" if m == "identity" else "identity"
            check("definition_flip", [("joint", c), ("joint", f"quad_{d}_{alt}")])
            check("numeric_flip", [("joint", c), ("joint", f"quad_{1-int(d)}_{m}")])
            if m == "inverse":
                check("question_flip", [("joint", c), ("observed", c)])
            for variant in ("paraphrase", "anonymous", "wording"):
                check(variant, [("joint", c), ("joint", variant + "_" + c)])
        check("pairing_update", [("paired", "aligned"), ("paired", "shuffled")])
        for c in ("aligned", "shuffled"):
            check("asset_reorder", [("paired", c), ("paired", "assets_" + c)])
        check("element_reorder", [("vector", "base"), ("vector", "elements")])
    return {"metrics": metrics, "interventions": {
        k: {"n": len(v), "joint_both": mean(v)} for k, v in interventions.items()}}


def compare(a, b, draws=2000):
    left = {r["id"]: r for r in a}
    right = {r["id"]: r for r in b}
    if set(left) != set(right) or not left:
        raise ValueError("expected identical, nonempty evaluation rows")
    grouped = defaultdict(list)
    for key, ar in left.items():
        br = right[key]
        grouped[ar["group"]].append(int(br["score"]["joint"]) - int(ar["score"]["joint"]))
    totals = [(sum(v), len(v)) for v in grouped.values()]
    rng = random.Random(4331)
    estimates = []
    for _ in range(draws):
        boot = rng.choices(totals, k=len(totals))
        estimates.append(sum(t[0] for t in boot) / sum(t[1] for t in boot))
    estimates.sort()
    n = len(estimates)
    return {"groups": len(totals), "draws": draws, "delta_b_minus_a": sum(t[0] for t in totals) /
            sum(t[1] for t in totals), "ci95": [estimates[int(.025*n)], estimates[int(.975*n)]],
            "scope": "paired scenario bootstrap conditional on one training seed"}
