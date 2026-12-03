"""Program labels. The oracle accepts only the public tensor and question."""
from .protocol import Insufficient, Unsupported, cell, convert, execute, field, number, window


def endpoint_refs(query):
    return [(query["field"], query["asset"], query["start"]),
            (query["field"], query["asset"], query["stop"] - 1)]


def paired_refs(inp, q):
    return [(name, q["asset"], t) for t in window(inp, q["start"], q["stop"])
            for name in q["fields"]]


def pair_signs(values):
    return [None if x is None or y is None else int(x > y) - int(x < y)
            for x, y in zip(values[::2], values[1::2], strict=True)]


def paired_wins(signs):
    if not signs or None in signs:
        raise Insufficient
    return signs.count(1)


def set_values(value):
    return [number(v) for v in sorted(value, key=lambda v: (v is None, v if v is not None else 0))]


def simple_expression_refs(inp, ast):
    op, name, asset = ast["op"], ast["field"], ast["asset"]
    if op == "at":
        return [(name, asset, ast["time"])]
    if op == "cs_rank":
        return [(name, other, ast["time"]) for other in inp["assets"]]
    if op in {"count_valid", "ts_mean"}:
        return [(name, asset, t) for t in window(inp, ast["start"], ast["stop"])]
    if op == "ts_delta" and ast["stop"] - ast["start"] >= 2:
        return endpoint_refs(ast)
    return []


def expression_certificate(inp, ast):
    op = ast["op"]
    if op == "vec_mean":
        ref = (ast["field"], ast["asset"], ast["time"])
        return [["set", *ref, set_values(cell(inp, *ref))]]
    if op in {"sub", "safe_div"}:
        return [["arg", i, number(execute(inp, arg).value)] for i, arg in enumerate(ast["args"])]
    refs = simple_expression_refs(inp, ast)
    if refs:
        return [[*ref, number(cell(inp, *ref))] for ref in refs]
    return [["expr", number(execute(inp, ast).value)]]


def relation_values(inp, q, refs):
    left, right = (field(inp, name)["unit"] for name in q["fields"])
    convert(0, right, left)
    raw = [cell(inp, *ref) for ref in refs]
    return [convert(x, right, left) if i % 2 and x is not None else x
            for i, x in enumerate(raw)]


def oracle(inp, q):
    evidence = []
    value = None
    try:
        kind = q["kind"]
        if kind in {"target", "observed"}:
            refs = endpoint_refs(q)
            first, last = (cell(inp, *r) for r in refs)
            evidence = [[*r, number(v)] for r, v in zip(refs, (first, last))]
            mapping = field(inp, q["field"])["mapping"]
            if kind == "target":
                evidence.append(["mapping", q["field"], mapping])
            if first is None or last is None or (kind == "target" and min(first, last) <= 0):
                raise Insufficient
            value = last < first if kind == "target" and mapping == "inverse" else last > first
        elif kind == "paired":
            refs = paired_refs(inp, q)
            signs = pair_signs(relation_values(inp, q, refs))
            evidence = [["pairs", signs]]
            value = paired_wins(signs)
        elif kind == "expr":
            value = execute(inp, q["ast"]).value
            evidence = expression_certificate(inp, q["ast"])
            if value is None:
                raise Insufficient
        elif kind == "unit":
            value = field(inp, q["field"])["unit"]
            evidence = [["unit", q["field"], value]]
        else:
            raise Unsupported
        status = "ok"
    except Insufficient:
        status = "insufficient"
    except Unsupported:
        status, evidence = "unsupported", []
    return {"answer": number(value) if not isinstance(value, str) else value,
            "evidence": evidence, "status": status}
