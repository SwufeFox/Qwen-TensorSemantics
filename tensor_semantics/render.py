"""Shared textual context. Cell contents are the only A/B prompt difference."""
from .dataset import compact
from .trend_trace import trend_guide

JSON_ORDERS = {
    "answer_first": ("answer", "evidence", "status"),
    "evidence_first": ("evidence", "answer", "status"),
}


def ordered_target(target, output_order):
    return compact({key: target[key] for key in JSON_ORDERS[output_order]})


def expression_guide(ast):
    if ast is None:
        return ""
    op = ast["op"]
    evidence = {
        "ts_delta": "two [field,asset,time,value] endpoint rows" if ast.get("stop", 0) - ast.get("start", 0) >= 2 else '[["expr",result]]',
        "at": "one [field,asset,time,value] row",
        "cs_rank": "one [field,asset,time,value] row for each asset",
        "ts_mean": "a [field,asset,time,value] row for each point or an expression result for an empty window",
        "count_valid": "a [field,asset,time,value] row for each point or an expression result for an empty window",
        "vec_mean": '[["set",field,asset,time,[elements including missing, excluding padding]]]',
        "sub": '[["arg",0,left value],["arg",1,right value]]',
        "safe_div": '[["arg",0,left value],["arg",1,right value]]',
    }.get(op, '[["expr",result]]')
    return "Give expression result; evidence is " + evidence + ". Windows are [start,stop)."


def prompt_parts(r, output_order="answer_first", trend_trace=False, question_last=False, *,
                 evidence_coordinates=False, include_query=True):
    inp, q = r["input"], r["query"]
    kind = q["kind"]
    # Program dispatch flags are withheld for observed/target: wording determines intent.
    public_q = {k: v for k, v in q.items() if k != "kind"}
    trend = ("For a trend, answer true/false; evidence is two [field,asset,time,value] rows. "
             'For a target trend also give ["mapping",field,"identity" or "inverse"].')
    if not include_query or evidence_coordinates:
        columns = "field,asset,time" if evidence_coordinates else "field,asset,time,value"
        trend = (f"For a trend answer true/false or null if insufficient. Give exactly two [{columns}] rows. "
                 'Use zero-based date indices for time. For a target trend also give exactly one '
                 '["mapping",field,"identity" or "inverse"] row. Give no mapping row for an observed trend.')
    guide = {
        "target": trend,
        "observed": trend,
        "unit": "Give stated unit; evidence [[\"unit\",field,unit]].",
        "paired": "Compare each aligned time in common units; evidence [[\"pairs\",[signs in time order]]], sign is -1/0/1 or null. Any missing pair blocks the count.",
        "expr": expression_guide(q.get("ast")),
    }[kind]
    trace_guide = trend_guide(r) if trend_trace else ""
    if trace_guide:
        guide += " " + trace_guide
    keys = ",".join(JSON_ORDERS[output_order])
    question = r["question"] + (" " + compact(public_q) if include_query else "") + "\n"
    yield (f"Return short JSON with {keys} (ok,insufficient,unsupported). "
           "Use null for unavailable values. " + guide + "\n"
           + ("" if question_last else question)
           + "Axes: " + compact(inp["axes"]) + "\nDates: " + compact(inp["dates"])
           + "\nAssets: " + compact(inp["assets"]) + "\n")
    for f in inp["fields"]:
        yield compact({k: f[k] for k in ("name", "kind", "unit", "definition", "norm")}) + "\n"
        for t, (row, masks) in enumerate(zip(f["values"], f["mask"], strict=True)):
            yield str(t) + ":"
            for a, (v, m) in enumerate(zip(row, masks, strict=True)):
                yield inp["assets"][a] + "="
                length = f["lengths"][t][a] if f["kind"] != "matrix" else None
                yield (v, m, length, f["norm"])
                yield ";"
            yield "\n"
    if question_last:
        yield question
    yield "JSON:"


def raw_cell(part):
    value, mask, length, _ = part
    return compact([value, mask] if length is None else [value, mask, length])


def serialize(r):
    return "".join(p if isinstance(p, str) else raw_cell(p) for p in prompt_parts(r))
