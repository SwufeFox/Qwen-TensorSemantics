"""Stateless operations over the visible tensor. No question or oracle is passed in."""
from .protocol import cell, convert, execute, number


def tool(inp, name, args):
    if name == "raw":
        v = cell(inp, **args)
        return {"value": [number(x) for x in v] if isinstance(v, tuple) else number(v)}
    if name == "window_stat":
        if set(args) != {"op", "field", "asset", "start", "stop"} or args["op"] not in {
            "ts_mean", "ts_delta", "count_valid"
        }:
            raise ValueError("invalid window statistic")
        v = execute(inp, args)
        return {"value": number(v.value), "unit": v.unit}
    if name == "convert":
        return {"value": number(convert(**args)), "unit": args["target"]}
    if name == "execute":
        if set(args) != {"ast"}:
            raise ValueError("expected explicit AST")
        v = execute(inp, args["ast"])
        return {"value": number(v.value), "unit": v.unit}
    raise ValueError("unknown tool")


def tool_schemas():
    string = {"type": "string"}
    integer = {"type": "integer"}
    defs = {
        "raw": ("Read a visible field/asset/time coordinate.",
                {"name": string, "asset": string, "time": integer}),
        "window_stat": ("Compute ts_mean, ts_delta, or count_valid over a half-open window.",
                        {"op": string, "field": string, "asset": string, "start": integer, "stop": integer}),
        "convert": ("Convert a number to a compatible unit.",
                    {"value": {"type": "number"}, "source": string, "target": string}),
        "execute": ("Execute the provided bounded expression AST. No inferred question labels.",
                    {"ast": {"type": "object"}}),
    }
    return [{"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": props,
                                                            "required": list(props),
                                                            "additionalProperties": False}}}
            for name, (description, props) in defs.items()]
