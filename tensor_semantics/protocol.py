"""Visible-input protocol and bounded expression evaluator."""
import math
from dataclasses import dataclass
from fractions import Fraction


class Unsupported(ValueError):
    pass


class Insufficient(ValueError):
    pass


# Exact conversion and arithmetic before rounding JSON values.
UNITS = {"1": ("ratio", 1), "USD": ("money", 100), "cent": ("money", 1),
         "count": ("count", 1)}


def convert(value, source, target):
    dim, scale = UNITS[source]
    other_dim, other_scale = UNITS[target]
    if dim != other_dim:
        raise Unsupported("incompatible units")
    return Fraction(value) * scale / other_scale


def number(value):
    if value is None or isinstance(value, bool):
        return value
    return int(value) if value == int(value) else round(float(value), 8)


def visible(value, mask):
    return mask and type(value) in (int, float) and math.isfinite(value)


def panel_axis_labels(obj):
    """Return the physical row and column coordinates of a two-dimensional panel."""
    if 'dates' in obj or 'assets' in obj:
        return obj['dates'], obj['assets']
    axes = obj['axes']
    if len(axes) != 2 or any(not isinstance(a, dict) or not isinstance(a.get('name'), str)
                             or not a['name'] or a.get('type') not in ('nominal', 'ordinal', 'temporal', 'quantitative')
                             or not isinstance(a.get('labels'), (tuple, list)) for a in axes):
        raise ValueError('expected two named axes with types and coordinate labels')
    return axes[0]['labels'], axes[1]['labels']


def field(inp, name):
    try:
        return next(f for f in inp["fields"] if f["name"] == name)
    except StopIteration as exc:
        raise Unsupported("unknown field") from exc


def cell(inp, name, asset, time):
    f = field(inp, name)
    try:
        ai = inp["assets"].index(asset)
        if type(time) is not int or not 0 <= time < len(inp["dates"]):
            raise IndexError
        value, mask = f["values"][time][ai], f["mask"][time][ai]
    except (IndexError, ValueError) as exc:
        raise Unsupported("invalid coordinate") from exc
    if f["kind"] == "matrix":
        return Fraction(str(value)) if visible(value, mask) else None
    if f["kind"] != "set":
        raise Unsupported("ordered elements")
    length = f["lengths"][time][ai]
    return tuple(Fraction(str(v)) if visible(v, m) else None
                 for v, m in zip(value[:length], mask[:length], strict=True))


def normalization(f):
    pairs = ((v, m) for row, masks in zip(f["values"], f["mask"], strict=True)
             for v, m in zip(row, masks, strict=True))
    if f["kind"] != "matrix":
        pairs = ((v, m) for values, masks in pairs for v, m in zip(values, masks, strict=True))
    values = [v for v, m in pairs if visible(v, m)]
    offset = (min(values) + max(values)) / 2 if values else 0
    scale = (max(values) - min(values)) / 2 if values else 1
    return {"offset": offset, "scale": scale or 1, "valid": len(values)}


def validate(inp):
    times, assets = inp["dates"], inp["assets"]
    assert 1 <= len(times) <= 8 and sorted(set(times)) == times
    assert 1 <= len(assets) <= 4 and len(set(assets)) == len(assets)
    assert 1 <= len(inp["fields"]) <= 2
    assert len({f["name"] for f in inp["fields"]}) == len(inp["fields"])
    for f in inp["fields"]:
        assert f["unit"] in UNITS and f["kind"] in {"matrix", "set", "ordered"}
        assert len(f["values"]) == len(f["mask"]) == len(times)
        assert f["norm"] == normalization(f)
        for t, (row, masks) in enumerate(zip(f["values"], f["mask"], strict=True)):
            assert len(row) == len(masks) == len(assets)
            for a, (v, m) in enumerate(zip(row, masks, strict=True)):
                if f["kind"] == "matrix":
                    assert type(m) is bool and (visible(v, m) if m else v is None)
                    continue
                length = f["lengths"][t][a]
                assert type(length) is int and 0 <= length <= len(v) == len(m)
                assert all(type(bit) is bool and (visible(x, bit) if bit else x is None)
                           and (i < length or not bit)
                           for i, (x, bit) in enumerate(zip(v, m, strict=True)))


@dataclass
class Value:
    value: Fraction | tuple | None
    unit: str


def window(inp, start, stop):
    """Half-open window. Empty windows are valid."""
    if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= len(inp["dates"]):
        raise Unsupported("invalid window")
    return range(start, stop)


KEYS = {
    "at": {"field", "asset", "time"},
    "sub": {"args"}, "safe_div": {"args"},
    "ts_delta": {"field", "asset", "start", "stop"},
    "ts_mean": {"field", "asset", "start", "stop"},
    "count_valid": {"field", "asset", "start", "stop"},
    "cs_rank": {"field", "asset", "time"},
    "vec_mean": {"field", "asset", "time"},
}


def execute(inp, ast, depth=0):
    if not isinstance(ast, dict) or not isinstance(ast.get("op"), str):
        raise Unsupported("malformed AST")
    op = ast["op"]
    if op not in KEYS or set(ast) != KEYS[op] | {"op"}:
        raise Unsupported("operator or arguments")
    if depth > 2 or (depth == 2 and op != "at"):
        raise Unsupported("expression depth")
    if op in ("sub", "safe_div"):
        args = ast["args"]
        if not isinstance(args, list) or len(args) != 2:
            raise Unsupported("binary arity")
        left, right = (execute(inp, x, depth + 1) for x in args)
        convert(0, right.unit, left.unit)
        if any(isinstance(v.value, tuple) for v in (left, right)):
            raise Unsupported("scalar operands")
        unit = left.unit if op == "sub" else "1"
        if left.value is None or right.value is None:
            return Value(None, unit)
        rhs = convert(right.value, right.unit, left.unit)
        if op == "sub":
            return Value(left.value - rhs, unit)
        return Value(left.value / rhs if rhs else None, unit)

    name, asset = ast["field"], ast["asset"]
    f = field(inp, name)
    if f["kind"] == "ordered":
        raise Unsupported("ordered elements")
    unit = f["unit"]
    if op == "at":
        value = cell(inp, name, asset, ast["time"])
        if isinstance(value, tuple):
            raise Unsupported("scalar at")
        return Value(value, unit)
    if op == "vec_mean":
        value = cell(inp, name, asset, ast["time"])
        if not isinstance(value, tuple):
            raise Unsupported("set required")
        good = [v for v in value if v is not None]
        return Value(sum(good) / len(good) if good else None, unit)

    if op == "cs_rank":
        target = cell(inp, name, asset, ast["time"])
        if f["kind"] != "matrix":
            raise Unsupported("matrix required")
        peers = [cell(inp, name, a, ast["time"]) for a in inp["assets"]]
        peers = [v for v in peers if v is not None]
        rank = None if target is None else (
            1 + sum(v < target for v in peers) + Fraction(peers.count(target) - 1, 2))
        return Value(rank, "1")

    if f["kind"] != "matrix":
        raise Unsupported("matrix required")
    values = [cell(inp, name, asset, t) for t in window(inp, ast["start"], ast["stop"])]
    good = [v for v in values if v is not None]
    if op == "count_valid":
        return Value(Fraction(len(good)), "count")
    if op == "ts_mean":
        return Value(sum(good) / len(good) if good else None, unit)
    return Value(values[-1] - values[0] if len(values) >= 2 and
                 values[0] is not None and values[-1] is not None else None, unit)
