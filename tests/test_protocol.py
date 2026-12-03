import copy
from fractions import Fraction

import pytest

from tensor_semantics.dataset import matrix, records, tensor
from tensor_semantics.protocol import Unsupported, cell, execute, normalization, validate
from tensor_semantics.tasks import oracle
from tensor_semantics.tools import tool


def at(f, a="a", t=0):
    return {"op": "at", "field": f, "asset": a, "time": t}


def test_masks_zero_empty_and_ordered():
    rows = {r["condition"]: r for r in records("extension", {"train": 1}) if r["family"] == "vector"}
    inp = rows["base"]["input"]
    validate(inp)
    assert cell(inp, "f", "a", 0)[0] == 0
    assert cell(inp, "f", "a", 0)[-1] is None
    assert cell(inp, "f", "a", 1) == ()
    assert len(inp["fields"][0]["values"][1][0]) == 3
    assert inp["fields"][0]["norm"]["valid"] == 3
    assert rows["base"]["target"] == rows["elements"]["target"]
    assert rows["empty"]["target"]["status"] == "insufficient"
    assert rows["ordered"]["target"]["status"] == "unsupported"
    padded = copy.deepcopy(inp)
    padded["fields"][0]["values"][2][0][2] = 42
    with pytest.raises(AssertionError):
        validate(padded)


def test_expression_units_depth_rank_and_zero_divisor():
    inp = tensor([matrix([[2, 2, None], [5, 0, 3]], unit="USD"),
                  matrix([[50, None, 0], [100, 0, 0]], "g", unit="cent")],
                 assets=("a", "b", "c"), length=2)
    ast = {"op": "sub", "args": [at("f"), at("g")]}
    out = execute(inp, ast)
    assert (out.value, out.unit) == (Fraction(3, 2), "USD")
    assert execute(inp, {"op": "safe_div", "args": [at("f"), at("g")]}).value == 4
    assert execute(inp, {"op": "safe_div", "args": [ast, at("g")]}).value == 3
    assert execute(inp, {"op": "safe_div", "args": [ast, at("g", "c")]}).value is None
    with pytest.raises(Unsupported):
        execute(inp, {"op": "sub", "args": [ast, {"op": "safe_div", "args": [ast, at("g")]}]})
    rank = execute(inp, {"op": "cs_rank", "field": "f", "asset": "a", "time": 0})
    assert rank.value == Fraction(3, 2)
    with pytest.raises(Unsupported):
        execute(inp, {"op": "run", "command": "x"})
    with pytest.raises(Unsupported):
        execute(inp, dict(at("f"), private=1))


def test_windows_and_missing_visibility():
    inp = tensor([matrix([[None], [0], [6]], unit="USD")])
    ast = {"op": "ts_mean", "field": "f", "asset": "a", "start": 0, "stop": 3}
    assert execute(inp, ast).value == 3
    assert execute(inp, dict(ast, op="ts_delta")).value is None
    assert execute(inp, dict(ast, op="count_valid")).value == 2
    assert execute(inp, dict(ast, op="count_valid", start=3)).value == 0
    assert execute(inp, dict(ast, start=3)).value is None
    inp["fields"][0]["values"][0][0] = float("nan")
    inp["fields"][0]["norm"] = normalization(inp["fields"][0])
    assert execute(inp, ast).value == 3
    inp["fields"][0]["values"][0][0] = 999
    assert oracle(inp, {"kind": "expr", "ast": dict(ast, op="ts_delta")})["status"] == "insufficient"


def test_tools_discard_question_and_require_explicit_args():
    inp = tensor([matrix([[1], [2], [3]], unit="USD")])
    assert tool(inp, "raw", {"name": "f", "asset": "a", "time": 1}) == {"value": 2}
    assert tool(inp, "convert", {"value": 1, "source": "USD", "target": "cent"}) == {
        "value": 100, "unit": "cent"}
    with pytest.raises(ValueError):
        tool(inp, "oracle", {})
    with pytest.raises(ValueError):
        tool(inp, "execute", {"query": {"kind": "target"}})
    with pytest.raises(Unsupported):
        tool(inp, "convert", {"value": 1, "source": "USD", "target": "count"})
