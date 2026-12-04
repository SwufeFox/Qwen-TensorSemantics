"""Evaluate synthetic-trained B value heads on a fixed public Treasury yield panel."""
import argparse
import csv
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from shutil import copyfile

import torch

from qwen_numeric_probe import (AUDIT, CHECKPOINT, RANDOM_SEEDS, Slot, encode, fit_ridge, load_numeric,
                                probe_rows, read_json, sha256, verify_inputs, write_json)
from tensor_semantics.dataset import compact, matrix, tensor
from tensor_semantics.model import NumericEncoder
from tensor_semantics.protocol import execute, number, validate
from tensor_semantics.scoring import equal

SERIES = ("DGS2", "DGS5", "DGS10")
FIRST = date(2024, 1, 1)
WEEKS = 26
SOURCE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2%2CDGS5%2CDGS10&cosd=2024-01-01&coed=2024-06-28"
FIELD = "constant_maturity_yield"
HEADS = Path("records/qwen-bottleneck/value-heads")


def weekly_inputs(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    days = [(FIRST + timedelta(weeks=week, days=day)).isoformat() for week in range(WEEKS) for day in range(5)]
    if [row["observation_date"] for row in rows] != days:
        raise ValueError("expected the fixed 26-week FRED date panel, including blank weekdays")
    for start in range(0, len(days), 5):
        values = [[None if row[key] in {"", "."} else float(row[key]) / 100 for key in SERIES]
                  for row in rows[start:start + 5]]
        field = matrix(values, name=FIELD)
        field["definition"] = "Annualized US Treasury constant-maturity yield, as a fraction, quoted on an investment basis."
        inp = tensor([field], assets=SERIES, length=len(values))
        inp["dates"] = days[start:start + 5]
        inp["axes"][1] = "Treasury constant-maturity series (2, 5 or 10 years)"
        validate(inp)
        yield inp


def normalize_slot(slot):
    return replace(slot, value=(slot.value - slot.offset) / slot.scale, offset=0.0, scale=1.0)


def fit_random_heads(train, width):
    rows = probe_rows(train)[0]["scalar_value"]
    normalized = [normalize_slot(row.slots[0]) for row in rows]
    targets = torch.tensor([[slot.value] for slot in normalized], dtype=torch.float64)
    heads = {}
    for seed in RANDOM_SEEDS:
        torch.manual_seed(seed)
        encoder = NumericEncoder(width).eval().requires_grad_(False)
        weights, bias = fit_ridge(encode(encoder, normalized), targets)
        heads[f"random_{seed}_normalized"] = encoder, weights.flatten(), bias.item()
    return heads


def value_estimates(inp, encoder, weights, controls):
    field = inp["fields"][0]
    positions = [(t, a) for t, masks in enumerate(field["mask"]) for a, visible in enumerate(masks) if visible]
    slots = [Slot.from_field(field, t, a) for t, a in positions]
    norm = field["norm"]
    offset, scale = norm["offset"], norm["scale"]
    normalized = [normalize_slot(slot) for slot in slots]
    raw, standard = (encode(encoder, slots) @ weights["raw_slot_coefficients"].T + weights["raw_slot_bias"]).T
    canonical = encode(encoder, normalized) @ weights["normalized_slot_coefficients"] + weights["normalized_slot_bias"]
    estimates = {"raw_from_raw_slots": raw, "normalized_from_raw_slots": offset + scale * standard,
                 "normalized_from_normalized_slots": offset + scale * canonical, "field_midpoint": [offset] * len(slots)}
    for name, (control, coefficients, bias) in controls.items():
        estimates[name] = offset + scale * (encode(control, normalized) @ coefficients + bias)
    for name, predictions in estimates.items():
        values = [[None] * len(inp["assets"]) for _ in inp["dates"]]
        for (t, a), prediction in zip(positions, predictions, strict=True):
            values[t][a] = float(prediction)
        yield name, {**inp, "fields": [{**matrix(values, name=FIELD), "definition": field["definition"]}]}


def questions(inp):
    for asset in inp["assets"]:
        for t in range(len(inp["dates"])):
            for op in ("at", "cs_rank"):
                yield {"op": op, "field": FIELD, "asset": asset, "time": t}
        yield {"op": "ts_delta", "field": FIELD, "asset": asset, "start": 0, "stop": len(inp["dates"])}


def summarize(cases):
    by_op = {op: [r for r in cases if r["ast"]["op"] == op and r["expected"] is not None]
             for op in ("at", "cs_rank", "ts_delta")}
    metrics = {}
    for name in cases[0]["predictions"]:
        scores = {op: {"exact": sum(equal(r["predictions"][name], r["expected"]) for r in rows), "n": len(rows)}
                  for op, rows in by_op.items()}
        for op in ("at", "ts_delta"):
            scores[op]["mae_basis_points"] = 10000 * sum(abs(r["predictions"][name] - r["expected"])
                                                        for r in by_op[op]) / len(by_op[op])
        deltas = [r for r in by_op["ts_delta"] if r["expected"] != 0]
        scores["nonzero_delta_direction"] = {"correct": sum(r["predictions"][name] * r["expected"] > 0 for r in deltas),
                                            "n": len(deltas)}
        metrics[name] = scores
    return metrics


def transfer(source, data, checkpoint, out):
    torch.set_num_threads(4)
    run, frozen, provenance, _ = verify_inputs(data, AUDIT, checkpoint)
    recorded = read_json(HEADS / "summary.json")
    path = HEADS / "heads.json"
    if (sha256(path) != recorded["sha256"][path.name]
            or recorded["checkpoint_sha256"] != provenance["checkpoint_sha256"]
            or recorded["data_manifest_sha256"] != provenance["data_manifest_sha256"]):
        raise ValueError("saved value heads differ from the frozen synthetic run")
    weights = {name: torch.tensor(value, dtype=torch.float64) for name, value in read_json(path).items()}
    encoder = load_numeric(checkpoint, run, provenance)
    controls = fit_random_heads(frozen["train"], provenance["numeric_width"])
    windows = list(weekly_inputs(source))
    cases = []
    for inp in windows:
        estimates = dict(value_estimates(inp, encoder, weights, controls))
        for ast in questions(inp):
            expected = number(execute(inp, ast).value)
            predictions = {name: number(execute(view, ast).value) for name, view in estimates.items()}
            assert all((value is None) == (expected is None) for value in predictions.values())
            cases.append({"week": inp["dates"][0], "ast": ast, "expected": expected, "predictions": predictions})
    metrics = summarize(cases)
    out.mkdir(parents=True)
    copyfile(source, out / "yields.csv")
    for name, rows in (("windows", windows), ("predictions", cases)):
        (out / f"{name}.jsonl").write_bytes("".join(compact(row) + "\n" for row in rows).encode())
    missing = {op: sum(r["ast"]["op"] == op and r["expected"] is None for r in cases)
               for op in ("at", "cs_rank", "ts_delta")}
    write_json(out / "summary.json", {"source": SOURCE, "series": SERIES, "weeks": len(windows),
               "checkpoint_sha256": provenance["checkpoint_sha256"], "heads_sha256": sha256(path),
               "random_encoder_seeds": RANDOM_SEEDS,
               "method": "Frozen synthetic value heads; FRED percent to fractions; calendar gaps unfilled. "
                         "Controls fit equivalent normalized heads with seeded random encoders on the same synthetic rows. "
                         "The existing AST executor receives reconstructed scalars. Null targets are counted separately.",
               "missing": missing, "metrics": metrics,
               "sha256": {name: sha256(out / name) for name in ("yields.csv", "windows.jsonl", "predictions.jsonl")}})
    print(compact(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/core"))
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    transfer(args.source, args.data, args.checkpoint, args.out)
