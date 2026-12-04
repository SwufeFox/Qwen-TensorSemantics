"""Read scalar NumericEncoder slots from the audited Qwen B checkpoint on CPU."""

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

from tensor_semantics.dataset import CORE, compact, leakage_check, load_rows
from tensor_semantics.model import NumericEncoder
from tensor_semantics.protocol import normalization, visible
from tensor_semantics.qwen import MODEL_ID, REVISION
from tensor_semantics.train import dataset_rows

AUDIT = Path("records/qwen-tensor-ab/l4-bf16")
CHECKPOINT = Path("runs/qwen-tensor-ab-colab-l4-unbounded/recovered/runs/colab/pilot-B/checkpoint.pt")
RANDOM_SEEDS = (741, 742, 743)
PERMUTATION_SEED = 20261204
RIDGE = 0.0001
STRESS_FACTOR = 4
STRESS_OFFSET = 32
SPLITS = ("train", "dev", "stress")
TASKS = ("endpoint_direction", "relative_direction", "scalar_value", "visible_value")
DIRECTION_TASKS = set(TASKS[:2])
SELECTORS = {("observed", "quad_0_identity"), ("paired", "aligned"), ("delta", "base")}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value, *, pretty=True):
    path.write_text(json.dumps(value, indent=2 if pretty else None, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_inputs(data, audit, checkpoint):
    summary = read_json(audit / "summary.json")
    stage = summary["stages"]["pilot/dev"]["arms"]["B"]
    run = stage["run"]
    cfg = run["config"]
    require(run["base"] == cfg["base"] == MODEL_ID and run["revision"] == cfg["revision"] == REVISION,
            "L4 B run does not identify the pinned Qwen revision")
    require(run["variant"] == "B" and run["model_dtype"] == "bfloat16" and run["device"] == "cuda"
            and not cfg["qwen_nf4"] and cfg["profile"] == "core" and cfg["phase"] == "pilot"
            and run["step"] == cfg["steps"] == summary["scale"]["common_steps"] == 800
            and run["initial_step"] == 0 and run["eval_split"] == "dev" and cfg["group_limit"] is None,
            "L4 audit does not identify the frozen 800-step BF16 B pilot")
    audit_files = {name: sha256(audit / name)
                   for name in ("pilot-B/run.json", "pilot-B/steps.jsonl", "pilot-B/dev.predictions.jsonl")}
    require(all(digest == summary["archive_sha256"][name] for name, digest in audit_files.items())
            and read_json(audit / "pilot-B/run.json") == run, "L4 B records differ from the audit")
    manifest_path = data / "manifest.json"
    manifest_digest = sha256(manifest_path)
    require(manifest_digest == summary["source_data_manifest_sha256"] == run["manifest_sha256"],
            "core manifest differs from the L4 audit")
    checkpoint_digest = sha256(checkpoint)
    require(checkpoint_digest == stage["checkpoint_sha256"], "B checkpoint differs from the L4 audit")
    manifest = read_json(manifest_path)
    frozen = {split: dataset_rows(data, split) for split in ("train", "dev")}
    source_splits = {}
    for split, rows in frozen.items():
        ids = [row["id"] for row in rows]
        groups = sorted({row["group"] for row in rows})
        entry = manifest["splits"][split]
        require(len(set(ids)) == len(ids) == entry["rows"] and len(groups) == entry["groups"]
                and all(row["split"] == split for row in rows), f"invalid frozen {split} IDs")
        source_splits[split] = {"sha256": entry["sha256"], "rows": len(ids), "groups": groups, "ids": ids}
    separation = leakage_check(frozen["train"] + frozen["dev"])
    train_ids = [row["id"] for row in frozen["train"] if row["family"] in CORE]
    require(len(train_ids) == run["training_examples"], "wrong number of eligible L4 B training IDs")
    historical_steps = load_rows(audit / "pilot-B/steps.jsonl")
    rng = random.Random(cfg["seed"])
    require(len(historical_steps) == run["step"] and all(
        row["step"] == step and row["sample_ids"] == rng.choices(train_ids, k=cfg["batch"])
        for step, row in enumerate(historical_steps, 1)), "L4 B sampled training IDs or order differ")
    historical_dev = load_rows(audit / "pilot-B/dev.predictions.jsonl")
    require([p["id"] for p in historical_dev] == source_splits["dev"]["ids"]
            and len(historical_dev) == run["n_eval"] == summary["scale"]["dev_rows"],
            "L4 B evaluated dev IDs or order differ")
    provenance = {"audit": str(audit / "summary.json"), "audit_files_sha256": audit_files,
                  "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_digest,
                  "base": MODEL_ID, "revision": REVISION, "step": run["step"],
                  "embedding_dtype": run["model_dtype"], "data_manifest_sha256": manifest_digest,
                  "verified_training_steps": len(historical_steps),
                  "verified_training_draws": len(historical_steps) * cfg["batch"],
                  "verified_distinct_training_draw_ids": len({i for r in historical_steps for i in r["sample_ids"]}),
                  "verified_dev_prediction_ids": len(historical_dev)}
    return run, frozen, provenance, {"sources": source_splits, "leakage_check": separation}


def load_numeric(checkpoint, run, provenance):
    # Map the checkpoint lazily and touch storage only for the eight numeric tensors.
    payload = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    cfg = {k: v for k, v in run["config"].items() if k not in {"steps", "max_seconds", "eval_group_limit"}}
    expected_key = {"config": cfg, "variant": "B", "base": MODEL_ID, "revision": REVISION,
                    "data_manifest": provenance["data_manifest_sha256"]}
    require(payload["step"] == run["step"] and payload["run_key"] == expected_key,
            "checkpoint run key differs from the L4 B run")
    prefix = "numeric."
    weights = {k.removeprefix(prefix): v for k, v in payload["weights"].items() if k.startswith(prefix)}
    hidden = weights["project.2.bias"].numel()
    require(all(v.dtype == torch.float32 for v in weights.values())
            and sum(v.numel() for v in weights.values()) == run["extra_numeric"],
            "archived NumericEncoder width, dtype, or parameter count differs")
    encoder = NumericEncoder(hidden).eval().requires_grad_(False)
    encoder.load_state_dict(weights, strict=True)
    provenance.update(numeric_width=hidden, numeric_parameters=run["extra_numeric"],
                      numeric_parameter_dtype="float32", numeric_tensors=sorted(weights))
    return encoder


@dataclass(frozen=True)
class Slot:
    value: int | float | None
    mask: bool
    offset: float
    scale: float
    valid: int

    @classmethod
    def from_field(cls, field, t, asset):
        n = field["norm"]
        return cls(field["values"][t][asset], field["mask"][t][asset], n["offset"], n["scale"], n["valid"])

    def encoder_input(self):
        return (self.value, self.mask, None, {"offset": self.offset, "scale": self.scale, "valid": self.valid})

    def metadata(self):
        return (self.offset, self.scale, self.valid)


@dataclass(frozen=True)
class ProbeRow:
    id: str
    group: str
    source_id: str
    label: int | float
    slots: tuple[Slot, ...]
    coordinates: tuple[tuple, ...]
    pair_id: str | None = None
    stratum: str | None = None


def stress_fields(row):
    fields = []
    for original in row["input"]["fields"]:
        values = [[STRESS_FACTOR * v + STRESS_OFFSET if visible(v, m) else None
                   for v, m in zip(vs, ms, strict=True)]
                  for vs, ms in zip(original["values"], original["mask"], strict=True)]
        field = dict(original, values=values)
        fields.append(dict(field, norm=normalization(field)))
    return fields


def probe_rows(source, *, stress=False):
    panels = {task: [] for task in TASKS}
    reverse = {r["group"]: r for r in source
               if (r["family"], r["condition"]) == ("observed", "quad_1_identity")}
    tied_relative = 0
    for r in source:
        kind = r["family"], r["condition"]
        if kind not in SELECTORS and kind != ("joint", "masked"):
            continue
        fields = stress_fields(r) if stress else r["input"]["fields"]
        assets = r["input"]["assets"]
        for f_index, f in enumerate(fields):
            require(f["kind"] == "matrix", "probe panels require scalar matrix slots")
            name = f["name"]
            times = len(f["values"])
            if kind == ("joint", "masked"):
                a = assets.index(r["query"]["asset"])
                missing, present = (Slot.from_field(f, t, a) for t in (0, 1))
                require(not missing.mask and present.mask, "unexpected natural missing pair")
                pair_id = f"{r['id']}/{name}/natural"
                for t, slot in enumerate((missing, present)):
                    panels["visible_value"].append(ProbeRow(
                        f"{pair_id}/{t}", r["group"], r["id"], int(slot.mask), (slot,),
                        ((name, t, assets[a]),), pair_id, "natural_mask"))
                continue
            for t in range(times):
                for a, asset in enumerate(assets):
                    slot = Slot.from_field(f, t, a)
                    require(visible(slot.value, slot.mask), "visible scalar reference is missing")
                    coord = ((name, t, asset),)
                    cell_id = f"{r['id']}/{name}/{t}/{asset}"
                    panels["scalar_value"].append(ProbeRow(cell_id, r["group"], r["id"], slot.value, (slot,), coord))
                    if r["input"]["fields"][f_index]["values"][t][a] == 0:
                        missing = Slot(None, False, *slot.metadata())
                        for label, candidate in enumerate((missing, slot)):
                            panels["visible_value"].append(ProbeRow(
                                f"{cell_id}/visibility/{label}", r["group"], r["id"], label, (candidate,), coord,
                                cell_id, "fixed_metadata_zero_source"))
            if kind == ("observed", "quad_0_identity"):
                other = reverse[r["group"]]
                reversed_field = stress_fields(other)[0] if stress else other["input"]["fields"][0]
                require(all(f[k] == reversed_field[k] for k in ("name", "kind", "unit", "definition", "norm"))
                        and f["values"][::-1] == reversed_field["values"] and f["mask"][::-1] == reversed_field["mask"]
                        and r["query"] == other["query"] and r["question"] == other["question"]
                        and all(r["input"][k] == other["input"][k] for k in ("assets", "dates", "axes")),
                        "observed queries are not exact reversals")
                slots = (Slot.from_field(f, 0, 0), Slot.from_field(f, times - 1, 0))
                coordinates = ((name, 0, assets[0]), (name, times - 1, assets[0]))
                add_direction(panels["endpoint_direction"], r, other, r["id"], slots, coordinates,
                              same_coordinates=True)
            elif kind == ("paired", "aligned"):
                for t in range(times):
                    slots = tuple(Slot.from_field(f, t, ai) for ai in range(len(assets)))
                    if slots[0].value == slots[1].value:
                        tied_relative += 1
                        continue
                    coords = tuple((name, t, asset) for asset in assets)
                    add_direction(panels["relative_direction"], r, r, f"{r['id']}/{name}/{t}", slots, coords)
    return panels, tied_relative


def add_direction(panel, forward, reverse, pair_id, slots, coords, *, same_coordinates=False):
    left, right = slots
    require(left.value != right.value and left.metadata() == right.metadata(),
            "direction pair has a tie or differing metadata")
    label = int(right.value > left.value)
    if same_coordinates:
        require(forward["target"]["answer"] == bool(label) and reverse["target"]["answer"] != bool(label),
                "frozen observed label differs from visible endpoint sign")
    panel.extend((ProbeRow(f"{pair_id}/forward", forward["group"], forward["id"], label, slots, coords, pair_id),
                  ProbeRow(f"{pair_id}/reverse", reverse["group"], reverse["id"], 1 - label, slots[::-1],
                           coords if same_coordinates else coords[::-1], pair_id)))


def verify_panels(panels, split_manifest):
    for split in SPLITS:
        source = split_manifest["sources"]["dev" if split == "stress" else split]
        source_ids, source_groups = set(source["ids"]), set(source["groups"])
        for task, rows in panels[split].items():
            require(len({r.id for r in rows}) == len(rows) and {r.group for r in rows} == source_groups
                    and all(r.source_id in source_ids for r in rows), f"{split}/{task}: invalid panel IDs")
            if task != "scalar_value":
                pairs = defaultdict(list)
                for r in rows:
                    pairs[r.pair_id].append(r)
                for pair in pairs.values():
                    require(len(pair) == 2, "classification pair is incomplete")
                    a, b = pair
                    require(a.group == b.group and {a.label, b.label} == {0, 1}, "unbalanced classification pair")
                    if task in DIRECTION_TASKS:
                        require(a.slots == b.slots[::-1], "direction slots are not an exact reversal")
                    else:
                        require(a.slots[0].metadata() == b.slots[0].metadata(), "missing pair leaks metadata")
    for task in TASKS:
        for a, b in zip(panels["dev"][task], panels["stress"][task], strict=True):
            require((a.id, a.group, a.source_id, a.coordinates, a.pair_id, a.stratum) ==
                    (b.id, b.group, b.source_id, b.coordinates, b.pair_id, b.stratum), "stress IDs differ from dev")
            label = STRESS_FACTOR * a.label + STRESS_OFFSET if task == "scalar_value" else a.label
            require(b.label == label, "stress labels differ from design")
            for original, shifted in zip(a.slots, b.slots, strict=True):
                value = None if original.value is None else STRESS_FACTOR * original.value + STRESS_OFFSET
                require(shifted.value == value and shifted.mask == original.mask
                        and shifted.valid == original.valid, "stress changed a mask or used a value outside dev")
    train_values = [r.label for r in panels["train"]["scalar_value"]]
    shift_values = [r.label for r in panels["stress"]["scalar_value"]]
    require(max(train_values) < min(shift_values), "stress magnitudes overlap probe training")


@torch.inference_mode()
def encode(encoder, slots):
    inputs = [slot.encoder_input() for slot in slots]
    # Model.inputs casts the FP32 NumericEncoder output into the BF16 embedding stream.
    return torch.cat([encoder(inputs[i:i + 1024]).to(torch.bfloat16).to(torch.float64)
                      for i in range(0, len(inputs), 1024)])


def design(task, slot_features, indices):
    first = slot_features[indices[:, 0]]
    return slot_features[indices[:, 1]] - first if task in DIRECTION_TASKS else first


def targets(rows, task):
    labels = torch.tensor([r.label for r in rows], dtype=torch.float64)
    return labels if task == "scalar_value" else labels.mul(2).sub(1)


def shuffled_train_targets(rows, y, task, rng):
    if task == "scalar_value":
        return y[rng.sample(range(len(rows)), len(rows))]
    flips = {p: rng.choice((-1, 1)) for p in dict.fromkeys(r.pair_id for r in rows)}
    return y * torch.tensor([flips[r.pair_id] for r in rows], dtype=y.dtype)


def fit_ridge(x, y):
    # Center both arrays and rescale feature rows to unit mean squared L2 norm.
    # The same Cholesky factor fits the real and permuted targets for trained B.
    center = x.mean(dim=0)
    target_mean = y.mean(dim=0)
    centered = x - center
    scale = math.sqrt(centered.square().sum().item() / len(x)) or 1.0
    a = centered / scale
    b = y - target_mean
    penalty = RIDGE * len(x)
    if len(x) < x.shape[1]:
        gram = a @ a.T
        gram.diagonal().add_(penalty)
        coef = a.T @ torch.cholesky_solve(b, torch.linalg.cholesky(gram))
    else:
        gram = a.T @ a
        gram.diagonal().add_(penalty)
        coef = torch.cholesky_solve(a.T @ b, torch.linalg.cholesky(gram))
    coef /= scale
    return coef, target_mean - center @ coef


def fit_predict(panels, encoders):
    slots = dict.fromkeys(slot for split in SPLITS for rows in panels[split].values()
                          for r in rows for slot in r.slots)
    slot_ids = {slot: i for i, slot in enumerate(slots)}
    indices = {split: {task: torch.tensor([[slot_ids[slot] for slot in r.slots] for r in rows])
                       for task, rows in panels[split].items()} for split in SPLITS}
    feature_sets = dict(encoders)
    feature_sets["metadata_only"] = None
    predictions = {split: {task: {} for task in TASKS} for split in SPLITS}
    heads = {}
    for name, encoder in feature_sets.items():
        features = (encode(encoder, list(slots)) if encoder is not None else
                    torch.tensor([slot.metadata()[:2] for slot in slots], dtype=torch.float64))
        for task in TASKS:
            rows = panels["train"][task]
            y = targets(rows, task)
            columns = [y]
            names = [name]
            if name == "trained_b_bf16":
                columns.append(shuffled_train_targets(rows, y, task, random.Random(PERMUTATION_SEED)))
                names.append("trained_b_bf16_permuted_labels")
            coefs, intercepts = fit_ridge(design(task, features, indices["train"][task]), torch.stack(columns, dim=1))
            for i, n in enumerate(names):
                heads.setdefault(n, {})[task] = {"intercept": intercepts[i].item(), "coefficients": coefs[:, i].tolist()}
            for split in SPLITS:
                scores = design(task, features, indices[split][task]) @ coefs + intercepts
                for i, n in enumerate(names):
                    predictions[split][task][n] = scores[:, i].tolist()
    for split in SPLITS:
        for task, rows in panels[split].items():
            if task in DIRECTION_TASKS:
                raw = [r.slots[1].value - r.slots[0].value for r in rows]
            elif task == "scalar_value":
                raw = [r.slots[0].value for r in rows]
            else:
                raw = [1 if visible(r.slots[0].value, r.slots[0].mask) else -1 for r in rows]
            predictions[split][task]["raw_visible_reference"] = raw
    return predictions, heads


def metrics(task, rows, scores):
    labels = [r.label for r in rows]
    if task == "scalar_value":
        errors = [p - y for p, y in zip(scores, labels, strict=True)]
        square_error = sum(e * e for e in errors)
        mean_y = sum(labels) / len(labels)
        return {"n": len(rows), "mae": sum(map(abs, errors)) / len(rows), "rmse": math.sqrt(square_error / len(rows)),
                "bias": sum(errors) / len(rows), "rounded_exact": sum(round(p) == y for p, y in zip(scores, labels)) / len(rows),
                "r2": 1 - square_error / sum((y - mean_y) ** 2 for y in labels)}
    pairs = defaultdict(list)
    correct = []
    for r, score in zip(rows, scores, strict=True):
        good = (score > 0) == bool(r.label)
        correct.append(good)
        pairs[r.pair_id].append(good)
    return {"n": len(rows), "correct": sum(correct), "accuracy": sum(correct) / len(rows),
            "ties": sum(s == 0 for s in scores), "pairs": len(pairs),
            "both_correct_pairs": sum(map(all, pairs.values())),
            "both_correct_pair_rate": sum(map(all, pairs.values())) / len(pairs)}


def write_predictions(path, panels, predictions):
    summaries = {}
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for split in SPLITS:
            summaries[split] = {}
            for task, rows in panels[split].items():
                results = predictions[split][task]
                strata = sorted({r.stratum for r in rows if r.stratum is not None})
                scores = {}
                for name, scored in results.items():
                    stats = metrics(task, rows, scored)
                    if strata:
                        stats["by_stratum"] = {
                            stratum: metrics(task, [r for r in rows if r.stratum == stratum],
                                            [s for r, s in zip(rows, scored) if r.stratum == stratum])
                            for stratum in strata}
                    scores[name] = stats
                summaries[split][task] = scores
                for i, r in enumerate(rows):
                    item = {"split": split, "task": task, "id": r.id, "group": r.group, "source_id": r.source_id,
                            "pair_id": r.pair_id, "stratum": r.stratum, "coordinates": r.coordinates,
                            "slots": [[s.value, s.mask, s.offset, s.scale, s.valid] for s in r.slots],
                            "label": r.label, "scores": {name: result[i] for name, result in results.items()}}
                    out.write(compact(item) + "\n")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/core"))
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, required=True, help="new directory for numeric probe artifacts")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    if args.threads < 1:
        parser.error("--threads must be positive")
    start = time.perf_counter()
    torch.set_num_threads(args.threads)
    run, frozen, provenance, split_manifest = verify_inputs(args.data, args.audit, args.checkpoint)
    trained = load_numeric(args.checkpoint, run, provenance)
    panels, ties = {}, {}
    for split in SPLITS:
        source = frozen["dev" if split == "stress" else split]
        panels[split], ties[split] = probe_rows(source, stress=split == "stress")
    verify_panels(panels, split_manifest)
    split_manifest["panels"] = {
        split: {task: {"n": len(rows), "groups": len({r.group for r in rows}),
                       "sha256_of_ordered_probe_ids_newline_delimited": hashlib.sha256(
                           ("\n".join(r.id for r in rows) + "\n").encode()).hexdigest()}
                for task, rows in tasks.items()} for split, tasks in panels.items()}
    encoders = {"trained_b_bf16": trained}
    for seed in RANDOM_SEEDS:
        torch.random.default_generator.manual_seed(seed)
        encoders[f"random_{seed}_bf16"] = NumericEncoder(provenance["numeric_width"]).eval().requires_grad_(False)
    predictions, heads = fit_predict(panels, encoders)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "split-manifest.json", split_manifest)
    write_json(args.out / "heads.json", heads, pretty=False)
    metrics_by_split = write_predictions(args.out / "predictions.jsonl", panels, predictions)
    ranges = {split: [min(r.label for r in tasks["scalar_value"]), max(r.label for r in tasks["scalar_value"])]
              for split, tasks in panels.items()}
    method = {
        "interface": "Scalar NumericEncoder in FP32, cast to BF16 before readout as in Model.inputs. No tokenizer or backbone instantiated.",
        "readout": "Linear ridge least squares with intercept, CPU FP64. Center X and y on train, scale centered X by train RMS row L2 norm, then minimize mean squared error plus ridge times squared scaled-space coefficients. Store coefficients and intercepts in original feature coordinates.",
        "ridge": RIDGE, "classification_labels": "Fit to -1/+1. Score > 0 predicts label 1. Zero scores count as ties.",
        "direction_features": "Right-minus-left embeddings. Endpoint pairs are frozen identity observed forward/reverse. Relative pairs compare assets a and b in the same field/day of paired/aligned rows, then swap the order under the same field metadata. Ties are excluded.",
        "relative_ties_excluded_pairs": ties,
        "scalar_panel": "All visible cells from one forward observed identity row, paired aligned row, and base delta row per group. Labels are raw visible values.",
        "visibility_panel": "Natural masked time 0 and visible time 1 from the same field plus matched zero/missing counterfactuals for every scalar-panel zero. The counterfactual retains the field normalization as an isolated slot intervention. Stress translates the source zero into a nonzero value.",
        "metadata_only_features": ["offset", "scale"],
        "random_initialization_seeds": RANDOM_SEEDS,
        "permutation": {"seed": PERMUTATION_SEED, "scalar": "shuffle train labels across rows",
                        "classification": "randomly flip both labels within each train pair, preserving pair balance"},
        "stress": {"source": "dev", "factor": STRESS_FACTOR, "offset": STRESS_OFFSET,
                   "normalization": "Recompute each transformed source field normalization with original masks."},
        "scalar_raw_value_ranges": ranges,
        "prediction_slot_columns": ["value", "mask", "offset", "scale", "valid"],
        "raw_reference": "Arithmetic on visible slots with no fitted head. Scalar returns the value, direction returns right minus left, and visibility uses the observed value/mask.",
        "scope": "Train/dev scenario-disjoint readouts and an affine-shifted copy of dev. Only scalar matrices. Probe performance measures linear accessibility at the embedding input; it provides no evidence about downstream use.",
    }
    elapsed = time.perf_counter() - start
    report = {"provenance": provenance, "method": method, "metrics": metrics_by_split,
              "runtime": {"device": "cpu", "torch": str(torch.__version__), "threads": args.threads, "seconds": elapsed}}
    write_json(args.out / "summary.json", report)
    print(compact({"summary": str(args.out / "summary.json"), "runtime_seconds": elapsed,
                   "checkpoint_sha256": provenance["checkpoint_sha256"],
                   "verified_dev_prediction_ids": provenance["verified_dev_prediction_ids"]}))


if __name__ == "__main__":
    main()
