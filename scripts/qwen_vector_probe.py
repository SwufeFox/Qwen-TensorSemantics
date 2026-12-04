"""Test whether the frozen numeric slots expose within-Vector dispersion."""
import argparse
import hashlib
import random
import time
from pathlib import Path
from statistics import mean, pvariance

import torch

from qwen_numeric_probe import AUDIT, CHECKPOINT, RANDOM_SEEDS, RIDGE, fit_ridge, load_numeric, verify_inputs, write_json
from tensor_semantics.dataset import compact, tensor
from tensor_semantics.model import NumericEncoder
from tensor_semantics.protocol import cell, normalization, validate

SEED = 20261204
PANELS = ("train", "dev", "affine_shift", "equal_extrema")
PERMUTATIONS = 8


def make_slot(values, anchor, dates):
    width = len(values) + 2
    series = [values + [None, None], anchor + [None] * (width - len(anchor))]
    field = {"name": "f", "kind": "set", "unit": "USD", "mapping": "identity",
             "definition": "Unordered institutional estimates.", "values": [[row] for row in series],
             "lengths": [[len(values) + 1], [len(anchor)]],
             "mask": [[[value is not None for value in row]] for row in series]}
    field["norm"] = normalization(field)
    visible = tensor([field], length=2)
    visible["dates"] = dates
    validate(visible)
    elements = [value for value in cell(visible, "f", "a", 0) if value is not None]
    slot = (series[0], field["mask"][0][0], field["lengths"][0][0], field["norm"])
    return slot, elements


def make_pairs(rows, panel):
    pairs = []
    for row in rows:
        if (row["family"], row["condition"]) != ("observed", "quad_0_identity"):
            continue
        center = row["input"]["fields"][0]["values"][0][0]
        number = int(row["group"].rsplit("-", 1)[1])
        rng = random.Random(SEED + number + (0 if panel == "train" else 1000))
        near = rng.randint(1, 4)
        far = near + rng.randint(1, 4)
        boundary = far + rng.randint(2, 6)
        narrow, wide = ([center - width, center, center + width] for width in (near, far))
        if panel == "equal_extrema":
            common = [center - far, center + far]
            narrow, wide = ([*group, *common] for group in ([center] * 3, narrow))
        anchor = [center - boundary, center + boundary]
        if panel == "affine_shift":
            narrow, wide, anchor = ([4 * v + 32 for v in series] for series in (narrow, wide, anchor))
        dates = row["input"]["dates"][:2]
        first, x = make_slot(narrow, anchor, dates)
        second, y = make_slot(wide, anchor, dates)
        if not (len(x) == len(y) and mean(x) == mean(y) and first[1:] == second[1:]
                and pvariance(y) > pvariance(x)):
            raise ValueError("Vector pair must isolate dispersion with matching metadata and mean")
        if panel == "equal_extrema" and (min(x), max(x)) != (min(y), max(y)):
            raise ValueError("Vector shape control requires matching extrema")
        pairs.append({"id": row["id"], "group": row["group"], "slots": (first, second),
                      "variance_delta": float(pvariance(y) - pvariance(x)),
                      "range_delta": float(max(y) - min(y) - (max(x) - min(x)))})
    return pairs


@torch.inference_mode()
def embedding_differences(encoder, pairs):
    slots = [slot for row in pairs for slot in row["slots"]]
    encoded = encoder(slots).to(torch.bfloat16).double()
    permuted = []
    for values, mask, length, norm in slots:
        permuted.append((values[:length][::-1] + values[length:], mask[:length][::-1] + mask[length:], length, norm))
    maximum = (encoded - encoder(permuted).to(torch.bfloat16).double()).abs().max().item()
    return encoded[1::2] - encoded[0::2], maximum


def probe(data, audit, checkpoint, out):
    start = time.perf_counter()
    torch.set_num_threads(4)
    run, frozen, provenance, _ = verify_inputs(data, audit, checkpoint)
    panels = {name: make_pairs(frozen["train" if name == "train" else "dev"], name) for name in PANELS}
    encoders = {"trained_b": load_numeric(checkpoint, run, provenance)}
    for seed in RANDOM_SEEDS:
        torch.manual_seed(seed)
        encoders[f"random_{seed}"] = NumericEncoder(provenance["numeric_width"]).eval().requires_grad_(False)
    counts = {name: len(pairs) for name, pairs in panels.items()}
    labels = torch.ones(counts["train"], dtype=torch.float64)
    balanced = [1.0] * (counts["train"] // 2) + [-1.0] * (counts["train"] // 2)
    rng = random.Random(SEED)
    estimates = {name: {"exact_variance": [(p["variance_delta"], -p["variance_delta"]) for p in pairs],
                        "raw_range": [(p["range_delta"], -p["range_delta"]) for p in pairs],
                        "mean_and_metadata": [(0., 0.)] * len(pairs)} for name, pairs in panels.items() if name != "train"}
    invariance, heads = {}, {}
    for name, encoder in encoders.items():
        train, invariance[name] = embedding_differences(encoder, panels["train"])
        signed_train = torch.cat((train, -train))
        truth = torch.cat((labels, -labels))
        trials = {name: truth}
        if name == "trained_b":
            for index in range(PERMUTATIONS):
                permuted = torch.tensor(rng.sample(balanced, len(balanced)), dtype=torch.float64)
                trials[f"trained_b_permuted_{index}"] = torch.cat((permuted, -permuted))
        weights, biases = fit_ridge(signed_train, torch.stack(list(trials.values()), dim=1))
        heads.update({key: (weights[:, i], biases[i]) for i, key in enumerate(trials)})
        for panel in estimates:
            difference, permutation = embedding_differences(encoder, panels[panel])
            invariance[name] = max(invariance[name], permutation)
            for key in trials:
                weights, bias = heads[key]
                margin = (difference @ weights).flatten()
                estimates[panel][key] = list(zip((margin + bias).tolist(), (bias - margin).tolist(), strict=True))
    if any(invariance.values()):
        raise ValueError("an element permutation altered a frozen BF16 representation")
    out.mkdir(parents=True)
    with (out / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") as output:
        for name, pairs in panels.items():
            for i, row in enumerate(pairs):
                record = {**row, "panel": name, "scores": {key: v[i] for key, v in estimates.get(name, {}).items()}}
                output.write(compact(record) + "\n")
    write_json(out / "heads.json", {key: {"weights": weights.flatten().tolist(), "bias": bias.item()}
                                    for key, (weights, bias) in heads.items()}, pretty=False)
    metrics = {panel: {key: sum(forward > 0 and reverse < 0 for forward, reverse in margins)
                       for key, margins in methods.items()} for panel, methods in estimates.items()}
    summary = {"method": "Frozen BF16 Vector-slot differences, fixed linear ridge and both orderings evaluated. "
                         "Train/dev assets derive from disjoint frozen groups; max/min match in equal_extrema.",
               "ridge": RIDGE, "seed": SEED, "checkpoint_sha256": provenance["checkpoint_sha256"],
               "balanced_label_permutations": PERMUTATIONS,
               "data_manifest_sha256": provenance["data_manifest_sha256"], "pairs": counts,
               "both_orientations_correct": metrics, "embedding_permutation_max_abs_delta": invariance,
               "seconds": time.perf_counter() - start,
               "sha256": {file: hashlib.sha256((out / file).read_bytes()).hexdigest()
                          for file in ("predictions.jsonl", "heads.json")}}
    write_json(out / "summary.json", summary)
    print(compact(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/core"))
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    probe(args.data, args.audit, args.checkpoint, args.out)
