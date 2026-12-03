"""Run the bounded, paired CPU diagnostic on frozen core data."""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

from tensor_semantics.dataset import compact, leakage_check, load_rows
from tensor_semantics.model import Model
from tensor_semantics.scoring import report, score
from tensor_semantics.train import dataset_rows, dump, run


def group_ids(rows):
    return list(dict.fromkeys(r["group"] for r in rows))


def controls(rows, groups):
    selected = [r for r in rows if r["group"] in groups and r["family"] in {"joint", "observed"}
                and r["condition"].startswith("quad_")]
    expected = {(f, f"quad_{d}_{m}") for f in ("joint", "observed")
                for d in (0, 1) for m in ("identity", "inverse")}
    for group in groups:
        members = [r for r in selected if r["group"] == group]
        if len(members) != 8 or {(r["family"], r["condition"]) for r in members} != expected:
            raise ValueError(f"incomplete control scene: {group}")
    return selected


def write_subset(path, train, dev, source_manifest):
    path.mkdir()
    manifest = {"profile": "core", "source_manifest_sha256": source_manifest,
                "checks": leakage_check(train + dev), "splits": {}}
    for split, rows in (("train", train), ("dev", dev)):
        blob = "".join(compact(row) + "\n" for row in rows).encode()
        (path / f"{split}.jsonl").write_bytes(blob)
        manifest["splits"][split] = {"sha256": hashlib.sha256(blob).hexdigest(),
                                     "groups": group_ids(rows), "rows": len(rows),
                                     "row_ids": [r["id"] for r in rows]}
    dump(path / "manifest.json", manifest)
    return manifest


def metrics(rows, predictions, scorer=score):
    if [r["id"] for r in rows] != [p["id"] for p in predictions]:
        raise ValueError("predictions do not cover the selected rows in order")
    scored = []
    for row, pred in zip(rows, predictions, strict=True):
        independent = scorer(row, pred["decoded"])
        if independent != pred["score"]:
            raise ValueError("independent scoring did not reproduce recorded scores")
        scored.append(dict(pred, score=independent))
    return {**report(scored), "failures": [r for r in scored if not r["score"]["joint"]]}


def dev_gate(result):
    interventions = result["interventions"]
    quad = interventions["quad_all"]
    names = ("definition_flip", "numeric_flip", "question_flip")
    return (quad["n"] == 8 and quad["joint_both"] >= .75
            and all(interventions[n]["joint_both"] >= .75 for n in names))


def probe_b(folder, rows, source, deadline):
    import torch

    ckpt = torch.load(folder / "checkpoint.pt", weights_only=True, map_location="cpu")
    cfg = ckpt["run_key"]["config"]
    model = Model("B", "cpu", source, cfg["layers"], cfg.get("output_order", "answer_first"))
    model.restore_parameters(ckpt["weights"])
    cases = {(r["family"], r["condition"]): r for r in rows}
    results = []
    for family in ("joint", "observed"):
        for mapping in ("identity", "inverse"):
            if time.monotonic() >= deadline:
                raise TimeoutError("CPU diagnostic deadline before B probe")
            pair = [cases[family, f"quad_{d}_{mapping}"] for d in (0, 1)]
            examples = [model.encode(row) for row in pair]
            positions = [[p for p, _ in ex.slots] for ex in examples]
            if examples[0].ids != examples[1].ids or positions[0] != positions[1]:
                raise ValueError("numeric perturbation also changed B's text or slot layout")
            with torch.inference_mode():
                embeddings, _ = model.inputs(examples)
                max_diff = (embeddings[0] - embeddings[1]).abs().amax(dim=-1)
            decoded = model.decode(examples, cfg["eval_tokens"])
            results.append({"family": family, "mapping": mapping,
                            "cells": [[part[0] for _, part in ex.slots] for ex in examples],
                            "numeric_slot_max_abs_delta": {p: max_diff[p].item() for p in positions[0]},
                            "other_token_max_abs_delta": max((v.item() for p, v in enumerate(max_diff)
                                                              if p not in positions[0]), default=0),
                            "predictions": [{"id": row["id"], "decoded": raw,
                                             "score": score(row, raw)}
                                            for row, raw in zip(pair, decoded, strict=True)]})
    dump(folder / "slot_probe.json", results)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source")
    args = p.parse_args()
    start = time.monotonic()
    deadline = start + 3600
    args.out.mkdir(parents=True, exist_ok=False)
    status = {"status": "running", "budget_seconds": 3600, "stages": {}}

    def save_status():
        status["elapsed_seconds"] = time.monotonic() - start
        temp = args.out / "status.tmp"
        dump(temp, status)
        temp.replace(args.out / "status.json")

    def pair(stage, subset, expected, steps, order, split=None):
        stage_record = status["stages"][stage] = {"order": order, "variants": {}}
        traces = []
        for variant in ("A", "B"):
            remaining = int(deadline - time.monotonic())
            if remaining <= 0:
                raise TimeoutError("CPU diagnostic deadline")
            folder = args.out / f"{stage}-{variant}"
            cfg = dict(smoke, group_limit=None, steps=steps, max_seconds=remaining)
            if order == "evidence_first":
                cfg["output_order"] = order
            stage_record["variants"][variant] = {"status": "running"}
            save_status()
            stats = run(variant, cfg, subset, folder, "cpu", args.source, eval_split=split)
            gc.collect()
            predictions = load_rows(folder / f"{split or 'in_sample'}.predictions.jsonl")
            result = metrics(expected, predictions)
            trace = load_rows(folder / "steps.jsonl")
            if [r["step"] for r in trace] != list(range(1, steps + 1)):
                raise ValueError("unexpected diagnostic update count")
            traces.append([r["sample_ids"] for r in trace])
            result["passed"] = dev_gate(result) if split else result["metrics"]["overall"]["joint"] == 1
            dump(folder / "diagnostic.json", result)
            stage_record["variants"][variant] = {
                "status": "complete", "passed": result["passed"], "steps": stats["step"],
                "metrics": result["metrics"]["overall"], "interventions": result["interventions"],
                "train_seconds": stats["train_seconds"], "eval_seconds": stats["eval_seconds"]}
            save_status()
        if traces[0] != traces[1]:
            raise ValueError("A/B sample traces differ")
        stage_record["identical_sample_trace"] = True
        save_status()
        return [stage_record["variants"][v]["passed"] for v in ("A", "B")]

    try:
        root = Path(__file__).resolve().parents[1]
        smoke = json.loads((root / "configs/smoke.json").read_text())
        source = (args.data / "manifest.json").read_bytes()
        if json.loads(source) != json.loads((root / "records/core-manifest.json").read_text()):
            raise ValueError("diagnostic needs the original frozen core manifest")
        source_hash = hashlib.sha256(source).hexdigest()
        train, dev = (dataset_rows(args.data, split) for split in ("train", "dev"))
        mini = controls(train, group_ids(train)[:1])
        wider = controls(train, group_ids(train)[:16])
        held_out = controls(dev, group_ids(dev)[4:12])
        if (len(mini), len(wider), len(held_out)) != (8, 128, 64):
            raise ValueError("unexpected diagnostic subset sizes")
        mini_path, dev_path = args.out / "mini-data", args.out / "dev-data"
        write_subset(mini_path, mini, [], source_hash)
        write_subset(dev_path, wider, held_out, source_hash)
        stage, order = "mini", "answer_first"
        passed = pair(stage, mini_path, mini, 80, order)
        if passed == [False, False]:
            stage, order = "ablation", "evidence_first"
            passed = pair(stage, mini_path, mini, 80, order)
        if passed == [True, False]:
            probe_b(args.out / f"{stage}-B", mini, args.source, deadline)
            status["numeric_probe"] = f"{stage}-B/slot_probe.json"
        if all(passed):
            passed = pair("dev", dev_path, held_out, 128, order, "dev")
            status["decision"] = "supports_t4_pilot" if all(passed) else "dev_gate_failed"
        else:
            status["decision"] = "in_sample_gate_failed"
        status["status"] = "complete"
    except TimeoutError as exc:
        status.update(status="timed_out", error=str(exc))
        raise
    except Exception as exc:
        status.update(status="failed", error=str(exc))
        raise
    finally:
        save_status()


if __name__ == "__main__":
    main()
