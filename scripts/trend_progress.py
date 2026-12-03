"""Matched CPU training of the explicit trend trace on frozen subsets."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from joint_diagnostic import controls, dev_gate, group_ids, metrics, write_subset
from tensor_semantics.dataset import load_rows
from tensor_semantics.train import dataset_rows, dump, run
from tensor_semantics.trend_trace import score_trace


def freeze(data, out, root, split):
    source = (data / "manifest.json").read_bytes()
    if json.loads(source) != json.loads((root / "records/core-manifest.json").read_text()):
        raise ValueError("expected the frozen core manifest")
    train = dataset_rows(data, "train")
    if split == "mini":
        train = controls(train, group_ids(train)[:1])
        dev = []
    else:
        train = controls(train, group_ids(train)[:16])
        dev = dataset_rows(data, "dev")
        dev = controls(dev, group_ids(dev)[4:12])
    manifest = write_subset(out, train, dev, hashlib.sha256(source).hexdigest())
    prior = json.loads((root / f"records/joint-diagnostic/{split}-manifest.json").read_text())
    if manifest != prior:
        raise ValueError(f"selection differs from the frozen {split} manifest")
    return train if split == "mini" else dev


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source")
    p.add_argument("--stage", choices=["mini", "dev"], default="mini")
    p.add_argument("--mini-result", type=Path)
    p.add_argument("--budget-seconds", type=int, default=3600)
    p.add_argument("--answer-weight", type=float, default=1.0)
    p.add_argument("--question-last", action="store_true")
    args = p.parse_args()
    if args.budget_seconds < 1:
        p.error("budget must be positive")
    if not math.isfinite(args.answer_weight) or args.answer_weight < 1:
        p.error("answer weight must be finite and at least 1")
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "configs/smoke.json").read_text())
    cfg.update(group_limit=None, output_order="evidence_first", trend_trace=True)
    if args.answer_weight != 1:
        cfg["answer_weight"] = args.answer_weight
    if args.question_last:
        cfg["question_last"] = True
    if args.stage == "dev":
        if not args.mini_result:
            p.error("dev requires a completed --mini-result")
        mini = json.loads(args.mini_result.read_text())
        if mini.get("stage") != "mini" or mini.get("decision") != "pass" or mini.get("config") != cfg:
            p.error("dev requires a matching mini run that passed both variants")
        cfg["steps"] = 128
    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    status = {"status": "running", "stage": args.stage, "config": cfg, "variants": {}}

    def save():
        status["elapsed_seconds"] = time.monotonic() - start
        tmp = args.out / "status.tmp"
        dump(tmp, status)
        tmp.replace(args.out / "status.json")

    try:
        selection = args.out / "data"
        eval_rows = freeze(args.data, selection, root, args.stage)
        split = None if args.stage == "mini" else "dev"
        traces = []
        for variant in ("A", "B"):
            remaining = int(args.budget_seconds - (time.monotonic() - start))
            if remaining <= 0:
                raise TimeoutError("CPU budget ended before starting " + variant)
            folder = args.out / variant
            status["variants"][variant] = {"status": "running"}
            save()
            stats = run(variant, dict(cfg, max_seconds=remaining), selection, folder, "cpu",
                        args.source, eval_split=split)
            result = metrics(eval_rows, load_rows(folder / f"{split or 'in_sample'}.predictions.jsonl"),
                             scorer=score_trace)
            result["passed"] = dev_gate(result) if split else result["metrics"]["overall"]["joint"] == 1
            dump(folder / "diagnostic.json", result)
            trace = load_rows(folder / "steps.jsonl")
            if [step["step"] for step in trace] != list(range(1, cfg["steps"] + 1)):
                raise ValueError("unexpected step history")
            traces.append([step["sample_ids"] for step in trace])
            status["variants"][variant] = {
                "status": "complete", "passed": result["passed"], **result["metrics"]["overall"],
                "interventions": result["interventions"], "train_seconds": stats["train_seconds"],
                "eval_seconds": stats["eval_seconds"],
            }
            save()
        if traces[0] != traces[1]:
            raise ValueError("unequal sample traces")
        status.update(status="complete", identical_sample_trace=True,
                      decision="pass" if all(v["passed"] for v in status["variants"].values()) else "blocked")
    except TimeoutError as exc:
        status.update(status="timed_out", error=str(exc))
        raise
    except Exception as exc:
        status.update(status="failed", error=str(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
