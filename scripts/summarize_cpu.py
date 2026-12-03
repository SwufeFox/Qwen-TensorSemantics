"""Summarize completed CPU smoke and held-out development diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path

from tensor_semantics.dataset import load_rows
from tensor_semantics.scoring import compare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    summary = {"scope": "one fitted scenario and four distinct development scenarios",
               "formal_pilot": "not_run", "formal_test": "not_run",
               "api": "not_run", "vector_training": "not_run",
               "depth2_training": "not_run", "variants": {}}
    traces, all_dev = [], []
    for variant in ("A", "B"):
        folder = args.runs / f"smoke-{variant}"
        initial = json.loads((folder / "before-resume.json").read_text())
        resumed = json.loads((folder / "run.json").read_text())
        eval_only = json.loads((folder / "eval-dev.run.json").read_text())
        assert initial["initial_step"] == 0 and initial["step"] == resumed["initial_step"] == 40
        assert resumed["step"] == eval_only["initial_step"] == eval_only["step"] == 80
        training = load_rows(folder / "steps.jsonl")
        assert [r["step"] for r in training] == list(range(1, 81))
        traces.append([r["sample_ids"] for r in training])
        fit = load_rows(folder / "in_sample.predictions.jsonl")
        dev = load_rows(folder / "dev.predictions.jsonl")
        all_dev.append(dev)
        assert {r["group"] for r in fit}.isdisjoint(r["group"] for r in dev)
        with (folder / "checkpoint.pt").open("rb") as ckpt:
            checksum = hashlib.file_digest(ckpt, "sha256").hexdigest()
        cases = {}
        for name, rows in (("fit", fit), ("dev", dev)):
            for tag, filter_pred in [
                ("inverse_error", lambda p: p["condition"].startswith("quad_") and
                 p["condition"].endswith("_inverse") and not p["score"]["answer"]),
                ("answer_without_evidence", lambda p: p["score"]["answer"] and not p["score"]["evidence"]),
            ]:
                cases[f"{name}_{tag}"] = next((p for p in rows if filter_pred(p)), None)
        fit_stats = json.loads((folder / "in_sample.metrics.json").read_text())
        summary["variants"][variant] = {
            "trainable_parameters": resumed["trainable_parameters"], "numeric_parameters": resumed["extra_numeric"],
            "first_numeric_gradient_l1": initial.get("first_numeric_gradient_l1"),
            "train_prompt_tokens": resumed["train_prompt_tokens"],
            "device": resumed["device"], "dtype": resumed["model_dtype"], "gpu_peak_bytes": None,
            "first_step_loss": training[0]["loss"], "last_step_loss": training[-1]["loss"],
            "updates": len(training), "row_exposures": sum(map(len, traces[-1])),
            "wall_train_seconds": initial["train_seconds"] + resumed["train_seconds"],
            "wall_fit_eval_seconds": resumed["eval_seconds"], "wall_dev_eval_seconds": eval_only["eval_seconds"],
            "checkpoint_sha256": checksum,
            "smoke_pass": fit_stats["metrics"]["overall"]["joint"] >= .875
                          and fit_stats["interventions"]["quad_all"]["joint_both"] == 1,
            "in_sample": fit_stats,
            "dev": json.loads((folder / "dev.metrics.json").read_text()), "failure_examples": cases,
        }
    assert traces[0] == traces[1], "A/B sampled different training scenarios"
    summary["identical_sample_trace"] = True
    summary["dev_paired"] = compare(*all_dev)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
