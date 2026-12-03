"""T4 smoke, throughput calibration, common dev run, then locked test if applicable."""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def run_pilot(root, deadline):
    import torch

    from tensor_semantics.dataset import load_rows
    from tensor_semantics.scoring import compare
    from tensor_semantics.train import dataset_rows, run

    root = root.resolve()
    os.chdir(root)
    out = root / "runs" / "colab"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_name() if torch.cuda.is_available() else ""
    if "T4" not in device:
        raise RuntimeError(f"expected CUDA T4, got {device!r}")
    for split in ("train", "dev", "test"):
        dataset_rows("data/core", split)
    write(out / "hardware.json", {"gpu": device, "torch": torch.__version__,
                                  "properties": str(torch.cuda.get_device_properties(0))})
    subprocess.run(["nvidia-smi"], check=True, stdout=(out / "nvidia-smi.txt").open("w"))

    def config(name):
        return json.loads(Path(f"configs/{name}.json").read_text())

    def launch(variant, cfg, stage, split=None, resume=False):
        remaining = int(deadline - time.time())
        if remaining <= 0:
            raise TimeoutError("remote work deadline reached")
        cfg = dict(cfg, max_seconds=min(cfg["max_seconds"], remaining))
        return run(variant, cfg, "data/core", out / f"{stage}-{variant}",
                   "cuda", resume=resume, eval_split=split)

    for a in ("A", "B"):
        launch(a, config("smoke"), "smoke")
    for a in ("A", "B"):
        m = json.loads((out / f"smoke-{a}/in_sample.metrics.json").read_text())
        if m["metrics"]["overall"]["joint"] < .875 or m["interventions"]["quad_all"]["joint_both"] < 1:
            write(out / "decision.json", {"status": "smoke_gate_failed", "variant": a})
            return
    times = []
    cfg = config("pilot")
    for a in ("A", "B"):
        probe = launch(a, dict(cfg, steps=4, eval_group_limit=2, checkpoint_every=50),
                       "probe", "dev")
        times.append((probe["train_seconds"] / 4, probe["eval_seconds"] / probe["n_eval"]))
        (out / f"probe-{a}/checkpoint.pt").unlink()
    slow_train = max(t[0] for t in times)
    slow_eval = max(t[1] for t in times)
    dev_n = len(dataset_rows("data/core", "dev"))
    test_n = len(dataset_rows("data/core", "test"))
    eval_reserve = 2 * (dev_n + test_n) * slow_eval * 1.35
    steps = min(cfg["steps"], math.floor((deadline - time.time() - eval_reserve - 180) /
                                         (2 * 1.35 * slow_train)))
    selection = {"common_steps": steps, "slow_step_seconds": slow_train,
                 "slow_eval_seconds_per_row": slow_eval, "forecast_eval_seconds_reserved": eval_reserve,
                 "dev_rows": dev_n, "test_rows": test_n, "frozen_utc": time.time()}
    write(out / "scale-freeze.json", selection)
    if steps < 100:
        write(out / "decision.json", {"status": "budget_gate_failed"})
        return
    cfg["steps"] = steps
    for a in ("A", "B"):
        launch(a, cfg, "pilot", "dev")
    dev_preds = [load_rows(out / f"pilot-{a}/dev.predictions.jsonl") for a in ("A", "B")]
    write(out / "dev-paired.json", compare(*dev_preds))
    if not any(
        (m := json.loads((out / f"pilot-{a}/dev.metrics.json").read_text()))["metrics"]["joint"]["joint"] >= .55
        and m["interventions"]["quad_all"]["joint_both"] >= .20
        for a in ("A", "B")
    ):
        write(out / "decision.json", {"status": "dev_gate_failed", "test": "not_run"})
        return
    for a in ("A", "B"):
        launch(a, cfg, "pilot", "test", resume=True)
    preds = [load_rows(out / f"pilot-{a}/test.predictions.jsonl") for a in ("A", "B")]
    result = compare(*preds)
    write(out / "test-paired.json", result)
    metrics = json.loads((out / "pilot-B/test.metrics.json").read_text())
    passed = (result["groups"] >= 200 and result["delta_b_minus_a"] >= .05 and result["ci95"][0] > 0
              and metrics["interventions"]["quad_all"]["joint_both"] >= .50
              and metrics["metrics"]["joint:holdout"]["joint"] >= .40)
    write(out / "decision.json", {"status": "supports_next_round" if passed else "gate_not_met"})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--deadline", required=True, type=float)
    a = p.parse_args()
    run_pilot(a.root, a.deadline)
