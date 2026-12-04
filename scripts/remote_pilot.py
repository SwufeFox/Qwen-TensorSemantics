"""Run the Qwen text diagnostic and matched tensor pilot on Colab."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def text_diagnostic(out, cfg):
    import torch

    from rule_wording_recombination import design
    from tensor_semantics.model import Model
    from train_rule_curriculum import evaluate, freeze

    print("Qwen zero-shot text diagnostic", flush=True)
    rows, _, _ = design()
    selected = {name: rows[name] for name in ("canonical", "known_recombinations")}
    out.mkdir()
    write(out / "manifest.json", freeze(selected, out, False))
    torch.set_num_threads(int(os.environ.get("TSL_THREADS", "4")))
    model = Model("A", "cuda", layers=cfg["layers"], base=cfg["base"], revision=cfg["revision"],
                  qwen_nf4=cfg["qwen_nf4"])
    for name, subset in selected.items():
        result = evaluate(model, subset, out, name, float("inf"))
        counts = result["overall"]
        print(f"Qwen zero-shot {name}: {counts['answer']}/{counts['n']}", flush=True)


def verify_sample_order(out, stage):
    from tensor_semantics.dataset import load_rows

    a, b = ([(r["step"], r["sample_ids"]) for r in load_rows(out / f"{stage}-{arm}" / "steps.jsonl")]
            for arm in ("A", "B"))
    if not a or a != b:
        raise ValueError(f"{stage} A/B sample order differs")


def run_pilot(root):
    import torch

    from tensor_semantics.dataset import load_rows
    from tensor_semantics.scoring import compare
    from tensor_semantics.train import dataset_rows, run

    root = root.resolve()
    os.chdir(root)
    out = root / "runs" / "colab"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_name() if torch.cuda.is_available() else ""
    if not torch.cuda.is_available():
        raise RuntimeError("expected a CUDA GPU")
    use_nf4 = torch.cuda.get_device_capability()[0] < 8
    for split in ("train", "dev", "test"):
        dataset_rows("data/core", split)
    write(out / "hardware.json", {"gpu": device, "torch": torch.__version__,
                                  "properties": str(torch.cuda.get_device_properties(0)),
                                  "backbone_precision": "nf4_float32" if use_nf4 else "bfloat16"})
    subprocess.run(["nvidia-smi"], check=True, stdout=(out / "nvidia-smi.txt").open("w"))

    def config(name):
        return dict(json.loads(Path(f"configs/{name}.json").read_text()), qwen_nf4=use_nf4)

    def launch(variant, cfg, stage, split=None, resume=False):
        print(f"Qwen {stage}-{variant} starting ({cfg['steps']} steps)", flush=True)
        run(variant, cfg, "data/core", out / f"{stage}-{variant}",
            "cuda", resume=resume, eval_split=split)
        torch.cuda.empty_cache()
        print(f"Qwen {stage}-{variant} complete", flush=True)

    smoke = config("qwen-smoke")
    text_diagnostic(out / "text-zero-shot", smoke)
    torch.cuda.empty_cache()
    for a in ("A", "B"):
        launch(a, smoke, "smoke")
    verify_sample_order(out, "smoke")
    smoke_results = {}
    for a in ("A", "B"):
        m = json.loads((out / f"smoke-{a}/in_sample.metrics.json").read_text())
        joint = m["metrics"]["overall"]["joint"]
        quad = m["interventions"]["quad_all"]["joint_both"]
        smoke_results[a] = {"joint": joint, "quad_all": quad, "passed": joint >= .875 and quad == 1}
    write(out / "smoke-gates.json", smoke_results)
    smoke_passed = all(item["passed"] for item in smoke_results.values())
    cfg = config("qwen-pilot")
    selection = {"common_steps": cfg["steps"], "eval_batch": cfg["eval_batch"],
                 "dev_rows": len(dataset_rows("data/core", "dev")),
                 "test_rows": len(dataset_rows("data/core", "test")),
                 "smoke_passed": smoke_passed, "frozen_utc": time.time()}
    write(out / "scale-freeze.json", selection)
    for a in ("A", "B"):
        launch(a, cfg, "pilot", "dev")
    verify_sample_order(out, "pilot")
    dev_preds = [load_rows(out / f"pilot-{a}/dev.predictions.jsonl") for a in ("A", "B")]
    write(out / "dev-paired.json", compare(*dev_preds))
    dev_passed = any(
        (m := json.loads((out / f"pilot-{a}/dev.metrics.json").read_text()))["metrics"]["joint"]["joint"] >= .55
        and m["interventions"]["quad_all"]["joint_both"] >= .20
        for a in ("A", "B")
    )
    if not (smoke_passed and dev_passed):
        status = "dev_gate_failed" if smoke_passed else "smoke_gate_failed"
        write(out / "decision.json", {"status": status, "dev": "complete" if smoke_passed else "exploratory",
                                      "dev_gate_passed": dev_passed, "test": "not_run"})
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
    a = p.parse_args()
    run_pilot(a.root)
