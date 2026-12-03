"""Transfer one passed text-rule checkpoint into matched CPU tensor runs."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from joint_diagnostic import dev_gate, metrics
from trend_progress import freeze
from tensor_semantics.dataset import load_rows
from tensor_semantics.train import dump, run
from tensor_semantics.trend_trace import score_trace


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def passed_text_gate(path, checkpoint):
    text = json.loads(path.read_text())
    gates = text.get("gates", {})
    if (text.get("status") != "complete" or text.get("decision") != "pass"
            or not all(gates.get(name, {}).get("passed") is True for name in ("canonical", "dev"))):
        raise ValueError("tensor transfer requires passed canonical and held-out text gates")
    checksum = sha256(checkpoint)
    if text.get("checkpoint_sha256") != checksum:
        raise ValueError("text-rule checkpoint SHA-256 does not match the passed result")
    spec = text["model_spec"]
    if set(spec) != {"base", "revision"} or not all(isinstance(v, str) and v for v in spec.values()):
        raise ValueError("text-rule result must declare the base and revision")
    return {"checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": checksum,
            "text_result": str(path.resolve()), "text_result_sha256": sha256(path),
            "model_spec": spec, "gates": gates}


def run_stage(root, out, data, name, steps, cfg, source, language_init, deadline, status, save):
    stage_out = out / name
    stage_out.mkdir()
    stage = {"status": "running", "steps": steps, "variants": {}}
    status["stages"][name] = stage
    save()

    selection = stage_out / "data"
    rows = freeze(data, selection, root, name)
    if len(rows) != (8 if name == "mini" else 64):
        raise ValueError(f"unexpected {name} evaluation size")
    split = None if name == "mini" else "dev"
    eval_name = split or "in_sample"
    traces = []
    expected_checksum = status["language_init"]["checkpoint_sha256"]
    for variant in ("A", "B"):
        remaining = int(deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError(f"CPU budget exhausted before {name} {variant}")
        stage["variants"][variant] = {"status": "running"}
        save()
        folder = stage_out / variant
        stats = run(variant, dict(cfg, steps=steps, max_seconds=remaining), selection, folder,
                    "cpu", source, eval_split=split, language_init=language_init)
        if (stats["language_init_sha256"] != expected_checksum or stats["initial_step"] != 0
                or any(stats[k] != cfg[k] for k in ("base", "revision"))):
            raise ValueError("tensor run used the wrong shared initialization")

        trace = load_rows(folder / "steps.jsonl")
        if [step["step"] for step in trace] != list(range(1, steps + 1)):
            raise ValueError("unexpected training step history")
        traces.append([step["sample_ids"] for step in trace])
        result = metrics(rows, load_rows(folder / f"{eval_name}.predictions.jsonl"), scorer=score_trace)
        overall = result["metrics"]["overall"]
        result["passed"] = dev_gate(result) if split else overall["n"] == 8 and overall["joint"] == 1
        dump(folder / "diagnostic.json", result)
        stage["variants"][variant] = {
            "status": "complete", "passed": result["passed"], **overall,
            "interventions": result["interventions"], "train_seconds": stats["train_seconds"],
            "eval_seconds": stats["eval_seconds"], "language_init_sha256": stats["language_init_sha256"],
        }
        save()
    if traces[0] != traces[1]:
        raise ValueError("A/B sample traces differ")
    passed = all(x["passed"] for x in stage["variants"].values())
    stage.update(status="complete", identical_sample_trace=True, passed=passed)
    save()
    return passed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "out", "language-init", "text-result"):
        p.add_argument(f"--{arg}", required=True, type=Path)
    p.add_argument("--source", help="optional local snapshot of the text-gate model and tokenizer")
    p.add_argument("--mini-steps", type=int, default=80)
    p.add_argument("--dev-steps", type=int, default=128)
    p.add_argument("--budget-seconds", type=int, default=3600)
    p.add_argument("--mini-only", action="store_true")
    args = p.parse_args()
    if min(args.mini_steps, args.dev_steps, args.budget_seconds) < 1:
        p.error("step counts and CPU budget must be positive")

    root = Path(__file__).resolve().parents[1]
    started = time.monotonic()
    deadline = started + args.budget_seconds
    args.out.mkdir(parents=True, exist_ok=False)
    status = {"status": "running", "device": "cpu", "source": args.source,
              "budget_seconds": args.budget_seconds, "mini_steps": args.mini_steps,
              "dev_steps": args.dev_steps, "mini_only": args.mini_only, "stages": {}}

    def save():
        status["elapsed_seconds"] = time.monotonic() - started
        tmp = args.out / "status.tmp"
        dump(tmp, status)
        tmp.replace(args.out / "status.json")

    save()
    try:
        status["language_init"] = passed_text_gate(args.text_result, args.language_init)
        cfg = json.loads((root / "configs/smoke.json").read_text())
        cfg.update(group_limit=None, output_order="evidence_first", trend_trace=True,
                   question_last=True, answer_weight=1.0, **status["language_init"]["model_spec"])
        status["config"] = cfg
        save()

        def evaluate(stage, steps):
            return run_stage(root, args.out, args.data, stage, steps, cfg, args.source,
                             args.language_init, deadline, status, save)

        if not evaluate("mini", args.mini_steps):
            status["decision"] = "in_sample_gate_failed"
        elif args.mini_only:
            status["decision"] = "mini_passed"
        else:
            status["decision"] = "supports_t4_pilot" if evaluate("dev", args.dev_steps) else "dev_gate_failed"
        status["status"] = "complete"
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
