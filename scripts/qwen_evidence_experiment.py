"""Run one preregistered Qwen trend-evidence comparison on a native BF16 GPU."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from tensor_semantics.dataset import load_rows
from tensor_semantics.evidence_data import PROFILE, CASES, sample_order, verify_data
from tensor_semantics.scoring import compare

DATA_PATH = Path("data") / PROFILE
CONFIG_PATH = Path("configs/qwen-evidence.json")
STAGES = {
    "routing": {"A": ("A", {}), "B": ("B", {}), "B-attention": ("B", {"attention_lora": True})},
    "evidence": {"A-values": ("A", {"evidence_coordinates": False}),
                 "B-values": ("B", {"evidence_coordinates": False})},
    "trace": {"B-trace": ("B", {"trend_trace": True})},
    "sampling": {"B-shuffled": ("B", {"sampling": "shuffled"})},
    "numeric": {"B-normalized": ("B", {"normalize_numeric": True}),
                "B-norm-matched": ("B", {"normalize_numeric": True, "match_numeric_norm": True})},
}
PAIRINGS = {"routing": (("A", "B"), ("B", "B-attention")),
            "evidence": (("A-values", "B-values"),),
            "numeric": (("B-normalized", "B-norm-matched"),)}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_config(path, manifest):
    settings = read_json(path)
    rows = manifest["splits"]["train"]["rows"]
    if (settings["profile"] != PROFILE or settings["batch"] != 4 or settings["layers"] != 4
            or settings["steps"] * settings["batch"] != rows
            or settings["sampling"] != "grouped" or settings["include_query"]
            or not settings["evidence_coordinates"]):
        raise ValueError("evidence config must cover the frozen groups once under the shared coordinate protocol")
    return settings


def target_rows(predictions):
    return [r for r in predictions if r["panel"] == "base" and r["family"] == "joint" and r["condition"] in CASES]


def quad_rows(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["group"]][row["condition"]] = row["score"]["joint"]
    if any(set(cases) != set(CASES) for cases in groups.values()):
        raise ValueError("missing target rows in the primary four-way comparison")
    return [{"id": group, "group": group, "score": {"joint": all(cases.values())}}
            for group, cases in groups.items()]


def batch_ids(rows, cfg):
    order = sample_order(rows, cfg["seed"], cfg["sampling"])
    width = cfg["batch"]
    return [[rows[i]["id"] for i in order[start:start + width]] for start in range(0, len(order), width)]


def experiment(root, stage):
    import torch
    import transformers
    from tensor_semantics.train import dataset_rows, dump, run

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("this evidence study requires native BF16 CUDA")
    data = root / DATA_PATH
    manifest = verify_data(data)
    shared = load_config(root / CONFIG_PATH, manifest)
    thresholds = shared.pop("decision")
    rows = dataset_rows(data, "train")
    out = root / "runs/colab/evidence" / stage
    out.mkdir(parents=True)
    dump(out / "settings.json", {"stage": stage, "shared_config": shared, "thresholds": thresholds,
                                 "data_manifest_sha256": digest(data / "manifest.json"),
                                 "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda,
                                 "torch": torch.__version__, "transformers": transformers.__version__})
    dump(out / "manifest.json", manifest)
    primary, results = {}, {}
    for name, (variant, overrides) in STAGES[stage].items():
        work = out / name
        print(f"Qwen evidence {stage}/{name} started", flush=True)
        cfg = {**shared, **overrides}
        stats = run(variant, cfg, data, work, "cuda", eval_split="dev")
        batches = load_rows(work / "steps.jsonl")
        if ([row["step"] for row in batches] != list(range(1, cfg["steps"] + 1))
                or [row["sample_ids"] for row in batches] != batch_ids(rows, cfg)):
            raise ValueError(f"{name} did not match its frozen one-pass sample order")
        if stage == "routing" and name == "B-attention":
            baseline = results["B"]["adapter_parameters"]
            actual = stats["language_adapter"]["trainable_parameters"]
            if stats["language_adapter"]["ffn_budget"] != baseline or not stats["language_adapter"]["attention_lora"]:
                raise ValueError("routing arms do not share the declared FFN reference budget")
            if actual != baseline:
                raise ValueError("actual LoRA parameter counts differ across routing arms")
        metrics = read_json(work / "dev.metrics.json")["base"]["strict"]
        joint = metrics["metrics"]["joint"]["joint"]
        quad = metrics["interventions"]["quad_all"]["joint_both"]
        primary[name] = target_rows(load_rows(work / "dev.predictions.jsonl"))
        results[name] = {"target_joint": joint, "target_quad": quad, "target_rows": len(primary[name]),
                         "adapter_parameters": stats["language_adapter"]["trainable_parameters"],
                         "checkpoint_sha256": digest(work / "checkpoint.pt"),
                         "passes_reference": joint >= thresholds["target_joint_min"] and quad >= thresholds["target_quad_min"]}
        print(f"Qwen evidence {stage}/{name} complete", flush=True)
    analyses = {}
    for a, b in PAIRINGS.get(stage, ()):
        analyses[f"{b}_minus_{a}"] = {"target_joint": compare(primary[a], primary[b]),
                                      "target_quad": compare(quad_rows(primary[a]), quad_rows(primary[b]))}
    dump(out / "decision.json", {"status": "experiment_complete", "stage": stage, "test": "sealed",
                                 "arms": results, "paired": analyses})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stage", choices=STAGES, required=True)
    args = parser.parse_args()
    experiment(args.root, args.stage)
