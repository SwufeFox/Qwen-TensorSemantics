"""Verify the Colab routing result against the frozen data and archive its evaluation records."""
import argparse
import json
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from qwen_evidence_experiment import CONFIG_PATH, DATA_PATH, PAIRINGS, STAGES, batch_ids, digest, load_config, quad_rows, read_json, target_rows
from tensor_semantics.dataset import load_rows
from tensor_semantics.evidence import evaluate_certificate, study_report
from tensor_semantics.evidence_data import CASES, verify_data
from tensor_semantics.scoring import compare

METADATA = ("id", "group", "panel", "family", "condition", "region")


def verify_arm(name, folder, cfg, frozen_batches, train_ids, dev, manifest_sha):
    stats = read_json(folder / "run.json")
    if (stats["config"] != cfg or stats["model_dtype"] != "bfloat16" or stats["eval_split"] != "dev"
            or stats["step"] != cfg["steps"] or stats["n_eval"] != len(dev)
            or stats["manifest_sha256"] != manifest_sha):
        raise ValueError(f"run metadata does not match the frozen configuration for {name}")
    updates = load_rows(folder / "steps.jsonl")
    seen = [r["sample_ids"] for r in updates]
    if ([r["step"] for r in updates] != list(range(1, cfg["steps"] + 1)) or seen != frozen_batches
            or {item for batch in seen for item in batch} != train_ids):
        raise ValueError(f"training batches differ from the frozen order for {name}")
    if any(len({(item.split("/")[0], item.split("/")[1]) for item in batch}) != 1
           or {item.split("/")[2] for item in batch} != set(CASES) for batch in seen):
        raise ValueError(f"an update did not contain exactly one complete quartet for {name}")

    predictions = load_rows(folder / "dev.predictions.jsonl")
    for row, pred in zip(dev, predictions, strict=True):
        if any(row[key] != pred[key] for key in METADATA) or row["target"] != pred["target"]:
            raise ValueError(f"prediction row differs from the frozen data for {name}/{row['id']}")
        scores = evaluate_certificate(row, pred["decoded"], coordinates=True, trace=False)
        if any(pred[key] != value for key, value in scores.items()):
            raise ValueError(f"certificate score differs for {name}/{row['id']}")
        length = pred["generated_tokens"]
        if (pred["finish"] not in {"eos", "length", "stopped"} or type(length) is not int
                or not 0 <= length <= cfg["eval_tokens"]
                or (pred["finish"] == "length" and length != cfg["eval_tokens"])):
            raise ValueError(f"invalid stop metadata for {name}/{row['id']}")
    results = study_report(predictions)
    if results != read_json(folder / "dev.metrics.json"):
        raise ValueError(f"aggregated dev metrics differ for {name}")
    return stats, predictions, results


def count_pairs(rows):
    by_case = {(r["group"], r["family"], r["condition"]): r["score"] for r in rows}
    groups = {r["group"] for r in rows}
    counts = {key: {"n": 0, "answer": 0, "joint": 0}
              for key in ("numeric_flip", "definition_flip", "question_flip")}
    for group in groups:
        pairs = {
            "numeric_flip": [(('joint', f'quad_0_{mapping}'), ('joint', f'quad_1_{mapping}'))
                             for mapping in ('identity', 'inverse')],
            "definition_flip": [(('joint', f'quad_{rev}_identity'), ('joint', f'quad_{rev}_inverse'))
                                for rev in (0, 1)],
            "question_flip": [(('joint', f'quad_{rev}_inverse'), ('observed', f'quad_{rev}_inverse'))
                              for rev in (0, 1)],
        }
        for name, comparisons in pairs.items():
            for left, right in comparisons:
                counts[name]["n"] += 1
                for key in ("answer", "joint"):
                    counts[name][key] += all(by_case[group, *condition][key] for condition in (left, right))
    return counts


def audit(run, output, expected_input):
    controller = read_json(run / "controller.json")
    if (controller.get("allocation") != "confirmed" or controller.get("released") != "confirmed"
            or controller.get("artifact") != "verified" or controller.get("worker_status") != "worker_completed"
            or controller.get("evidence_decision") != "experiment_complete"):
        raise ValueError("controller has not verified all arms and runtime release")
    input_file, result_file = run / "input.tar.gz", run / "result.tar"
    input_sha = digest(input_file)
    result_sha = digest(result_file)
    if input_sha != expected_input or result_sha != (run / "result.sha256").read_text().strip():
        raise ValueError("frozen input or result archive checksum differs")

    recovered = run / "recovered"
    source = recovered / "runs/colab/evidence/routing"
    settings = read_json(source / "settings.json")
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        with tarfile.open(input_file) as archive:
            names = {member.name for member in archive.getmembers() if member.name.startswith("data/")}
            expected = {(DATA_PATH / f).as_posix() for f in ("manifest.json", "train.jsonl", "calibration.jsonl", "dev.jsonl")}
            if names != expected:
                raise ValueError("input archive is not isolated to the three frozen study splits")
            archive.extractall(root, members=[archive.getmember(n) for n in names | {CONFIG_PATH.as_posix()}], filter="data")
        data = root / DATA_PATH
        manifest = verify_data(data)
        manifest_sha = digest(data / "manifest.json")
        train, dev = (load_rows(data / f"{split}.jsonl") for split in ("train", "dev"))
        cfg = load_config(root / CONFIG_PATH, manifest)
    thresholds = cfg.pop("decision")
    if (manifest != read_json(source / "manifest.json") or settings["data_manifest_sha256"] != manifest_sha
            or settings["shared_config"] != cfg or settings["thresholds"] != thresholds):
        raise ValueError("worker did not use the frozen manifest or configuration")

    arm_names = STAGES["routing"]
    decision = read_json(source / "decision.json")
    if (decision["status"] != "experiment_complete" or decision["test"] != "sealed"
            or decision["stage"] != "routing" or decision["arms"].keys() != arm_names.keys()):
        raise ValueError("unexpected routing decision or formal test state")
    order = batch_ids(train, cfg)
    train_ids = {r["id"] for r in train}
    audits, primary, adapters, files = {}, {}, {}, {}
    for name in arm_names:
        arm = source / name
        config = {**cfg, **arm_names[name][1]}
        stats, predictions, metrics = verify_arm(name, arm, config, order, train_ids, dev, manifest_sha)
        actual = decision["arms"][name]
        base = metrics["base"]["strict"]
        target_accuracy = base["metrics"]["joint"]["joint"]
        quad_accuracy = base["interventions"]["quad_all"]["joint_both"]
        primary[name] = target_rows(predictions)
        adapter = stats["language_adapter"]
        adapters[name] = adapter
        expected = {"target_joint": target_accuracy, "target_quad": quad_accuracy,
                    "target_rows": len(primary[name]), "adapter_parameters": adapter["trainable_parameters"],
                    "checkpoint_sha256": digest(arm / "checkpoint.pt"),
                    "passes_reference": target_accuracy >= thresholds["target_joint_min"]
                                        and quad_accuracy >= thresholds["target_quad_min"]}
        if actual != expected:
            raise ValueError(f"decision does not reproduce for {name}")
        audits[name] = {"verified_predictions": len(predictions), "verified_updates": len(order),
                       "target_joint": target_accuracy, "target_quad": quad_accuracy,
                       "paired_cases": {panel: count_pairs([r for r in predictions if r["panel"] == panel])
                                        for panel in ("base", "unseen_wording", "shifted")}}
        for filename in ("run.json", "steps.jsonl", "dev.predictions.jsonl", "dev.metrics.json"):
            files[f"{name}/{filename}"] = arm / filename

    if ({adapter["trainable_parameters"] for adapter in adapters.values()} != {2260992}
            or not adapters["B-attention"]["attention_lora"] or adapters["A"] != adapters["B"]):
        raise ValueError("routing models did not use the matched adapter budget")
    paired = {f"{b}_minus_{a}": {"target_joint": compare(primary[a], primary[b]),
                               "target_quad": compare(quad_rows(primary[a]), quad_rows(primary[b]))}
              for a, b in PAIRINGS["routing"]}
    if paired != decision["paired"]:
        raise ValueError("paired comparisons do not reproduce")

    files.update({name: source / name for name in ("settings.json", "manifest.json", "decision.json")})
    files.update({name: run / name for name in ("controller.json", "controller.log", "result.sha256")})
    files.update({name: recovered / name for name in ("worker.json", "remote.log")})
    output.mkdir(parents=True)
    hashes = {}
    for filename, path in sorted(files.items()):
        destination = output / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        hashes[filename] = digest(destination)
        if hashes[filename] != digest(path):
            raise ValueError(f"archived bytes differ for {filename}")
    result = {"input_sha256": input_sha, "result_sha256": result_sha, "manifest_sha256": manifest_sha,
              "arm_audits": audits, "paired": paired, "release": controller["released"], "artifact_sha256": hashes}
    (output / "audit.json").write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print(json.dumps({"arms": audits, "archive_files": len(hashes), "release": controller["released"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.run, args.out, args.input_sha256)
