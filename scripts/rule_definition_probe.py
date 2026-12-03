"""Substitute a familiar definition in frozen text-rule prompts and re-decode."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from tensor_semantics.dataset import load_rows
from tensor_semantics.model import Model
from tensor_semantics.rule_curriculum import ROLES, audit_rules, score_rule
from tensor_semantics.train import dump
from train_rule_curriculum import digest, evaluate, freeze

ARMS = ("matched", "recombined")


def substitute(row, definitions):
    old = f"\n{row['surface']['mapping']}\n"
    definition = definitions[row["state"]["mapping"]]
    if row["prompt"].count(old) != 1:
        raise ValueError(f"expected one definition line in {row['id']}")
    return dict(row, prompt=row["prompt"].replace(old, f"\n{definition}\n"),
                surface=dict(row["surface"], mapping=definition))


def pair_scores(rows, predictions):
    decoded = {p["id"]: p["decoded"] for p in predictions}
    pairs = defaultdict(dict)
    for row in rows:
        text = decoded[row["id"]]
        score = score_rule(row, text)
        answer = json.loads(text)["answer"] if score["json"] else None
        state = row["state"]
        pairs[(row["group"], state["direction"], state["role"])][state["mapping"]] = (answer, score["answer"])

    outcomes = {}
    for key, pair in pairs.items():
        direct, inverse = pair["identity"], pair["inverse"]
        valid = direct[0] is not None and inverse[0] is not None
        outcomes[key] = {"valid": valid, "flipped": valid and direct[0] != inverse[0],
                         "correct": int(direct[1]) + int(inverse[1])}
    return outcomes


def pair_metrics(pairs):
    return {"n": len(pairs), "both_correct": sum(p["correct"] == 2 for p in pairs),
            "same_answer": sum(p["valid"] and not p["flipped"] for p in pairs),
            "flipped": sum(p["flipped"] for p in pairs),
            "flipped_both_wrong": sum(p["flipped"] and p["correct"] == 0 for p in pairs),
            "invalid": sum(not p["valid"] for p in pairs)}


def compare(original, normalized, groups):
    report = {}
    for role in ROLES:
        keys = [key for key in original if key[0] in groups and key[2] == role]
        before = [original[key] for key in keys]
        after = [normalized[key] for key in keys]
        correct = [(a["correct"] == 2, b["correct"] == 2) for a, b in zip(before, after, strict=True)]
        report[role] = {"original": pair_metrics(before), "canonical_definition": pair_metrics(after),
                        "pairs_gained": correct.count((False, True)), "pairs_lost": correct.count((True, False))}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="completed wording-recombination run")
    parser.add_argument("--source", help="verified snapshot of the original pinned model")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    original_run = json.loads((args.run / "summary.json").read_text())
    manifest_path = args.run / "manifest.json"
    prior_manifest_sha = digest(manifest_path)
    if original_run["status"] != "complete" or prior_manifest_sha != original_run["manifest_sha256"]:
        raise ValueError("the original run must be complete with an intact manifest")
    manifest = json.loads(manifest_path.read_text())
    data = {}
    for name in ("canonical", "train", "recombined_train", "known_recombinations"):
        path = args.run / f"{name}.jsonl"
        if digest(path) != manifest[name]["sha256"]:
            raise ValueError(f"original rows changed for {name}")
        data[name] = load_rows(path)

    canonical = data["canonical"]
    original = data["known_recombinations"]
    definitions = {row["state"]["mapping"]: row["surface"]["mapping"] for row in canonical}
    normalized = [substitute(row, definitions) for row in original]
    audit_rules(normalized)
    prompts = {row["id"]: row["prompt"] for key in ("train", "recombined_train") for row in data[key]}
    warmup = load_rows(args.run / "warmup" / "steps.jsonl")
    seen = {}
    for arm in ARMS:
        updates = warmup + load_rows(args.run / arm / "steps.jsonl")
        seen[arm] = {prompts[sample] for update in updates for sample in update["sample_ids"]}
    seen_any = set.union(*seen.values())
    if any(row["prompt"] in seen_any for row in original):
        raise ValueError("a baseline probe prompt was seen during training")
    all_groups = {row["group"] for row in original}
    unchanged = {a["group"] for a, b in zip(original, normalized, strict=True) if a["prompt"] == b["prompt"]}
    exposed = {arm: {row["group"] for row in normalized if row["prompt"] in seen[arm]} for arm in ARMS}
    clean = all_groups - unchanged - set.union(*exposed.values())
    summary = {"status": "running", "original_manifest_sha256": prior_manifest_sha,
               "model_spec": original_run["model_spec"], "torch": str(torch.__version__),
               "threads": original_run["config"]["threads"], "max_new_tokens": 14,
               "canonical_definitions": definitions, "groups": {"all": sorted(all_groups),
                   "unchanged_prompt": sorted(unchanged),
                   "seen_after_replacement": {arm: sorted(exposed[arm]) for arm in ARMS},
                   "changed_unseen": sorted(clean)}, "arms": {}}

    args.out.mkdir(parents=True)
    splits = {"known_recombinations": original, "canonical_definition": normalized, "canonical": canonical}
    dump(args.out / "manifest.json", freeze(splits, args.out, False))
    dump(args.out / "summary.json", summary)
    print(f"{len(clean)}/{len(all_groups)} groups change and stay unseen in both arms", flush=True)
    torch.set_num_threads(summary["threads"])
    config = original_run["config"]
    model = Model("A", "cpu", args.source, config["layers"], **summary["model_spec"])
    for arm in ARMS:
        checkpoint = args.run / arm / "checkpoint.pt"
        checksum = digest(checkpoint)
        if checksum != original_run["arms"][arm]["optimizer_checkpoint_sha256"]:
            raise ValueError(f"checkpoint digest mismatch for {arm}")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        run_key = {"arm": arm, "config": config, "model_spec": summary["model_spec"], "manifest": manifest}
        if saved["step"] != config["steps"] or saved["run_key"] != run_key:
            raise ValueError(f"unexpected checkpoint configuration for {arm}")
        model.restore_parameters(saved["weights"])
        del saved
        out = args.out / arm
        out.mkdir()
        result = {"checkpoint_sha256": checksum, "decodes": {}}
        pairs = {}
        for name, rows in splits.items():
            metrics = evaluate(model, rows, out, name, float("inf"))
            del metrics["passed"]
            dump(out / f"{name}.metrics.json", metrics)
            path = out / f"{name}.predictions.jsonl"
            predictions = load_rows(path)
            pairs[name] = pair_scores(rows, predictions)
            info = {"overall": metrics["overall"], "prediction_sha256": digest(path)}
            if name != "canonical_definition":
                previous = load_rows(args.run / arm / path.name)
                info["original_run_exact_matches"] = sum(a == b for a, b in zip(previous, predictions, strict=True))
            result["decodes"][name] = info
            print(f"{arm} {name}: {metrics['overall']['answer']}/{len(rows)} correct", flush=True)
        result["definition_replacement"] = {
            scope: compare(pairs["known_recombinations"], pairs["canonical_definition"], groups)
            for scope, groups in (("all", all_groups), ("changed_unseen", clean))
        }
        result["fully_canonical"] = {role: pair_metrics([p for key, p in pairs["canonical"].items() if key[2] == role])
                                      for role in ROLES}
        summary["arms"][arm] = result
        dump(args.out / "summary.json", summary)
    summary.update(status="complete", elapsed_seconds=time.monotonic() - start)
    dump(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
