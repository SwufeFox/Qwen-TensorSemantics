"""Fit a direction readout on frozen text-rule features and compose the two decisions."""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from rule_application_supervision import apply_inverse
from rule_definition_probe import pair_metrics, pair_scores
from tensor_semantics.dataset import compact, load_rows
from tensor_semantics.model import Model
from tensor_semantics.rule_curriculum import ROLES, evaluate_rules, score_rule
from tensor_semantics.train import dump
from train_rule_curriculum import digest, evaluate, freeze

BATCH_SIZE = 24
RIDGE = 0.01
MAX_ITER = 100
PROBE = "known_recombinations"


@torch.no_grad()
def last_prompt_features(model, rows):
    chunks = []
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        examples = [model.encode_text(row["prompt"]) for row in batch]
        embeddings, mask = model.inputs(examples, training=True)
        hidden = model.lm.model(inputs_embeds=embeddings, attention_mask=mask, use_cache=False).last_hidden_state
        positions = torch.tensor([len(example.ids) - 1 for example in examples])
        chunks.append(hidden[torch.arange(len(examples)), positions])
    return torch.cat(chunks)


def observed_up(row):
    return row["state"]["direction"] == "up"


def fit_direction(features, rows):
    labels = features.new_tensor([observed_up(row) for row in rows])
    head = nn.Linear(features.shape[1], 1)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=MAX_ITER, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        logits = head(features).squeeze(-1)
        nll = nn.functional.binary_cross_entropy_with_logits(logits, labels)
        loss = nll + RIDGE * head.weight.square().sum() / 2
        loss.backward()
        return loss

    optimizer.step(closure)
    head.requires_grad_(False).eval()
    logits = head(features).squeeze(-1)
    stats = {"n": len(rows), "up": int(labels.sum()), "correct": int(((logits >= 0) == labels.bool()).sum()),
             "bce": nn.functional.binary_cross_entropy_with_logits(logits, labels).item(),
             "lbfgs_iterations": optimizer.state[head.weight]["n_iter"]}
    return head, stats


def paired_results(rows, predictions):
    pairs = pair_scores(rows, predictions)
    return {role: pair_metrics([pair for key, pair in pairs.items() if key[2] == role]) for role in ROLES}


def assess(model, direction_head, inverse_head, rows, out, name):
    free_report = evaluate(model, rows, out, name, float("inf"))
    free_path = out / f"{name}.predictions.jsonl"
    free = load_rows(free_path)
    features = last_prompt_features(model, rows)
    direction = direction_head(features).flatten().tolist()
    inverse = inverse_head(features).flatten().tolist()
    readouts = []
    composed = []
    scores = []
    for row, answer, d, f in zip(rows, free, direction, inverse, strict=True):
        d_pred, f_pred = d >= 0, f >= 0
        answer_pred = d_pred != f_pred
        ident = row["id"]
        readouts.append({"id": ident, "observed_up_logit": d, "apply_inverse_logit": f,
                         "observed_up": d_pred, "apply_inverse": f_pred, "answer": answer_pred})
        composed.append({"id": ident, "decoded": compact({"answer": answer_pred})})
        scores.append({"role": row["state"]["role"], "expected_up": observed_up(row),
                       "expected_flip": apply_inverse(row), "direction": d_pred == observed_up(row),
                       "flip": f_pred == apply_inverse(row), "composed": answer_pred == row["target"]["answer"],
                       "free": score_rule(row, answer["decoded"])["answer"]})
    readout_path = out / f"{name}.readouts.jsonl"
    readout_path.write_bytes("".join(compact(row) + "\n" for row in readouts).encode())
    composed_report = evaluate_rules(rows, composed)
    by_role = {}
    for role in ROLES:
        selected = [item for item in scores if item["role"] == role]
        by_role[role] = {"n": len(selected), **{key: sum(s[key] for s in selected)
                                               for key in ("direction", "flip", "composed", "free")}}
    by_factor = {}
    for name, truth, score in (("observed_up", "expected_up", "direction"),
                               ("apply_inverse", "expected_flip", "flip")):
        by_factor[name] = {}
        for label in (False, True):
            selected = [item for item in scores if item[truth] == label]
            by_factor[name][str(label).lower()] = {"n": len(selected), "correct": sum(s[score] for s in selected)}
    result = {"free": {"overall": free_report["overall"], "groups": free_report["groups"],
                       "definition_pairs": paired_results(rows, free), "sha256": digest(free_path)},
              "composed": {"overall": composed_report["overall"], "groups": composed_report["groups"],
                           "definition_pairs": paired_results(rows, composed), "readouts_sha256": digest(readout_path)},
              "by_role": by_role, "by_factor": by_factor,
              "gained": sum(s["composed"] and not s["free"] for s in scores),
              "lost": sum(s["free"] and not s["composed"] for s in scores),
              "both_readouts_wrong": sum(not s["direction"] and not s["flip"] for s in scores)}
    return result, free, readouts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, required=True, help="completed rule-application supervision run")
    parser.add_argument("--source", help="verified snapshot of the original pinned model")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    prior = json.loads((args.from_run / "summary.json").read_text())
    if prior["status"] != "complete":
        raise ValueError("the auxiliary supervision study must be complete")
    config = prior["config"]
    spec = prior["model_spec"]
    seed = config["seed"]
    arm = args.from_run / f"seed-{seed}" / "auxiliary"
    result = prior["seeds"][str(seed)]["arms"]["auxiliary"]
    checkpoint = arm / "checkpoint.pt"
    inverse_path = arm / "apply-inverse.pt"
    trace = arm / "steps.jsonl"
    for path, expected in ((checkpoint, result["checkpoint_sha256"]), (inverse_path, result["head_sha256"]),
                           (trace, result["trace_sha256"])):
        if digest(path) != expected:
            raise ValueError(f"auxiliary study artifact digest mismatch: {path.name}")

    manifest = json.loads((args.from_run / "manifest.json").read_text())
    rows = {}
    for name in ("canonical", "recombined_train", PROBE):
        path = args.from_run / f"{name}.jsonl"
        if digest(path) != manifest[name]["sha256"]:
            raise ValueError(f"frozen split changed: {name}")
        rows[name] = load_rows(path)
    used = {sample for step in load_rows(trace) for sample in step["sample_ids"]}
    training = [row for row in rows["canonical"] + rows["recombined_train"] if row["id"] in used]
    if {r["id"] for r in training} != used or len(training) != len(used):
        raise ValueError("fit rows must match the recorded training prompts")
    if {r["prompt"] for r in training}.intersection(r["prompt"] for r in rows[PROBE]):
        raise ValueError("a probe prompt was used to fit the direction head")

    args.out.mkdir(parents=True)
    frozen = freeze({"fit": training, "canonical": rows["canonical"], PROBE: rows[PROBE]}, args.out, False)
    dump(args.out / "manifest.json", frozen)
    torch.set_num_threads(config["threads"])
    model = Model("A", "cpu", args.source, config["layers"], answer_weight=config["answer_weight"], **spec)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["step"] != config["steps"] or saved["run_key"]["arm"] != "auxiliary":
        raise ValueError("unexpected language checkpoint")
    model.restore_parameters(saved["weights"])
    del saved
    model.requires_grad_(False).eval()
    inverse_head = nn.Linear(model.lm.config.hidden_size, 1)
    inverse_head.load_state_dict(torch.load(inverse_path, map_location="cpu", weights_only=True))
    inverse_head.requires_grad_(False).eval()
    print(f"fitting on {len(training)} unique training prompts", flush=True)
    direction_head, fit_stats = fit_direction(last_prompt_features(model, training), training)
    print(f"training direction readout: {fit_stats['correct']}/{fit_stats['n']}", flush=True)
    direction_path = args.out / "observed-up.pt"
    torch.save(direction_head.state_dict(), direction_path)
    splits = {}
    for name in ("canonical", PROBE):
        assessed, free, readouts = assess(model, direction_head, inverse_head, rows[name], args.out, name)
        archived = load_rows(arm / f"{name}.predictions.jsonl")
        assessed["free_exact_matches"] = sum(a == b for a, b in zip(free, archived, strict=True))
        if name == PROBE:
            previous = load_rows(arm / "apply-inverse.jsonl")
            assessed["apply_inverse_matches"] = sum(a["id"] == b["id"] and a["apply_inverse"] == b["apply_inverse"]
                                                   for a, b in zip(readouts, previous, strict=True))
        splits[name] = assessed
        print(f"{name}: free {assessed['free']['overall']['answer']}/{len(free)}, "
              f"composed {assessed['composed']['overall']['answer']}/{len(free)}", flush=True)
    dump(args.out / "summary.json", {"status": "complete", "model_spec": spec, "seed": seed,
                                     "torch": str(torch.__version__), "ridge": RIDGE, "fit": fit_stats,
                                     "language_checkpoint_sha256": result["checkpoint_sha256"],
                                     "inverse_head_sha256": result["head_sha256"],
                                     "direction_head_sha256": digest(direction_path),
                                     "splits": splits, "elapsed_seconds": time.monotonic() - start})


if __name__ == "__main__":
    main()
