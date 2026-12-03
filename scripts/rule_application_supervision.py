"""Compare answer training with and without supervision for applying the inverse rule."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch import nn

from rule_definition_probe import pair_metrics, pair_scores
from rule_wording_recombination import MAIN_STEPS, SEED, TAIL, WARMUP, design, train
from tensor_semantics.dataset import load_rows
from tensor_semantics.model import Model
from tensor_semantics.rule_curriculum import ROLES, score_rule
from tensor_semantics.train import append, dump, save
from train_rule_curriculum import digest, evaluate, freeze

ARMS = ("answer_only", "auxiliary")
REPLICATION_SEED = 742
AUX_WEIGHT = 0.25
PROBE = "known_recombinations"
STEPS = MAIN_STEPS + TAIL


def apply_inverse(row):
    state = row["state"]
    return state["role"] == "target" and state["mapping"] == "inverse"


def flip_logits(head, hidden, examples):
    last_prompt = torch.tensor([len(example.ids) - 1 for example in examples], device=hidden.device)
    return head(hidden[torch.arange(len(examples), device=hidden.device), last_prompt]).squeeze(-1)


def train_continuation(model, optimizer, head, schedule, out, deadline):
    model.train()
    cached = {}
    for step, batch in enumerate(schedule, start=WARMUP + 1):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"CPU budget before update {step}")
        for row in batch:
            if row["id"] not in cached:
                cached[row["id"]] = model.encode_text(row["prompt"], row["target"])
        examples = [cached[row["id"]] for row in batch]
        optimizer.zero_grad(set_to_none=True)
        fields = {}
        if head is None:
            answer_loss = loss = model.loss(examples)
        else:
            # Reuse the answer forward pass. Causal attention keeps target tokens
            # out of the last prompt position from which the auxiliary head reads.
            hidden = None

            def capture(_module, _args, output):
                nonlocal hidden
                hidden = output.last_hidden_state

            with model.lm.model.register_forward_hook(capture):
                answer_loss = model.loss(examples)
            logits = flip_logits(head, hidden, examples)
            labels = logits.new_tensor([apply_inverse(row) for row in batch])
            # Every complete group has two positives and six negatives.
            auxiliary_loss = nn.functional.binary_cross_entropy_with_logits(
                logits, labels, pos_weight=logits.new_tensor(3.0)) / 1.5
            loss = answer_loss + AUX_WEIGHT * auxiliary_loss
            fields["apply_inverse_loss"] = auxiliary_loss.item()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.trainable().values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        append(out / "steps.jsonl", {"step": step, "answer_loss": answer_loss.item(), "grad_norm": norm.item(),
                                     "sample_ids": [row["id"] for row in batch], **fields})
        if step in (WARMUP + 1, 160, 220, 280, STEPS):
            print(f"{out.parent.name} {out.name} step {step}: answer loss={answer_loss.item():.4f}", flush=True)


@torch.inference_mode()
def evaluate_head(model, head, rows, predictions, path):
    model.eval()
    decoded = {prediction["id"]: prediction["decoded"] for prediction in predictions}
    scores = {name: {"n": 0, "correct": 0} for name in ("true", "false")}
    answer_errors = {"head_correct": 0, "target_inverse_head_correct": 0}
    derived_answer_correct = 0
    for start in range(0, len(rows), 24):
        batch = rows[start:start + 24]
        examples = [model.encode_text(row["prompt"]) for row in batch]
        # Right pad the prompt alone, as in training, to read the same position.
        embeddings, mask = model.inputs(examples, training=True)
        hidden = model.lm.model(inputs_embeds=embeddings, attention_mask=mask, use_cache=False).last_hidden_state
        for row, logit in zip(batch, flip_logits(head, hidden, examples).tolist(), strict=True):
            observed_up = row["state"]["direction"] == "up"
            predicted = logit >= 0
            expected = apply_inverse(row)
            append(path, {"id": row["id"], "logit": logit, "apply_inverse": predicted})
            counts = scores["true" if expected else "false"]
            counts["n"] += 1
            counts["correct"] += predicted == expected
            derived_answer_correct += (observed_up != predicted) == row["target"]["answer"]
            if predicted == expected and not score_rule(row, decoded[row["id"]])["answer"]:
                answer_errors["head_correct"] += 1
                answer_errors["target_inverse_head_correct"] += expected
    return {"by_expected_apply_inverse": scores, "free_answer_errors": answer_errors,
            "program_answer_with_known_direction": {"n": len(rows), "correct": derived_answer_correct},
            "prediction_sha256": digest(path)}


def run_pair(seed, rows, schedule, checkpoint, model, config, checkpoint_key, root, deadline):
    results = {}
    for arm in ARMS:
        out = root / arm
        out.mkdir()
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["step"] != WARMUP or saved["run_key"] != checkpoint_key:
            raise ValueError("warm-up checkpoint configuration mismatch")
        model.restore_parameters(saved["weights"])
        optimizer = torch.optim.AdamW(model.trainable().values(), lr=config["lr"], weight_decay=0.01)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["torch_rng"])
        del saved
        head = None
        if arm == "auxiliary":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                head = nn.Linear(model.lm.config.hidden_size, 1)
            optimizer.add_param_group({"params": head.parameters()})
        train_continuation(model, optimizer, head, schedule[WARMUP:], out, deadline)
        end_checkpoint = out / "checkpoint.pt"
        save(end_checkpoint, model, optimizer, STEPS, random.Random(seed), dict(checkpoint_key, arm=arm))
        result = {"checkpoint_sha256": digest(end_checkpoint), "trace_sha256": digest(out / "steps.jsonl")}
        result["canonical"] = evaluate(model, rows["canonical"], out, "canonical", deadline)
        evaluate(model, rows[PROBE], out, PROBE, deadline)
        predictions = load_rows(out / f"{PROBE}.predictions.jsonl")
        pairs = pair_scores(rows[PROBE], predictions)
        result["definition_pairs"] = {
            role: pair_metrics([outcome for key, outcome in pairs.items() if key[2] == role]) for role in ROLES
        }
        if head is not None:
            head_path = out / "apply-inverse.pt"
            torch.save(head.state_dict(), head_path)
            result["head_sha256"] = digest(head_path)
            result["head"] = evaluate_head(model, head, rows[PROBE], predictions, out / "apply-inverse.jsonl")
        dump(out / "result.json", result)
        results[arm] = result
        print(f"{root.name} {arm} definitions: " + ", ".join(
            f"{role} {result['definition_pairs'][role]['both_correct']}/{result['definition_pairs'][role]['n']}"
            for role in ROLES), flush=True)
    delta = {role: results["auxiliary"]["definition_pairs"][role]["both_correct"]
             - results["answer_only"]["definition_pairs"][role]["both_correct"] for role in ROLES}
    return {"arms": results, "pair_delta": delta,
            "target_improved_and_observed_preserved": delta["target"] > 0 and delta["observed"] >= 0}


def heldout_gates(model, rows, study, summary, deadline):
    for seed, pair in summary["seeds"].items():
        for arm, result in pair["arms"].items():
            if not result["canonical"]["passed"]:
                continue
            out = study / f"seed-{seed}" / arm
            saved = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
            model.restore_parameters(saved["weights"])
            del saved
            dev = evaluate(model, rows["dev"], out, "dev", deadline)
            text = {"status": "complete", "decision": "pass" if dev["passed"] else "blocked",
                    "model_spec": summary["model_spec"], "gates": {"canonical": result["canonical"], "dev": dev}}
            if dev["passed"]:
                init = out / "language-init.pt"
                torch.save({"kind": "rule_language_init", "model_spec": summary["model_spec"],
                            "layers": summary["config"]["layers"], "weights": model.trainable(), "step": STEPS}, init)
                text["checkpoint_sha256"] = digest(init)
            result["text_gate"] = text
            dump(out / "text-gate.json", text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, required=True, help="completed wording-recombination run")
    parser.add_argument("--source", help="verified snapshot of the original model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=int, default=3000)
    args = parser.parse_args()
    if args.budget_seconds < 1:
        parser.error("the CPU budget must be positive")
    start = time.monotonic()
    deadline = start + args.budget_seconds
    previous = json.loads((args.from_run / "summary.json").read_text())
    prior_manifest = args.from_run / "manifest.json"
    checkpoint = args.from_run / "warmup" / "checkpoint.pt"
    checksum = digest(checkpoint)
    if (previous["status"] != "complete" or digest(prior_manifest) != previous["manifest_sha256"]
            or checksum != previous["warmup_checkpoint_sha256"]):
        raise ValueError("the previous run manifest or warm-up checkpoint did not verify")
    rows, schedules, _ = design()
    trace = load_rows(args.from_run / "warmup" / "steps.jsonl") + load_rows(args.from_run / "recombined" / "steps.jsonl")
    schedule = schedules["recombined"]
    expected_trace = [(step, [row["id"] for row in batch]) for step, batch in enumerate(schedule, start=1)]
    if [(item["step"], item["sample_ids"]) for item in trace] != expected_trace:
        raise ValueError("continuation schedule differs from the stored recombined run")
    args.out.mkdir(parents=True)
    manifest = freeze(rows, args.out, False)
    if manifest != json.loads(prior_manifest.read_text()):
        raise ValueError("the frozen curriculum changed")
    dump(args.out / "manifest.json", manifest)
    config = previous["config"]
    spec = previous["model_spec"]
    summary = {"status": "running", "model_spec": spec, "config": config, "torch": str(torch.__version__),
               "auxiliary_loss_weight": AUX_WEIGHT, "auxiliary_positive_weight": 3.0, "seeds": {},
               "replication_seed": REPLICATION_SEED, "replication": "pending"}
    summary_path = args.out / "summary.json"
    try:
        dump(summary_path, summary)
        torch.set_num_threads(config["threads"])
        model = Model("A", "cpu", args.source, config["layers"], answer_weight=config["answer_weight"], **spec)
        checkpoint_key = {"model_spec": spec, "config": config, "manifest": manifest}
        first = args.out / f"seed-{SEED}"
        first.mkdir()
        initial = run_pair(SEED, rows, schedule, checkpoint, model, config, checkpoint_key, first, deadline)
        initial["warmup_checkpoint_sha256"] = checksum
        initial["warmup_canonical"] = previous["warmup"]
        summary["seeds"][str(SEED)] = initial
        if initial["target_improved_and_observed_preserved"]:
            summary["replication"] = "running"
            dump(summary_path, summary)
            print(f"replication: running seed {REPLICATION_SEED}", flush=True)
            root = args.out / f"seed-{REPLICATION_SEED}"
            warmup = root / "warmup"
            warmup.mkdir(parents=True)
            torch.manual_seed(REPLICATION_SEED)
            model = Model("A", "cpu", args.source, config["layers"], answer_weight=config["answer_weight"], **spec)
            optimizer = torch.optim.AdamW(model.trainable().values(), lr=config["lr"], weight_decay=0.01)
            _, schedules, _ = design(REPLICATION_SEED)
            schedule = schedules["recombined"]
            train(model, optimizer, schedule[:WARMUP], 1, warmup / "steps.jsonl", deadline)
            checkpoint = warmup / "checkpoint.pt"
            checkpoint_key = dict(checkpoint_key, config=dict(config, seed=REPLICATION_SEED))
            save(checkpoint, model, optimizer, WARMUP, random.Random(REPLICATION_SEED), checkpoint_key)
            canonical = evaluate(model, rows["canonical"], warmup, "canonical", deadline)
            del optimizer
            replicate = run_pair(REPLICATION_SEED, rows, schedule, checkpoint, model, config, checkpoint_key, root, deadline)
            replicate["warmup_checkpoint_sha256"] = digest(checkpoint)
            replicate["warmup_canonical"] = canonical
            summary["seeds"][str(REPLICATION_SEED)] = replicate
            summary["replication"] = "complete"
            dump(summary_path, summary)
            heldout_gates(model, rows, args.out, summary, deadline)
        else:
            summary["replication"] = "paired_criterion_not_met"
            print("replication: paired criterion not met", flush=True)
        summary["status"] = "complete"
    except Exception as exc:
        summary.update(status="timed_out" if isinstance(exc, TimeoutError) else "failed", error=str(exc))
        raise
    finally:
        summary["elapsed_seconds"] = time.monotonic() - start
        dump(summary_path, summary)


if __name__ == "__main__":
    main()
