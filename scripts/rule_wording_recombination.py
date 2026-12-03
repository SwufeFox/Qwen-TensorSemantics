"""Test whether recombining familiar clauses improves transfer of the text rule."""
import argparse
import os
import platform
import random
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import torch

from tensor_semantics.model import BASE, REVISION, Model
from tensor_semantics.rule_curriculum import DEV_TEMPLATES, TRAIN_TEMPLATES, _make_group, audit_rules, rule_splits
from tensor_semantics.train import append, dump, save
from train_rule_curriculum import batches, digest, evaluate, freeze

SEED = 741
WARMUP = 104
MAIN_STEPS = 285
TAIL = 8
REPLAY_EVERY = 4
WORDS = ("direction", "mapping", "question")
TRAIN_OFFSETS = tuple((i, (2 * i + shift) % 8) for shift in (1, 2) for i in range(8)) + ((0, 3),)
PROBE_OFFSETS = ((1, 1), (4, 7))


def triples(offsets):
    width = len(TRAIN_TEMPLATES)
    for mapping, question in offsets:
        for direction in range(width):
            yield (direction, (direction + mapping) % width, (direction + question) % width)


def make_groups(split, start, templates):
    return [_make_group(split, i, template) for i, template in enumerate(templates, start)]


def known_groups(split, start, offsets):
    return make_groups(split, start, (
        tuple(TRAIN_TEMPLATES[index][axis] for axis, index in enumerate(indices))
        for indices in triples(offsets)
    ))


def flatten(groups):
    return [row for group in groups for row in group]


def design(seed=SEED):
    splits = rule_splits()
    width = len(TRAIN_TEMPLATES)
    recombined = known_groups("train", width, TRAIN_OFFSETS)
    probe_size = len(DEV_TEMPLATES)
    probes = {"known_recombinations": flatten(known_groups("dev", probe_size, PROBE_OFFSETS))}
    for axis, name in enumerate(WORDS):
        templates = [tuple(template[i] if i == axis else TRAIN_TEMPLATES[0][i] for i in range(len(WORDS)))
                     for template in DEV_TEMPLATES]
        probes[f"unseen_{name}"] = flatten(make_groups("dev", (axis + 2) * probe_size, templates))

    rows = {**splits, "recombined_train": flatten(recombined), **probes}
    for subset in rows.values():
        audit_rules(subset)
    training_prompts = {row["prompt"] for key in ("train", "recombined_train") for row in rows[key]}
    if any(row["prompt"] in training_prompts for subset in probes.values() for row in subset):
        raise ValueError("a probe prompt appears in training")
    for left, right in combinations(WORDS, 2):
        seen = {(row["surface"][left], row["surface"][right]) for row in rows["recombined_train"]}
        if any((row["surface"][left], row["surface"][right]) not in seen
               for row in probes["known_recombinations"]):
            raise ValueError("a recombination probe contains a new clause pair")

    sample = batches(splits, WARMUP, seed, REPLAY_EVERY)
    schedule = {arm: [] for arm in ("matched", "recombined")}
    for step in range(1, MAIN_STEPS + TAIL + 1):
        varied = step - WARMUP
        if step > MAIN_STEPS:
            matched = splits["canonical"].copy()
            random.Random(seed + 1000000 + step).shuffle(matched)
        else:
            matched = sample(step)
        if WARMUP < step <= MAIN_STEPS and varied % REPLAY_EVERY:
            epoch = (varied - varied // REPLAY_EVERY - 1) // width
            direction = int(matched[0]["group"].rsplit("-", 1)[1])
            replacement = {row["condition"]: row for row in recombined[epoch * width + direction]}
            crossed = [replacement[row["condition"]] for row in matched]
        else:
            crossed = matched
        schedule["matched"].append(matched)
        schedule["recombined"].append(crossed)

    def exposures(arm):
        return Counter((key, row["surface"][key]) for batch in schedule[arm] for row in batch for key in WORDS)

    crossed_groups = {batch[0]["group"] for batch in schedule["recombined"]}
    if exposures("matched") != exposures("recombined") or not {
        group[0]["group"] for group in recombined
    }.issubset(crossed_groups):
        raise ValueError("the matched exposure schedule does not cover the recombined design")
    return rows, schedule, tuple(probes)


def train(model, optimizer, schedule, first_step, history, deadline):
    examples = {}
    model.train()
    for step, batch in enumerate(schedule, start=first_step):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"CPU budget before step {step}")
        for row in batch:
            if row["id"] not in examples:
                examples[row["id"]] = model.encode_text(row["prompt"], row["target"])
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss([examples[row["id"]] for row in batch])
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.trainable().values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        append(history, {"step": step, "loss": loss.item(), "grad_norm": grad.item(),
                         "sample_ids": [row["id"] for row in batch]})
        if step == first_step or step % 20 == 0 or step == MAIN_STEPS + TAIL:
            print(f"{history.parent.name} step {step} loss={loss.item():.4f}", flush=True)


def assess(model, rows, probes, out, deadline):
    gates = {"canonical": evaluate(model, rows["canonical"], out, "canonical", deadline)}
    if gates["canonical"]["passed"]:
        gates["dev"] = evaluate(model, rows["dev"], out, "dev", deadline)
    diagnostics = {}
    for name in probes:
        if name == "known_recombinations" or gates["canonical"]["passed"]:
            report = evaluate(model, rows[name], out, name, deadline)
            del report["passed"]
            dump(out / f"{name}.metrics.json", report)
            diagnostics[name] = report
    return gates, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", help="verified snapshot of the pinned base")
    parser.add_argument("--budget-seconds", type=int, default=1800)
    args = parser.parse_args()
    if args.budget_seconds < 1:
        parser.error("the CPU budget must be positive")

    start = time.monotonic()
    deadline = start + args.budget_seconds
    rows, schedule, probes = design()
    args.out.mkdir(parents=True)
    threads = int(os.environ.get("TSL_THREADS", "4"))
    spec = {"base": BASE, "revision": REVISION}
    config = {"seed": SEED, "layers": 4, "lr": 0.001, "answer_weight": 4.0, "threads": threads,
              "steps": MAIN_STEPS + TAIL, "canonical_steps": WARMUP, "replay_every": REPLAY_EVERY,
              "tail_steps": TAIL}
    summary = {"status": "running", "model_spec": spec, "config": config,
               "python": platform.python_version(), "torch": str(torch.__version__),
               "budget_seconds": args.budget_seconds,
               "train_offsets": TRAIN_OFFSETS, "probe_offsets": PROBE_OFFSETS, "arms": {}}
    summary_path = args.out / "summary.json"
    try:
        manifest = freeze(rows, args.out, False)
        dump(args.out / "manifest.json", manifest)
        summary["manifest_sha256"] = digest(args.out / "manifest.json")
        dump(summary_path, summary)
        torch.set_num_threads(threads)
        torch.manual_seed(SEED)
        model = Model("A", "cpu", args.source, config["layers"], answer_weight=config["answer_weight"], **spec)
        optimizer = torch.optim.AdamW(model.trainable().values(), lr=config["lr"], weight_decay=0.01)
        rng = random.Random(SEED)
        warmup = args.out / "warmup"
        warmup.mkdir()
        train(model, optimizer, schedule["matched"][:WARMUP], 1, warmup / "steps.jsonl", deadline)
        key = {"model_spec": spec, "config": config, "manifest": manifest}
        checkpoint = warmup / "checkpoint.pt"
        save(checkpoint, model, optimizer, WARMUP, rng, key)
        summary["warmup"] = evaluate(model, rows["canonical"], warmup, "canonical", deadline)
        summary["warmup_checkpoint_sha256"] = digest(checkpoint)
        dump(summary_path, summary)

        for arm, steps in schedule.items():
            out = args.out / arm
            out.mkdir()
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.restore_parameters(saved["weights"])
            optimizer.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["torch_rng"])
            del saved
            train(model, optimizer, steps[WARMUP:], WARMUP + 1, out / "steps.jsonl", deadline)
            end_checkpoint = out / "checkpoint.pt"
            save(end_checkpoint, model, optimizer, config["steps"], rng, dict(key, arm=arm))
            gates, diagnostics = assess(model, rows, probes, out, deadline)
            passed = gates.get("dev", {}).get("passed", False)
            result = {"status": "complete", "decision": "pass" if passed else "blocked",
                      "model_spec": spec, "config": config, "gates": gates, "diagnostics": diagnostics,
                      "optimizer_checkpoint_sha256": digest(end_checkpoint)}
            if passed:
                init = out / "language-init.pt"
                torch.save({"kind": "rule_language_init", "model_spec": spec, "layers": config["layers"],
                            "weights": model.trainable(), "step": config["steps"]}, init)
                result["checkpoint_sha256"] = digest(init)
            dump(out / "status.json", result)
            summary["arms"][arm] = result
            dump(summary_path, summary)
        summary["status"] = "complete"
    except TimeoutError as exc:
        summary.update(status="timed_out", error=str(exc))
        raise
    except Exception as exc:
        summary.update(status="failed", error=str(exc))
        raise
    finally:
        summary["elapsed_seconds"] = time.monotonic() - start
        dump(summary_path, summary)


if __name__ == "__main__":
    main()
