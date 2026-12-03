"""Fit text-only direction rules and export a language checkpoint on a passed gate."""
import argparse
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from tensor_semantics.dataset import compact
from tensor_semantics.model import BASE, SUPPORTED_MODELS, Model
from tensor_semantics.rule_curriculum import evaluate_rules, explicit_rule_splits, rule_splits
from tensor_semantics.train import append, dump, save


MODEL_VARIANTS = {"base": BASE, "instruct": BASE + "-Instruct",
                  "instruct-360m": "HuggingFaceTB/SmolLM2-360M-Instruct"}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def freeze(rows, root, resume):
    manifest = {}
    for split, subset in rows.items():
        blob = "".join(compact(row) + "\n" for row in subset).encode()
        path = root / f"{split}.jsonl"
        if resume and path.read_bytes() != blob:
            raise ValueError("rule dataset changed since the checkpoint")
        if not resume:
            path.write_bytes(blob)
        manifest[split] = {"rows": len(subset), "groups": len({r["group"] for r in subset}),
                           "sha256": hashlib.sha256(blob).hexdigest()}
    return manifest


def batches(rows, warmup, seed, replay_every=0):
    groups = defaultdict(list)
    for row in rows["train"]:
        groups[row["group"]].append(row)
    names = list(groups)
    canonical = rows["canonical"]

    def sample(step):
        varied_step = step - warmup
        shuffle_step = step
        if varied_step <= 0 or (replay_every and varied_step % replay_every == 0):
            group = canonical
        else:
            if replay_every:
                varied_step -= varied_step // replay_every
            epoch, offset = divmod(varied_step - 1, len(names))
            order = names.copy()
            random.Random(seed + epoch).shuffle(order)
            group = groups[order[offset]]
            shuffle_step = warmup + varied_step
        ordered = group.copy()
        random.Random(seed + 1000000 + shuffle_step).shuffle(ordered)
        return ordered

    return sample


def evaluate(model, rows, out, split, deadline):
    path = out / f"{split}.predictions.jsonl"
    path.write_text("")
    predictions = []
    for i in range(0, len(rows), 24):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"CPU budget during {split} decoding")
        batch = rows[i:i + 24]
        texts = model.decode([model.encode_text(row["prompt"]) for row in batch], 14)
        for row, text in zip(batch, texts, strict=True):
            pred = {"id": row["id"], "decoded": text}
            append(path, pred)
            predictions.append(pred)
    report = evaluate_rules(rows, predictions)
    dump(out / f"{split}.metrics.json", report)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source")
    p.add_argument("--model", choices=MODEL_VARIANTS, default="base")
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--canonical-steps", type=int, default=24)
    p.add_argument("--budget-seconds", type=int, default=1800)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--explicit-rule", action="store_true")
    p.add_argument("--warmup-eval", action="store_true")
    p.add_argument("--replay-every", type=int, default=0,
                   help="replay the canonical group every N updates after warmup")
    p.add_argument("--tail-steps", type=int, default=0,
                   help="append this many canonical updates to a completed run on resume")
    args = p.parse_args()
    if args.tail_steps < 0 or (args.tail_steps and not args.resume):
        p.error("a positive tail requires --resume")
    total_steps = args.steps + args.tail_steps
    if not 0 <= args.canonical_steps < args.steps or args.budget_seconds < 1:
        p.error("need warmup < total steps and positive CPU budget")
    if args.replay_every != 0 and args.replay_every < 2:
        p.error("replay cadence must be zero or at least two")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    start = time.monotonic()
    deadline = start + args.budget_seconds
    base = MODEL_VARIANTS[args.model]
    spec = {"base": base, "revision": SUPPORTED_MODELS[base]}
    config = {"seed": 741, "layers": 4, "lr": 0.001, "answer_weight": 4.0,
              "canonical_steps": args.canonical_steps}
    if args.explicit_rule:
        config["explicit_rule"] = True
    if args.replay_every:
        config["replay_every"] = args.replay_every
    status = {"status": "running", "model_spec": spec, "config": {**config, "steps": total_steps},
              "gates": {}, "budget_seconds": args.budget_seconds}
    if args.tail_steps:
        status["config"].update(main_steps=args.steps, tail_steps=args.tail_steps)

    def save_status():
        status["elapsed_seconds"] = time.monotonic() - start
        temp = args.out / "status.tmp"
        dump(temp, status)
        temp.replace(args.out / "status.json")

    try:
        save_status()
        rows = explicit_rule_splits() if args.explicit_rule else rule_splits()
        manifest = freeze(rows, args.out, args.resume)
        dump(args.out / "manifest.json", manifest)
        key = {"config": config, "model_spec": spec, "manifest": manifest}
        torch.set_num_threads(int(os.environ.get("TSL_THREADS", "4")))
        torch.manual_seed(config["seed"])
        rng = random.Random(config["seed"])
        model = Model("A", "cpu", args.source, config["layers"], answer_weight=config["answer_weight"], **spec)
        optimizer = torch.optim.AdamW(model.trainable().values(), lr=config["lr"], weight_decay=0.01)
        sample = batches(rows, args.canonical_steps, config["seed"], args.replay_every)
        examples = {row["id"]: model.encode_text(row["prompt"], row["target"]) for row in rows["train"]}
        ckpt = args.out / "checkpoint.pt"
        history = args.out / "steps.jsonl"
        initial = 0
        if args.resume:
            loaded = torch.load(ckpt, weights_only=True, map_location="cpu")
            if args.tail_steps:
                tail_key = dict(key, tail_after=args.steps, tail_steps=args.tail_steps)
                compatible = (
                    loaded["run_key"] == key and loaded["step"] == args.steps
                    or loaded["run_key"] == tail_key and args.steps <= loaded["step"] <= total_steps
                )
                key = tail_key
            else:
                compatible = loaded["run_key"] == key and loaded["step"] <= total_steps
            if not compatible:
                raise ValueError("rule checkpoint does not match config, data, or requested steps")
            initial = loaded["step"]
            warmup_result = args.out / "warmup.metrics.json"
            if initial >= args.canonical_steps and warmup_result.exists():
                status["warmup_canonical"] = json.loads(warmup_result.read_text())
            model.restore_parameters(loaded["weights"])
            optimizer.load_state_dict(loaded["optimizer"])
            torch.set_rng_state(loaded["torch_rng"])
            keep = [line for line in history.read_text().splitlines() if json.loads(line)["step"] <= initial]
            history.write_text("".join(line + "\n" for line in keep))
        model.train()
        for step in range(initial + 1, total_steps + 1):
            if step <= args.steps:
                batch = sample(step)
            else:
                batch = rows["canonical"].copy()
                random.Random(config["seed"] + 1000000 + step).shuffle(batch)
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss([examples[row["id"]] for row in batch])
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.trainable().values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            append(history, {"step": step, "loss": loss.item(), "grad_norm": grad.item(),
                             "sample_ids": [row["id"] for row in batch]})
            if step == 1 or step % 20 == 0 or step == total_steps:
                save(ckpt, model, optimizer, step, rng, key)
                print(f"{args.model} step {step} loss={loss.item():.4f}", flush=True)
            if args.warmup_eval and step == args.canonical_steps:
                status["warmup_canonical"] = evaluate(model, rows["canonical"], args.out, "warmup", deadline)
                save_status()
                model.train()
            if time.monotonic() >= deadline:
                save(ckpt, model, optimizer, step, rng, key)
                raise TimeoutError("CPU budget after a saved update")
        status["optimizer_checkpoint_sha256"] = digest(ckpt)
        status["gates"]["canonical"] = evaluate(model, rows["canonical"], args.out, "canonical", deadline)
        # Only expose the held-out language split after fitting the canonical truth table.
        if status["gates"]["canonical"]["passed"]:
            status["gates"]["dev"] = evaluate(model, rows["dev"], args.out, "dev", deadline)
        passed = status["gates"].get("dev", {}).get("passed", False)
        if passed:
            init = args.out / "language-init.pt"
            temp = init.with_suffix(".tmp")
            torch.save({"kind": "rule_language_init", "model_spec": spec, "layers": config["layers"],
                        "weights": model.trainable(), "step": total_steps}, temp)
            temp.replace(init)
            status.update(checkpoint_sha256=digest(init), language_init_file=init.name)
        status.update(status="complete", decision="pass" if passed else "blocked")
    except TimeoutError as exc:
        status.update(status="timed_out", error=str(exc))
        raise
    except Exception as exc:
        status.update(status="failed", error=str(exc))
        raise
    finally:
        save_status()


if __name__ == "__main__":
    main()
