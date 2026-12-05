"""Train a tensor reader and Qwen's native Boolean answer, then evaluate or serve frozen weights."""
import argparse
from collections import defaultdict
from datetime import date
import json
import math
from pathlib import Path
import random
from statistics import fmean
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from scripts.qwen_market_preflight import TRAIN_START, TRAIN_END, digest, read_industry_rows
from scripts.qwen_market_ranker import MARKET_LAYERS
from scripts.qwen_sense_data import HOLDOUT_ASSETS, TASKS, make_panels, make_training, question_for, route_channels
from scripts.qwen_sense_eval import evaluate
from tensor_semantics.qwen import MODEL_ID, REVISIONS, checkpoint_base, load_qwen, model_runtime, model_source
from tensor_semantics.tensor_qa import TensorQwen, TensorReader

FIT_END = date(2014, 12, 31)
SPLITS = {"dev": (date(2017, 1, 1), date(2020, 12, 31)), "test": (date(2021, 1, 1), date(2024, 12, 31))}
SOURCE_DIGEST = "e9278f00793c8b6d59f2ef6fd813af97d02ec601bfe8a835b111c6b65c1b24c6"


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_weights(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def protected_rows(path, start, end):
    if digest(path) != SOURCE_DIGEST:
        raise ValueError("market ZIP differs from the frozen source")
    assets, rows, _ = read_industry_rows(path, start, end)
    return assets, rows


def calibration_subset(panels, limit):
    selected = {}
    for panel in ("counterfactual", "trend-reversal", "natural"):
        groups = defaultdict(list)
        for sample in panels[panel]:
            if set(HOLDOUT_ASSETS).isdisjoint(sample.names):
                groups[sample.group].append(sample)
        ordered = list(groups.values())
        if not ordered:
            raise ValueError(f"empty calibration panel {panel}")
        positions = np.linspace(0, len(ordered) - 1, min(limit, len(ordered)), dtype=int)
        selected[panel] = [row for index in positions for row in ordered[index]]
    return selected


def load_fit_data(path, seed, draws):
    assets, rows = protected_rows(path, TRAIN_START, TRAIN_END)
    train = [r for r in rows if r[0] <= FIT_END]
    calibration = [r for r in rows if r[0] > FIT_END]
    samples = make_training(train, assets, seed=seed, draws_per_window=draws)
    panels = make_panels(calibration, assets, seed=seed)
    if not samples or any(not set(HOLDOUT_ASSETS).isdisjoint(row.names) for row in samples):
        raise ValueError("empty training set or withheld industry selected for training")
    return samples, calibration_subset(panels, 20)


class BalancedWindows:
    """Sample matched quartets from the same source window and the same two fields."""

    def __init__(self, samples, seed):
        self.rng = random.Random(seed)
        by_draw = defaultdict(list)
        for index, sample in enumerate(samples):
            by_draw[sample.group.rsplit(":", 1)[0]].append(index)
        self.groups = list(by_draw.values())
        for group in self.groups:
            if (len(group) != 4 or len({samples[i].labels for i in group}) != 4
                    or len({(samples[i].day, samples[i].names) for i in group}) != 1):
                raise ValueError("expected four matched windows covering both binary answers")

    def batch(self, size):
        if size < 4 or size % 4:
            raise ValueError("batch windows must be a positive multiple of four")
        indices = []
        for _ in range(size // 4):
            group = self.rng.choice(self.groups)
            indices.extend(self.rng.sample(group, k=4))
        return indices


def numeric_tensors(samples, device):
    values = torch.as_tensor(np.stack([s.values for s in samples]), device=device)
    labels = torch.tensor([s.labels for s in samples], dtype=torch.bool, device=device)
    return values, labels


def learnable(model):
    return {k: p for k, p in model.named_parameters() if p.requires_grad}


def weights_cpu(parameters):
    return {name: p.detach().cpu() for name, p in parameters.items()}


@torch.no_grad()
def restore(parameters, state):
    if parameters.keys() != state.keys():
        raise ValueError("checkpoint has a different set of trainable parameters")
    for name, parameter in parameters.items():
        if parameter.shape != state[name].shape:
            raise ValueError(f"checkpoint shape differs for {name}")
        parameter.copy_(state[name])


def lr_factor(step, steps, warmup):
    warmup = min(warmup, steps)
    if step <= warmup:
        return step / warmup
    fraction = (step - warmup) / (steps - warmup)
    return 0.15 + 0.85 * (1 + math.cos(math.pi * fraction)) / 2


def pretrain(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    samples, cal = load_fit_data(args.industry_zip, args.seed, args.draws)
    values, labels = numeric_tensors(samples, device)
    cal_x, cal_y = numeric_tensors([s for panel in cal.values() for s in panel], device)
    reader = TensorReader().to(device)
    opt = torch.optim.AdamW(reader.parameters(), lr=args.lr, weight_decay=0.005)
    sampler = BalancedWindows(samples, args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    history = []
    best = (-1.0, -1.0)
    began = perf_counter()
    for step in range(1, args.steps + 1):
        ids = sampler.batch(args.batch_windows)
        opt.param_groups[0]["lr"] = args.lr * lr_factor(step, args.steps, 20)
        opt.zero_grad(set_to_none=True)
        logits = reader.aux_logits(values[ids])
        loss = F.binary_cross_entropy_with_logits(logits, labels[ids].float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        if step % args.check_every and step != args.steps:
            continue
        reader.eval()
        with torch.inference_mode():
            correct = torch.cat([reader.aux_logits(v).gt(0) for v in cal_x.split(256)]).eq(cal_y)
            acc = correct.float().mean(dim=0).tolist()
        reader.train()
        key = (min(acc), fmean(acc))
        record = {"step": step, "loss": loss.item(), "calibration_accuracy": dict(zip(TASKS, acc, strict=True))}
        history.append(record)
        if key > best:
            best = key
            save_weights(args.out / "reader.pt", {"reader": weights_cpu(dict(reader.named_parameters())),
                         "source": SOURCE_DIGEST, "seed": args.seed, "fit_end": FIT_END.isoformat(), "selection": record})
        print("READER", json.dumps(record), flush=True)
    write_json(args.out / "summary.json", {"training_tensors": len(samples), "calibration_tensors": len(cal_x),
               "steps": args.steps, "history": history, "seconds": perf_counter() - began,
               "reader_sha256": digest(args.out / "reader.pt")})


def build_model(source, device, base=MODEL_ID):
    from transformers import AutoTokenizer

    source = model_source(source, base)
    revision = REVISIONS[base]
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
    lm = load_qwen(source, revision, device, MARKET_LAYERS, False, attention_lora=True)
    return TensorQwen(lm, tokenizer), tokenizer


def checkpoint_model(source, device, checkpoint):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if state.get("format") != 1:
        raise ValueError("expected a native tensor QA checkpoint")
    model, tokenizer = build_model(source, device, checkpoint_base(state["config"]))
    restore(learnable(model), state["weights"])
    if [model.false_id, model.true_id] != state["answer_ids"]:
        raise ValueError("checkpoint answer vocabulary differs from tokenizer")
    model.eval()
    return model, tokenizer, state


def calibration_key(report):
    p = report["panels"]
    corr = p["counterfactual"]["tasks"]["correlation"]["tensor"]["pairs"]["strict_accuracy"]
    trend = p["trend-reversal"]["tasks"]["trend"]["tensor"]["pairs"]["strict_accuracy"]
    if corr is None or trend is None:
        raise ValueError("calibration is missing opposite-label pairs")
    natural = [p["natural"]["tasks"][t]["tensor"]["accuracy"] for t in TASKS]
    return (min(corr, trend), fmean((corr, trend)), fmean(natural))


def qa_loss(logits, labels, true_id, false_id):
    targets = torch.where(labels, true_id, false_id).flatten()
    vocab_loss = F.cross_entropy(logits, targets)
    margins = (logits[:, true_id] - logits[:, false_id]).reshape_as(labels)
    gap_losses = []
    for task in range(labels.shape[1]):
        positive = margins[:, task][labels[:, task]].reshape(-1, 2)
        negative = margins[:, task][~labels[:, task]].reshape(-1, 2)
        gap_losses.append(F.softplus(1.0 - positive[:, :, None] + negative[:, None, :]).mean())
    return vocab_loss, torch.stack(gap_losses).mean()


def fit(args):
    if not 0 <= args.align_steps <= args.steps:
        raise ValueError("alignment steps must fit inside the training budget")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("native CUDA BF16 required")
    samples, cal = load_fit_data(args.industry_zip, args.seed, args.draws)
    values, targets = numeric_tensors(samples, device)
    sampler = BalancedWindows(samples, args.seed)
    base = getattr(args, "base", MODEL_ID)
    model, _ = build_model(args.source, device, base)
    init = torch.load(args.reader, weights_only=True, map_location="cpu")
    if init["source"] != SOURCE_DIGEST or init["fit_end"] != FIT_END.isoformat():
        raise ValueError("reader source or training split mismatch")
    restore(dict(model.reader.named_parameters()), init["reader"])
    groups = [(list(model.connector.parameters()), args.connector_lr),
              ([p for p in model.lm.parameters() if p.requires_grad], args.lora_lr),
              (list(model.reader.parameters()), args.reader_lr)]
    parameters = learnable(model)
    opt = torch.optim.AdamW([{"params": ps, "lr": lr} for ps, lr in groups], weight_decay=0.01)
    config = {"base": base, "revision": REVISIONS[base], "source": SOURCE_DIGEST, "seed": args.seed,
              "steps": args.steps, "align_steps": args.align_steps, "batch_windows": args.batch_windows,
              "draws": args.draws, "tasks": list(TASKS), "holdout_assets": list(HOLDOUT_ASSETS),
              "fit_end": FIT_END.isoformat(), "calibration_end": TRAIN_END.isoformat(),
              "reader_sha256": digest(args.reader), "lora_layers": list(MARKET_LAYERS),
              "lora_lr": args.lora_lr, "connector_lr": args.connector_lr, "reader_lr": args.reader_lr,
              "contrast_weight": 0.15, "aux_weight": 0.1, "check_every": args.check_every,
              "language_adapter": model.lm.tensor_semantics_lora}
    args.out.mkdir(parents=True, exist_ok=args.resume)
    best = (-1.0, -1.0, -1.0)
    start, history = 0, []
    if args.resume:
        state = torch.load(args.out / "last.pt", weights_only=True, map_location="cpu")
        if config != state["config"]:
            raise ValueError("resume config mismatch")
        restore(parameters, state["weights"])
        opt.load_state_dict(state["optimizer"])
        sampler.rng.setstate(state["rng"])
        start, history, best = state["step"], state["history"], tuple(state["best"])
    write_json(args.out / "config.json", config)
    began = perf_counter()
    model.train()
    for step in range(start + 1, args.steps + 1):
        ids = sampler.batch(args.batch_windows)
        names, questions = [], []
        wordings = [sampler.rng.randrange(2) for _ in TASKS]
        for index in ids:
            fields = samples[index].names
            for task, wording in zip(TASKS, wordings, strict=True):
                names.append(fields)
                questions.append(question_for(task, fields, wording=wording))
        x, truth = values[ids], targets[ids]
        factor = lr_factor(step, args.steps, 8)
        for group, (_, lr) in zip(opt.param_groups, groups, strict=True):
            group["lr"] = factor * lr
        aligned = step <= args.align_steps
        active = groups[0][0] if aligned else list(parameters.values())
        opt.zero_grad(set_to_none=True)
        logits = model(x.repeat_interleave(len(TASKS), dim=0), names, questions)
        vocab, contrast = qa_loss(logits, truth, model.true_id, model.false_id)
        loss = vocab + config["contrast_weight"] * contrast
        if not aligned:
            aux = F.binary_cross_entropy_with_logits(model.reader.aux_logits(x), truth.float())
            loss = loss + config["aux_weight"] * aux
        loss.backward(inputs=active)
        norm = torch.nn.utils.clip_grad_norm_(active, 1.0, error_if_nonfinite=True)
        opt.step()
        record = {"step": step, "stage": "alignment" if aligned else "joint", "loss": loss.item(),
                  "vocab_ce": vocab.item(), "pair_loss": contrast.item(), "grad_norm": norm.item(),
                  "windows": [(samples[i].group, samples[i].variant) for i in ids]}
        history.append(record)
        if step == 1 or step % 16 == 0:
            print(f"UPDATE {step} {record['stage']} vocab_ce={record['vocab_ce']:.4f}", flush=True)
        if step % args.check_every and step != args.steps:
            continue
        report = evaluate(model, cal, batch_size=args.eval_batch, device=device, wording=1)
        value = calibration_key(report)
        params = {"format": 1, "config": config, "step": step, "weights": weights_cpu(parameters),
                  "answer_ids": [model.false_id, model.true_id]}
        if value > best:
            best = value
            save_weights(args.out / "model.pt", params)
            write_json(args.out / "calibration.json", {"selected_step": step, "metrics": report})
        record["calibration_key"] = value
        save_weights(args.out / "last.pt", {**params, "optimizer": opt.state_dict(), "history": history,
                                           "rng": sampler.rng.getstate(), "best": best})
        print("CALIBRATION", step, json.dumps(value), flush=True)
    write_json(args.out / "training.json", {"config": config, "training_tensors": len(samples), "history": history,
               "runtime": {**model_runtime(base, device), "device": str(device),
                           "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                           "torch": str(torch.__version__), "seconds_this_invocation": perf_counter() - began},
               "model_sha256": digest(args.out / "model.pt")})


def score_checkpoint(args):
    device = torch.device(args.device)
    checkpoint_hash = digest(args.checkpoint)
    model, _, state = checkpoint_model(args.source, device, args.checkpoint)
    assets, rows = protected_rows(args.industry_zip, *SPLITS[args.split])
    panels = make_panels(rows, assets, seed=state["config"]["seed"])
    args.out.mkdir(parents=True, exist_ok=False)
    predictions = args.out / "predictions.jsonl"
    metrics = evaluate(model, panels, batch_size=args.eval_batch, device=device, output_path=predictions, wording=2)
    write_json(args.out / "summary.json", {"split": args.split, "selected_step": state["step"], "source_sha256": SOURCE_DIGEST,
               "model_sha256": checkpoint_hash, "predictions_sha256": digest(predictions), "metrics": metrics})
    for panel, measures in metrics["panels"].items():
        for task in TASKS:
            m = measures["tasks"][task]["tensor"]
            print("SCORED", panel, task, m["correct"], m["total"], m["pairs"]["strict_correct"], m["pairs"]["eligible"], flush=True)


@torch.inference_mode()
def answer(args):
    record = json.loads(args.input.read_text(encoding="utf-8"))
    names = tuple(record["fields"])
    visible = route_channels(record["values"], record["assets"], names)
    device = torch.device(args.device)
    model, tokenizer, _ = checkpoint_model(args.source, device, args.checkpoint)
    scores = model(torch.as_tensor(visible, device=device).unsqueeze(0), [names], [record["question"]])[0]
    token = scores.argmax().item()
    print(json.dumps({"token": tokenizer.decode([token]), "token_id": token,
                      "true_minus_false_logit": (scores[model.true_id] - scores[model.false_id]).item()}, ensure_ascii=False))


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("positive integer required")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    stages = {name: sub.add_parser(name) for name in ("reader", "fit", "evaluate", "answer")}
    for name, p in stages.items():
        p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
        if name != "answer":
            p.add_argument("--industry-zip", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True)
        if name != "reader":
            p.add_argument("--source", type=Path)
        if name in ("reader", "fit"):
            p.add_argument("--seed", type=int, default=741)
            p.add_argument("--steps", type=positive, default=800 if name == "reader" else 256)
            p.add_argument("--draws", type=positive, default=6)
            p.add_argument("--batch-windows", type=positive, default=128 if name == "reader" else 4)
            p.add_argument("--check-every", type=positive, default=100 if name == "reader" else 32)
        if name in ("fit", "evaluate"):
            p.add_argument("--eval-batch", type=positive, default=16)
        if name in ("evaluate", "answer"):
            p.add_argument("--checkpoint", type=Path, required=True)
    stages["reader"].add_argument("--lr", type=float, default=0.002)
    stages["fit"].add_argument("--base", choices=tuple(REVISIONS), default=MODEL_ID)
    stages["fit"].add_argument("--reader", type=Path, required=True)
    stages["fit"].add_argument("--align-steps", type=int, default=32)
    stages["fit"].add_argument("--connector-lr", type=float, default=0.001)
    stages["fit"].add_argument("--lora-lr", type=float, default=0.00015)
    stages["fit"].add_argument("--reader-lr", type=float, default=0.0001)
    stages["fit"].add_argument("--resume", action="store_true")
    stages["evaluate"].add_argument("--split", choices=SPLITS, default="dev")
    stages["answer"].add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    {"reader": pretrain, "fit": fit, "evaluate": score_checkpoint, "answer": answer}[args.stage](args)


if __name__ == "__main__":
    main()
