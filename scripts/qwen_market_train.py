"""Train Qwen on direct tensor perception or market ranking and evaluate on development data."""
import argparse
import json
import math
from pathlib import Path
import platform
import random
from statistics import mean, median, pstdev
from time import perf_counter

import torch

from scripts.qwen_market_cpu import (
    COSTS_BPS, DEV_END, DEV_START, TOP_K, directed, evaluate, forward_rows, split_manifest, summarize,
)
from scripts.qwen_market_preflight import (
    HOLD, LAG, LOOKBACK, PATCH, TRAIN_END, TRAIN_START, cached_catalog, catalog_text, decision_ends,
    digest, future_returns, rank_ic, read_industry_rows,
)
from scripts.qwen_market_ranker import ARMS, MARKET_LAYERS, MarketRanker, encode_window, pairwise_loss
from scripts.qwen_tensor_perception import MIN_SHARED, PERCEPTION_STRIDE, evaluate_perception, perception_ends, train_perception
from tensor_semantics.dataset import compact
from tensor_semantics.qwen import LORA_ALPHA, LORA_RANK, MODEL_ID, REVISION, chat_frame, load_qwen

SEED = 741
LEARNING_RATE = 0.00035
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _start_measurement(device):
    _synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    return perf_counter()


def _peak_allocated(device):
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


def train(model, tokenizer, frame, rows, assets, center, scale, *, arm, device, steps, seed):
    """Take one update per scorable window in seed-shuffled training epochs."""
    device = torch.device(device)
    ends = list(decision_ends(len(rows)))
    if steps < 1 or not ends:
        raise ValueError("positive steps and at least one complete training window are required")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters or any(parameter.dtype != torch.float32 for parameter in parameters):
        raise ValueError("all trainable ranking parameters must be float32")
    optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    rng = random.Random(seed)
    use_blocks = arm != "text"
    model.train()
    history = []
    first_numeric_norms = first_numeric_gradient = None
    skipped = 0
    diagnostic_seconds = 0.0
    began = _start_measurement(device)
    epoch = 0
    while len(history) < steps:
        epoch += 1
        previous_steps = len(history)
        for end in rng.sample(ends, len(ends)):
            step_started = perf_counter()
            step_diagnostic_seconds = 0.0
            window = rows[end - LOOKBACK + 1:end + 1]
            forward = forward_rows(rows, end)
            realized = future_returns(forward)
            labels = directed(rank_ic(scores, realized) for scores in cached_catalog(window))
            defined = [label for label in labels if label is not None]
            if len(defined) < TOP_K or min(defined) == max(defined):
                skipped += 1
                continue
            example = encode_window(tokenizer, frame, window, assets, center, scale, use_blocks=use_blocks)
            first_step = not history
            if first_step and use_blocks:
                diagnostic_started = perf_counter()
                first_numeric_norms = model.numeric_norm_stats(example)
                _synchronize(device)
                step_diagnostic_seconds += perf_counter() - diagnostic_started
            optimizer.zero_grad(set_to_none=True)
            loss = pairwise_loss(model(example), labels)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise RuntimeError(f"nonfinite ranking loss on {window[-1][0]}")
            loss.backward()
            if first_step and arm == "trained-block":
                _synchronize(device)
                diagnostic_started = perf_counter()
                first_numeric_gradient = sum(parameter.grad.abs().sum().item()
                                             for parameter in model.projector.parameters() if parameter.grad is not None)
                if not math.isfinite(first_numeric_gradient) or first_numeric_gradient <= 0:
                    raise RuntimeError("trained-block projector received no finite nonzero gradient on the first step")
                step_diagnostic_seconds += perf_counter() - diagnostic_started
            gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, MAX_GRAD_NORM, error_if_nonfinite=True).item()
            optimizer.step()
            _synchronize(device)
            diagnostic_seconds += step_diagnostic_seconds
            history.append({"step": len(history) + 1, "epoch": epoch, "decision": window[-1][0].isoformat(),
                            "first_return": forward[0][0].isoformat(), "exit": forward[-1][0].isoformat(),
                            "input_tokens": len(example.ids), "defined_candidates": len(defined), "loss": loss_value,
                            "gradient_norm": gradient_norm,
                            "seconds": perf_counter() - step_started - step_diagnostic_seconds})
            if len(history) == steps:
                break
        if len(history) == previous_steps:
            raise ValueError("no training window has enough defined candidates with a strict Rank IC difference")
    elapsed_seconds = perf_counter() - began - diagnostic_seconds
    peak_allocated_bytes = _peak_allocated(device)
    optimizer.zero_grad(set_to_none=True)
    return {"history": history, "skipped_windows": skipped, "elapsed_seconds": elapsed_seconds,
            "peak_allocated_bytes": peak_allocated_bytes, "diagnostic_seconds": diagnostic_seconds,
            "first_numeric_gradient_l1": first_numeric_gradient, "first_numeric_norms": first_numeric_norms}


def evaluate_development(model, tokenizer, frame, rows, assets, center, scale, *, arm, device, limit=None):
    """Score each development window once and run the shared exact execution and settlement."""
    device = torch.device(device)
    if (limit is not None and limit < 1) or not decision_ends(len(rows)):
        raise ValueError("development evaluation requires at least one complete window")
    model.eval()
    token_counts = []
    use_blocks = arm != "text"

    def score_window(window):
        example = encode_window(tokenizer, frame, window, assets, center, scale, use_blocks=use_blocks)
        scores = model(example).cpu().tolist()
        if not all(math.isfinite(score) for score in scores):
            raise RuntimeError(f"nonfinite candidate score on {window[-1][0]}")
        token_counts.append(len(example.ids))
        return scores

    scorers = {arm: score_window}
    began = _start_measurement(device)
    with torch.inference_mode():
        audit = evaluate(rows, len(assets), scorers, limit=limit)
    _synchronize(device)
    elapsed_seconds = perf_counter() - began
    peak_allocated_bytes = _peak_allocated(device)
    for row, tokens in zip(audit, token_counts, strict=True):
        row[arm]["input_tokens"] = tokens
    summary = summarize(audit, scorers)
    summary.update({"windows": len(audit), "limit": limit, "elapsed_seconds": elapsed_seconds,
                    "peak_allocated_bytes": peak_allocated_bytes,
                    "input_tokens": {"min": min(token_counts), "median": median(token_counts),
                                     "max": max(token_counts)}})
    return audit, summary


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--industry-zip", type=Path, required=True)
    parser.add_argument("--industry-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--task", choices=("perception", "ranking"), default="perception")
    parser.add_argument("--steps", type=positive_int, required=True)
    parser.add_argument("--alignment-steps", type=int, default=0,
                        help="initial perception updates for the decision head and trainable patch encoder")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dev-limit", type=positive_int)
    parser.add_argument("--source", type=Path, help=f"local full Hugging Face snapshot of {MODEL_ID} at {REVISION}")
    args = parser.parse_args()
    if not 0 <= args.alignment_steps <= args.steps or (args.alignment_steps and args.task != "perception"):
        parser.error("alignment steps are available for perception and must be between zero and the total steps")
    if args.out.exists():
        parser.error(f"output directory already exists: {args.out}")
    if not torch.version.cuda or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("the Qwen experiment requires an NVIDIA CUDA GPU with native bfloat16 support")
    device = torch.device("cuda", torch.cuda.current_device())
    if args.source is not None and not args.source.is_dir():
        parser.error(f"local model snapshot directory does not exist: {args.source}")
    source = str(args.source.resolve()) if args.source is not None else MODEL_ID
    source_sha = digest(args.industry_zip)
    if source_sha != args.industry_sha256:
        parser.error("industry ZIP SHA-256 differs from the frozen snapshot")
    assets, rows, notes = read_industry_rows(args.industry_zip, TRAIN_START, DEV_END)
    training = [row for row in rows if row[0] <= TRAIN_END]
    development = [row for row in rows if row[0] >= DEV_START]
    perception = args.task == "perception"
    window_ends = perception_ends if perception else decision_ends
    if not window_ends(min(len(training), len(development))):
        parser.error("industry ZIP must contain complete windows in both training and development")
    observed = [float(value) for _, values in training for value in values if value is not None]
    center, scale = mean(observed), pstdev(observed)

    import numpy
    import peft
    import tokenizers
    import transformers

    torch.manual_seed(args.seed)
    tokenizer = transformers.AutoTokenizer.from_pretrained(source, revision=REVISION, use_fast=True)
    backend = tokenizer.backend_tokenizer
    frame = chat_frame(tokenizer)
    placeholder = backend.encode("@", add_special_tokens=False).ids
    if len(frame) != 2 or len(placeholder) != 1:
        raise ValueError("expected the Qwen chat frame and a single token for the numeric placeholder")
    lm = load_qwen(source, REVISION, device, MARKET_LAYERS, False, attention_lora=True)
    # Keep head and projector initialization independent of the base and adapter load.
    torch.manual_seed(args.seed)
    model = MarketRanker(lm, placeholder[0], args.arm)
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    numeric_parameters = (sum(parameter.numel() for parameter in model.projector.parameters() if parameter.requires_grad)
                          if model.projector is not None else 0)
    run_key = {
        "base": MODEL_ID, "revision": REVISION, "local_snapshot": source if args.source is not None else None,
        "task": args.task, "arm": args.arm, "seed": args.seed, "steps": args.steps, "windows_per_step": 1,
        "optimizer": {"name": "AdamW", "dtype": "float32", "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
                      "max_gradient_norm": MAX_GRAD_NORM},
        "backbone_dtype": str(lm.get_input_embeddings().weight.dtype).removeprefix("torch."),
        "lora_layers": MARKET_LAYERS, "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA,
        "lora": lm.tensor_semantics_lora, "trainable_parameters": sum(p.numel() for p in trainable.values()),
        "trainable_numeric_parameters": numeric_parameters,
        "source": {"industry_sha256": source_sha, "snapshot_notes": notes, "assets": assets},
        "splits": {name: {**split_manifest(rows), "windows": len(window_ends(len(rows)))}
                   for name, rows in (("train", training), ("dev", development))},
        "normalization": {"split": "train", "center": center, "scale": scale},
        "lookback": LOOKBACK, "patch_days": PATCH,
        "dev_limit": args.dev_limit,
    }
    if perception:
        run_key["supervision"] = {"relationship": "spearman_sign", "pair_construction": "aligned_and_reversed_ranks",
                                  "min_shared_dates": MIN_SHARED, "examples_per_step": 2, "window_stride": PERCEPTION_STRIDE}
        run_key["alignment_steps"] = args.alignment_steps
    else:
        run_key.update(entry_lag=LAG, holding_days=HOLD, candidates=catalog_text().splitlines(), top_k=TOP_K,
                       costs_bps=COSTS_BPS)
    args.out.mkdir(parents=True)
    print(f"Training {args.arm} on {args.task} for {args.steps} complete-window updates", flush=True)
    if perception:
        optimizer = torch.optim.AdamW(trainable.values(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        began = _start_measurement(device)
        training_report = train_perception(model, backend, frame, training, assets, center, scale,
                                           steps=args.steps, seed=args.seed, optimizer=optimizer,
                                           max_grad_norm=MAX_GRAD_NORM, alignment_steps=args.alignment_steps)
        _synchronize(device)
        training_report.update(elapsed_seconds=perf_counter() - began, peak_allocated_bytes=_peak_allocated(device))
        del optimizer
    else:
        training_report = train(model, backend, frame, training, assets, center, scale,
                                arm=args.arm, device=device, steps=args.steps, seed=args.seed)
    checkpoint = args.out / "checkpoint.pt"
    temporary = checkpoint.with_suffix(".tmp")
    saved = {name: parameter for name, parameter in model.named_parameters()
             if parameter.requires_grad or name.startswith("projector.")}
    torch.save({"run_key": run_key, "weights": {name: parameter.detach().cpu() for name, parameter in saved.items()}},
               temporary)
    temporary.replace(checkpoint)
    print("Evaluating development windows", flush=True)
    if perception:
        began = _start_measurement(device)
        predictions, dev_report = evaluate_perception(model, backend, frame, development, assets, center, scale,
                                                      seed=args.seed, limit=args.dev_limit)
        _synchronize(device)
        dev_report.update(elapsed_seconds=perf_counter() - began, peak_allocated_bytes=_peak_allocated(device))
    else:
        predictions, dev_report = evaluate_development(model, backend, frame, development, assets, center, scale,
                                                        arm=args.arm, device=device, limit=args.dev_limit)
    if digest(args.industry_zip) != source_sha:
        raise ValueError("industry ZIP changed during the run")
    runtime = {"system": platform.system(), "machine": platform.machine(), "processor": platform.processor(),
               "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
               "transformers": transformers.__version__, "peft": peft.__version__, "device": str(device),
               "numpy": numpy.__version__, "tokenizers": tokenizers.__version__,
               "gpu": torch.cuda.get_device_name(device), "compute_capability": torch.cuda.get_device_capability(device)}
    predictions_path = args.out / "dev.predictions.jsonl"
    with predictions_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in predictions:
            stream.write(compact(row) + "\n")
    report = {"run": run_key, "runtime": runtime, "train": training_report, "dev": dev_report,
              "checkpoint_sha256": digest(checkpoint), "dev_predictions_sha256": digest(predictions_path)}
    with (args.out / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Wrote {len(predictions)} development decisions to {args.out}", flush=True)


if __name__ == "__main__":
    main()
