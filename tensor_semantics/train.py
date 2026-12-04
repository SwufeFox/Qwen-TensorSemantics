import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch

from .dataset import CORE, compact, load_rows
from .evidence import evaluate_certificate, study_report
from .evidence_data import PROFILE as EVIDENCE_PROFILE, sample_order
from .model import BASE, REVISION, Model
from .scoring import report, score
from .trend_trace import score_trace


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def append(path, value):
    with path.open("a") as f:
        f.write(compact(value) + "\n")


def dataset_rows(path, split):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    file = path / f"{split}.jsonl"
    if hashlib.sha256(file.read_bytes()).hexdigest() != manifest["splits"][split]["sha256"]:
        raise ValueError(f"invalid manifest digest for {split}")
    return load_rows(file)


def first_groups(rows, n):
    if n is None:
        return rows
    groups = list(dict.fromkeys(r["group"] for r in rows))[:n]
    return [r for r in rows if r["group"] in groups]


def save(path, model, opt, step, rng, run_key):
    payload = {"weights": model.trainable(), "optimizer": opt.state_dict(), "step": step,
               "rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
               "cuda_rng": torch.cuda.get_rng_state() if model.device.type == "cuda" else None,
               "run_key": run_key}
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def initialize_language(model, source, layers):
    with Path(source).open("rb") as raw:
        sha256 = hashlib.file_digest(raw, "sha256").hexdigest()
        raw.seek(0)
        checkpoint = torch.load(raw, weights_only=True, map_location=model.device)
    if (checkpoint.get("kind") != "rule_language_init" or checkpoint.get("model_spec") != model.model_spec
            or checkpoint.get("layers") != layers):
        raise ValueError("rule checkpoint model, revision, or layers do not match")
    weights = checkpoint["weights"]
    language = {key: value for key, value in model.trainable().items() if key.startswith("lm.")}
    if weights.keys() != language.keys() or any(
        weights[key].shape != dest.shape or weights[key].dtype != dest.dtype
        for key, dest in language.items()
    ):
        raise ValueError("rule checkpoint must contain exactly the matching trainable language tensors")
    with torch.no_grad():
        for key, dest in language.items():
            dest.copy_(weights[key])
    return sha256


def run(variant, cfg, data, out, device, source=None, resume=False, eval_split=None, *, language_init=None):
    torch.set_num_threads(int(os.environ.get("TSL_THREADS", "4")))
    torch.manual_seed(cfg["seed"])
    if device == "cuda":
        torch.cuda.manual_seed_all(cfg["seed"])
        torch.cuda.reset_peak_memory_stats()
    rng = random.Random(cfg["seed"])
    started = time.monotonic()
    max_seconds = cfg.get("max_seconds")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest_bytes = (Path(data) / "manifest.json").read_bytes()
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    evidence_study = cfg["profile"] == EVIDENCE_PROFILE
    if json.loads(manifest_bytes)["profile"] != cfg["profile"]:
        raise ValueError("config and data profiles differ")
    if cfg["steps"] < 1 or cfg["batch"] < 1:
        raise ValueError("training steps and batch must be positive")
    base, revision = cfg.get("base", BASE), cfg.get("revision", REVISION)
    run_key = {"config": {k: v for k, v in cfg.items() if k not in {"steps", "max_seconds", "eval_group_limit"}},
               "variant": variant, "revision": revision, "data_manifest": manifest_digest}
    if base != BASE:
        run_key["base"] = base
    model = Model(variant, device, source, cfg["layers"],
                  output_order=cfg.get("output_order", "answer_first"),
                  trend_trace=cfg.get("trend_trace", False),
                  answer_weight=cfg.get("answer_weight", 1.0),
                  question_last=cfg.get("question_last", False), base=base, revision=revision,
                  qwen_nf4=cfg.get("qwen_nf4", False), attention_lora=cfg.get("attention_lora", False),
                  normalize_numeric=cfg.get("normalize_numeric", False),
                  match_numeric_norm=cfg.get("match_numeric_norm", False),
                  evidence_coordinates=cfg.get("evidence_coordinates", False), include_query=cfg.get("include_query", True))
    if language_init is not None:
        run_key["language_init_sha256"] = initialize_language(model, language_init, cfg["layers"])
    score_prediction = score_trace if cfg.get("trend_trace") else score
    trained = model.trainable()
    opt_groups = [{"params": [v for k, v in trained.items() if k.startswith("lm.")], "lr": cfg["lr"]}]
    if model.numeric is not None:
        opt_groups.append({"params": list(model.numeric.parameters()), "lr": cfg["numeric_lr"]})
    opt = torch.optim.AdamW(opt_groups, weight_decay=0.01)
    checkpoint = out / "checkpoint.pt"
    step = initial_step = 0
    if resume:
        loaded = torch.load(checkpoint, weights_only=True, map_location=device)
        if loaded["run_key"] != run_key:
            raise ValueError("checkpoint config, model, or data mismatch")
        model.restore_parameters(loaded["weights"])
        opt.load_state_dict(loaded["optimizer"])
        step = initial_step = loaded["step"]
        rng.setstate(loaded["rng"])
        torch.set_rng_state(loaded["torch_rng"].cpu())
        if device == "cuda" and loaded["cuda_rng"] is not None:
            torch.cuda.set_rng_state(loaded["cuda_rng"].cpu())
        step_log = out / "steps.jsonl"
        if step_log.exists():
            kept = [line for line in step_log.read_text().splitlines()
                    if json.loads(line)["step"] <= step]
            step_log.write_text("".join(line + "\n" for line in kept))
    elif checkpoint.exists():
        raise FileExistsError("use --resume or a new output directory")
    if step > cfg["steps"]:
        raise ValueError("checkpoint step exceeds requested total")

    train = dataset_rows(data, "train")
    if cfg["phase"] != "extension":
        train = [r for r in train if r["family"] in CORE]
    train = first_groups(train, cfg["group_limit"])
    order = sample_order(train, cfg["seed"], cfg["sampling"]) if evidence_study else None
    if order is not None and (cfg["batch"] != 4 or cfg["steps"] * cfg["batch"] != len(order)):
        raise ValueError("the evidence experiment must cover the frozen training rows in one pass with batch size four")
    examples = [model.encode(r, supervised=True) for r in train]
    if not examples:
        raise ValueError("empty training input")
    n_trainable = sum(v.numel() for v in trained.values())
    n_numeric = sum(p.numel() for p in model.numeric.parameters()) if model.numeric else 0
    stats = {"variant": variant, "base": base, "revision": revision, "device": device,
             "model_dtype": str(model.lm.get_input_embeddings().weight.dtype).removeprefix("torch."),
             "trainable_parameters": n_trainable, "extra_numeric": n_numeric,
             "training_examples": len(examples), "initial_step": initial_step, "config": cfg,
             "train_prompt_tokens": [min(len(e.ids) for e in examples), max(len(e.ids) for e in examples)],
             "torch": torch.__version__, "manifest_sha256": manifest_digest}
    if evidence_study:
        stats["language_adapter"] = model.lm.tensor_semantics_lora
        if model.numeric is not None:
            stats["initial_numeric_norm_ratios"] = model.numeric_norm_stats(examples[:8])
    if getattr(model.lm, "is_loaded_in_4bit", False):
        stats["model_quantization"] = "nf4"
    if language_init is not None:
        stats["language_init_sha256"] = run_key["language_init_sha256"]
    status_file = out / ("eval-" + eval_split + ".run.json" if initial_step == cfg["steps"] and eval_split else "run.json")
    dump(status_file, stats)
    model.train()
    train_start = time.monotonic()
    for i in range(step + 1, cfg["steps"] + 1):
        offset = (i - 1) * cfg["batch"]
        sample = (rng.choices(range(len(examples)), k=cfg["batch"]) if order is None
                  else order[offset:offset + cfg["batch"]])
        opt.zero_grad(set_to_none=True)
        loss = model.loss([examples[j] for j in sample])
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(trained.values(), 1.0, error_if_nonfinite=True)
        if i == 1 and model.numeric is not None:
            grad = sum(p.grad.abs().sum().item() for p in model.numeric.parameters()
                       if p.grad is not None)
            if not grad:
                raise RuntimeError("numeric encoder received no gradient")
            stats["first_numeric_gradient_l1"] = grad
        opt.step()
        step = i
        append(out / "steps.jsonl", {"step": step, "loss": loss.item(), "grad_norm": norm.item(),
                                    "seconds": time.monotonic() - train_start,
                                    "sample_ids": [train[j]["id"] for j in sample]})
        if step == 1 or step % cfg["checkpoint_every"] == 0:
            print(f"{variant} step {step}: loss={loss.item():.4f}", flush=True)
            save(checkpoint, model, opt, step, rng, run_key)
        if max_seconds is not None and time.monotonic() - started > max_seconds:
            save(checkpoint, model, opt, step, rng, run_key)
            raise TimeoutError("training deadline reached; checkpoint saved")
    if step != initial_step:
        save(checkpoint, model, opt, step, rng, run_key)
    stats.update(step=step, train_seconds=time.monotonic() - train_start)
    if evidence_study and model.numeric is not None:
        stats["final_numeric_norm_ratios"] = model.numeric_norm_stats(examples[:8])
    dump(status_file, stats)

    if eval_split == "none":
        return stats
    if cfg["phase"] == "smoke" and eval_split is None:
        eval_rows = train
        eval_split = "in_sample"
    else:
        eval_split = eval_split or "dev"
        eval_rows = dataset_rows(data, eval_split)
        if cfg.get("eval_group_limit"):
            eval_rows = first_groups(eval_rows, cfg["eval_group_limit"])
    start_eval = time.monotonic()
    preds = []
    temporary = out / f"{eval_split}.partial.jsonl"
    temporary.write_text("")
    for start in range(0, len(eval_rows), cfg["eval_batch"]):
        batch = eval_rows[start:start + cfg["eval_batch"]]
        now = time.monotonic()
        prompts = [model.encode(r) for r in batch]
        if evidence_study:
            generated = model.decode_with_stats(prompts, cfg["eval_tokens"])
        else:
            generated = [{"decoded": text} for text in model.decode(prompts, cfg["eval_tokens"])]
        latency = (time.monotonic() - now) / len(batch)
        for r, generation in zip(batch, generated, strict=True):
            p = {k: r[k] for k in ("id", "group", "family", "condition", "region")}
            p.update(generation, target=r["target"], seconds=latency)
            if evidence_study:
                p["panel"] = r["panel"]
                p.update(evaluate_certificate(r, generation["decoded"], coordinates=cfg["evidence_coordinates"],
                                              trace=cfg.get("trend_trace", False)))
            else:
                p["score"] = score_prediction(r, generation["decoded"])
            preds.append(p)
            append(temporary, p)
        if max_seconds is not None and time.monotonic() - started > max_seconds:
            raise TimeoutError("evaluation deadline reached; partial predictions retained")
    temporary.replace(out / f"{eval_split}.predictions.jsonl")
    stats.update(eval_split=eval_split, eval_seconds=time.monotonic() - start_eval,
                 total_seconds=time.monotonic() - started, n_eval=len(preds),
                 peak_allocated_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None)
    dump(status_file, stats)
    dump(out / f"{eval_split}.metrics.json", study_report(preds) if evidence_study else report(preds))
    return stats
