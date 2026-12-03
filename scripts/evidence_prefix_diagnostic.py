"""Continue generation after correct evidence, using frozen CPU checkpoints."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import torch

from tensor_semantics.dataset import compact, load_rows
from tensor_semantics.model import Model, REVISION
from tensor_semantics.scoring import report, score, verify_evidence
from tensor_semantics.tasks import oracle
from tensor_semantics.train import dataset_rows


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def evidence_prefix(row, tokenizer):
    answer = oracle(row["input"], row["query"])
    if answer != row["target"] or answer["status"] != "ok" or not verify_evidence(
        row["input"], row["query"], answer["evidence"], "ok"
    ):
        raise ValueError(f"invalid reference evidence for {row['id']}")
    prefix = '{"evidence":' + compact(answer["evidence"]) + ',"answer":'
    ids = tokenizer.encode(prefix, add_special_tokens=False)
    for text in ("true", "false"):
        following = tokenizer.encode(text, add_special_tokens=False)
        whole = tokenizer.encode(prefix + text + ',"status":"ok"}', add_special_tokens=False)
        if len(following) != 1 or whole[: len(ids) + 1] != ids + following:
            raise ValueError("boolean answer does not follow an exact token boundary")
    if tokenizer.decode(ids, clean_up_tokenization_spaces=False) != prefix:
        raise ValueError("evidence prefix failed a tokenizer round trip")
    return prefix, ids


@torch.inference_mode()
def continue_after_evidence(model, rows, examples, max_tokens):
    prefixes, ids = zip(*(evidence_prefix(r, model.tokenizer) for r in rows), strict=True)
    continued = [replace(ex, ids=ex.ids + suffix) for ex, suffix in zip(examples, ids, strict=True)]
    emb, mask = model.inputs(continued)
    generated = model.lm.generate(
        inputs_embeds=emb, attention_mask=mask, do_sample=False, pad_token_id=model.pad,
        eos_token_id=model.eos, max_new_tokens=max_tokens, return_dict_in_generate=True,
        output_scores=True,
    )
    if generated.sequences.shape[1] != len(generated.scores):
        raise ValueError("generate unexpectedly returned the supplied prefix tokens")
    true_id = model.tokenizer.encode("true", add_special_tokens=False)[0]
    false_id = model.tokenizer.encode("false", add_special_tokens=False)[0]
    differences = (generated.scores[0][:, true_id] - generated.scores[0][:, false_id]).tolist()
    raw = model.tokenizer.batch_decode(
        generated.sequences, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return [
        {
            "generated_prefix": prefix,
            "generated_suffix": suffix,
            "decoded": prefix + suffix,
            "continuation_token_count": (tokens.index(model.eos) + 1 if model.eos in tokens else len(tokens)),
            "ended_on_eos": model.eos in tokens,
            "logit_true_minus_false_at_answer": gap,
        }
        for prefix, suffix, tokens, gap in zip(prefixes, raw, generated.sequences.tolist(), differences, strict=True)
    ]


def prediction_rows(rows, payloads):
    return [
        {
            **{key: row[key] for key in ("id", "family", "group", "region", "condition")},
            **payload,
            "target": row["target"],
            "score": score(row, payload["decoded"]),
        }
        for row, payload in zip(rows, payloads, strict=True)
    ]


def paired_labels(rows):
    lookup = {(r["family"], r["condition"]): r for r in rows}
    definition = [(("joint", f"quad_{d}_identity"), ("joint", f"quad_{d}_inverse")) for d in (0, 1)]
    question = [(("joint", f"quad_{d}_inverse"), ("observed", f"quad_{d}_inverse")) for d in (0, 1)]
    numeric = [(("joint", f"quad_0_{m}"), ("joint", f"quad_1_{m}")) for m in ("identity", "inverse")]
    result = {}
    for name, pairs in (("definition", definition), ("question", question), ("numeric", numeric)):
        cases = []
        for left, right in pairs:
            a, b = lookup[left], lookup[right]
            if a["target"]["answer"] == b["target"]["answer"]:
                raise ValueError("expected a target flip")
            cases.append({
                "rows": [a["id"], b["id"]],
                "both_answers_correct": a["score"]["answer"] and b["score"]["answer"],
                "both_joint_correct": a["score"]["joint"] and b["score"]["joint"],
            })
        result[name] = {
            "n": len(cases),
            "both_answers_correct": sum(case["both_answers_correct"] for case in cases),
            "both_joint_correct": sum(case["both_joint_correct"] for case in cases),
            "cases": cases,
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic", type=Path, default=Path("runs/joint-diagnostic"))
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=False)
    subset = args.diagnostic / "mini-data"
    manifest_sha = sha256(subset / "manifest.json")
    rows = dataset_rows(subset, "train")
    if len(rows) != 8 or len({r["group"] for r in rows}) != 1:
        raise ValueError("expected the frozen eight-row diagnostic group")
    summary = {"cpu_threads": args.threads, "rows": 8, "variants": {}}
    started = time.monotonic()
    for variant in ("A", "B"):
        start = time.monotonic()
        directory = args.diagnostic / f"ablation-{variant}"
        checkpoint = directory / "checkpoint.pt"
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        run_key = data["run_key"]
        cfg = run_key["config"]
        if run_key["data_manifest"] != manifest_sha:
            raise ValueError("checkpoint does not match the frozen diagnostic manifest")
        if (
            run_key["variant"] != variant or run_key["revision"] != REVISION
            or cfg["output_order"] != "evidence_first" or cfg.get("trend_trace")
        ):
            raise ValueError("expected the evidence-first checkpoint for this variant")
        model = Model(variant, "cpu", args.source, cfg["layers"], cfg["output_order"])
        model.restore_parameters(data["weights"])
        examples = [model.encode(row) for row in rows]
        start_free = time.monotonic()
        free = prediction_rows(rows, [{"decoded": x} for x in model.decode(examples, cfg["eval_tokens"])])
        free_elapsed = time.monotonic() - start_free
        start_prefix = time.monotonic()
        gold = prediction_rows(rows, continue_after_evidence(model, rows, examples, 24))
        prefix_elapsed = time.monotonic() - start_prefix
        recorded = load_rows(directory / "in_sample.predictions.jsonl")
        if [p["id"] for p in free] != [p["id"] for p in recorded]:
            raise ValueError("free decoding replay and original row order differ")
        results = {
            "checkpoint_sha256": sha256(checkpoint),
            "step": data["step"],
            "replay_exact_rows": sum(a["decoded"] == b["decoded"] for a, b in zip(free, recorded, strict=True)),
        }
        for name, preds, elapsed in (("free", free, free_elapsed), ("gold_evidence", gold, prefix_elapsed)):
            path = args.out / f"{variant}-{name}.jsonl"
            path.write_text("".join(compact(p) + "\n" for p in preds), encoding="utf-8")
            stats = report(preds)
            results[name] = {
                "elapsed_seconds": elapsed, "predictions": path.name, "metrics": stats["metrics"],
                "paired": paired_labels(preds),
            }
        results["elapsed_seconds"] = time.monotonic() - start
        summary["variants"][variant] = results
        print(json.dumps({
            "variant": variant, "replay_exact_rows": results["replay_exact_rows"],
            "free": results["free"]["metrics"]["overall"],
            "gold_evidence": results["gold_evidence"]["metrics"]["overall"],
            "elapsed_seconds": results["elapsed_seconds"],
        }, ensure_ascii=False), flush=True)
        del model, data
    summary["elapsed_seconds"] = time.monotonic() - started
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
