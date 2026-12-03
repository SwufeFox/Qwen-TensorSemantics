"""Diagnose target direction after supplying endpoints, observed direction and mapping."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import torch

from evidence_prefix_diagnostic import sha256
from tensor_semantics.dataset import compact, load_rows
from tensor_semantics.model import Model, REVISION
from tensor_semantics.scoring import invalid_constant, unique_keys
from tensor_semantics.train import dataset_rows
from tensor_semantics.trend_trace import score_trace, trace_target


def make_prefix(row, tokenizer):
    target = trace_target(row)
    evidence = target["evidence"]
    if (
        row["query"]["kind"] != "target" or len(evidence) != 5
        or evidence[2][0] != "x_direction" or evidence[3][0] != "mapping"
        or evidence[4][0] != "q_direction" or target["status"] != "ok"
        or not score_trace(row, compact(target))["joint"]
    ):
        raise ValueError(f"invalid target certificate {row['id']}")
    prefix = '{"evidence":' + compact(evidence[:4])[:-1] + ","
    ids = tokenizer.encode(prefix, add_special_tokens=False)
    if tokenizer.decode(ids, clean_up_tokenization_spaces=False) != prefix:
        raise ValueError("prefix failed a tokenizer round trip")
    for direction in ("up", "down", "flat"):
        for answer in ("true", "false"):
            text = prefix + compact(["q_direction", direction]) + '],"answer":' + answer + ',"status":"ok"}'
            whole = tokenizer.encode(text, add_special_tokens=False)
            if whole[: len(ids)] != ids:
                raise ValueError(f"prefix cuts a token before q_direction in {row['id']}")
    return prefix, ids


@torch.inference_mode()
def continue_trace(model, rows, examples, max_tokens):
    prefixes, ids = zip(*(make_prefix(row, model.tokenizer) for row in rows), strict=True)
    continued = [replace(ex, ids=ex.ids + suffix) for ex, suffix in zip(examples, ids, strict=True)]
    embeddings, attention = model.inputs(continued)
    tokens = model.lm.generate(
        inputs_embeds=embeddings, attention_mask=attention, do_sample=False,
        pad_token_id=model.pad, eos_token_id=model.eos, max_new_tokens=max_tokens,
    )
    outputs = []
    for prefix, seq in zip(prefixes, tokens.tolist(), strict=True):
        ended = model.eos in seq
        if ended:
            seq = seq[: seq.index(model.eos)]
        suffix = model.tokenizer.decode(seq, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        outputs.append({"supplied_prefix": prefix, "suffix": suffix, "raw": prefix + suffix, "ended_on_eos": ended})
    return outputs


def result(row, payload):
    expected = trace_target(row)
    decoded = payload["raw"]
    score = score_trace(row, decoded)
    q_direction = None
    answer = None
    if score["json"]:
        parsed = json.loads(decoded, object_pairs_hook=unique_keys, parse_constant=invalid_constant)
        directions = [
            item[1] for item in (parsed["evidence"] if isinstance(parsed["evidence"], list) else [])
            if isinstance(item, list) and len(item) == 2 and item[0] == "q_direction"
        ]
        q_direction = directions[0] if len(directions) == 1 else None
        answer = parsed["answer"]
    return {
        "id": row["id"], "condition": row["condition"], **payload,
        "q_direction": q_direction, "expected_q_direction": expected["evidence"][-1][1],
        "q_direction_correct": q_direction == expected["evidence"][-1][1],
        "answer": answer, "expected_answer": expected["answer"], "score": score,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--variant", choices="AB", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    begin = time.monotonic()
    torch.set_num_threads(1)
    directory = args.run / args.variant
    checkpoint = directory / "checkpoint.pt"
    rows = dataset_rows(args.run / "data", "train")
    original = load_rows(directory / "in_sample.predictions.jsonl")
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    key, cfg = data["run_key"], data["run_key"]["config"]
    if (
        key["variant"] != args.variant or key["revision"] != REVISION
        or key["data_manifest"] != sha256(args.run / "data" / "manifest.json")
        or cfg["output_order"] != "evidence_first" or not cfg.get("trend_trace")
        or data["step"] != load_rows(directory / "steps.jsonl")[-1]["step"]
    ):
        raise ValueError("expected the final evidence-first direction-trace checkpoint")
    if len(rows) != 8 or [row["id"] for row in rows] != [row["id"] for row in original]:
        raise ValueError("expected original output for every frozen row")
    model = Model(args.variant, "cpu", args.source, cfg["layers"], cfg["output_order"],
                  trend_trace=True, question_last=cfg.get("question_last", False))
    model.restore_parameters(data["weights"])
    examples = [model.encode(row) for row in rows]
    free = model.decode(examples, cfg["eval_tokens"])
    target = [(r, ex, raw) for r, ex, raw in zip(rows, examples, free, strict=True) if r["query"]["kind"] == "target"]
    target_rows, target_examples, free_targets = zip(*target, strict=True)
    if len(target_rows) != 4:
        raise ValueError("expected four target questions")
    continuation = continue_trace(model, target_rows, target_examples, 32)
    outputs = {
        "free": [result(row, {"raw": raw}) for row, raw in zip(target_rows, free_targets, strict=True)],
        "assisted": [result(row, raw) for row, raw in zip(target_rows, continuation, strict=True)],
    }
    summary = {
        "variant": args.variant, "checkpoint_sha256": sha256(checkpoint), "step": data["step"],
        "n_target": len(target_rows), "replay_exact_rows": sum(a == b["decoded"] for a, b in zip(free, original, strict=True)),
        "elapsed_seconds": time.monotonic() - begin, "cpu_threads": 1,
    }
    for name, items in outputs.items():
        summary[name] = {
            "q_direction_correct": sum(row["q_direction_correct"] for row in items),
            "answer_correct": sum(row["score"]["answer"] for row in items),
            "joint_correct": sum(row["score"]["joint"] for row in items),
            "rows": items,
        }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {k: v for k, v in values.items() if k != "rows"}
                      for name, values in summary.items() if isinstance(values, dict)}), flush=True)


if __name__ == "__main__":
    main()
