"""Compare frozen text-only prompts and verbal composition of two rule judgments."""
import argparse
import json
import time
from itertools import product
from pathlib import Path

import torch

from rule_definition_probe import pair_metrics, pair_scores
from tensor_semantics.dataset import compact, load_rows
from tensor_semantics.model import BASE, SUPPORTED_MODELS, Model
from tensor_semantics.rule_curriculum import ROLES, audit_rules, evaluate_rules, score_rule
from tensor_semantics.train import dump
from train_rule_curriculum import digest, freeze

ROOT = Path(__file__).resolve().parents[1]
PROBE = "known_recombinations"
BATCH_SIZE = 24
MAX_NEW_TOKENS = 20
MODELS = (
    ("base-135m", BASE, "base-snapshot", "base.SHA256SUMS", False),
    ("instruct-135m", BASE + "-Instruct", "instruct-snapshot", "rule-curriculum/instruct-snapshot/SHA256SUMS", True),
    ("instruct-360m", "HuggingFaceTB/SmolLM2-360M-Instruct", "instruct-360m-snapshot",
     "rule-curriculum/instruct-360m-snapshot/SHA256SUMS", True),
)
GENERAL_RULE = (
    "Find the direction of x from its description or by comparing its last and first values. "
    "For a question about x, use that direction. For a question about q, q = x keeps the direction of x "
    "and q = 1/x reverses it for positive values. The answer is true if the asked quantity rises.\n"
)
ANSWER_FORMAT = '\nReturn only a JSON object with a Boolean field named answer.\nJSON:'
FORCED_PREFIX = '\n{"answer":'


def variants(rows):
    groups = {group: i for i, group in enumerate(dict.fromkeys(row["group"] for row in rows))}
    numeric = []
    for row in rows:
        index = groups[row["group"]]
        low = 2 + index % 4
        high = low + 1 + index // 4
        start, end = (low, high) if row["state"]["direction"] == "up" else (high, low)
        text = f"The starting value of x is {start}. The ending value of x is {end}."
        direction_line = f"\n{row['surface']['direction']}\n"
        if row["prompt"].count(direction_line) != 1:
            raise ValueError(f"expected exactly one direction sentence for {row['id']}")
        numeric.append(dict(row, prompt=row["prompt"].replace(direction_line, f"\n{text}\n"),
                            surface=dict(row["surface"], direction=text)))
    audit_rules(numeric)
    return {"original": rows, "original_with_rule": [dict(r, prompt=GENERAL_RULE + r["prompt"]) for r in rows],
            "numeric": numeric, "numeric_with_rule": [dict(r, prompt=GENERAL_RULE + r["prompt"]) for r in numeric]}


def render_decisions(up, flip, mode):
    if mode == "booleans":
        return (f"The observed quantity x rises: {str(up).lower()}.\n"
                f"The direction must be reversed for the asked quantity: {str(flip).lower()}.\n"
                "The answer is true exactly when one of the two statements is true. "
                "If both statements have the same value, the answer is false." + ANSWER_FORMAT)
    direction = "UP" if up else "DOWN"
    action = "REVERSE" if flip else "KEEP"
    return (f"Observed direction of x: {direction}.\nAction: {action}.\n"
            "KEEP means use the observed direction. REVERSE means change UP to DOWN or DOWN to UP. "
            "Is the resulting direction UP?" + ANSWER_FORMAT)


def verify_snapshot(path, manifest):
    for line in (ROOT / "records" / manifest).read_text().splitlines():
        expected, name = line.split()
        if digest(path / name) != expected:
            raise ValueError(f"snapshot digest mismatch for {path.name}/{name}")


def boolean_ids(tokenizer):
    prefix = tokenizer.encode(FORCED_PREFIX, add_special_tokens=False)
    ids = []
    for answer in ("false", "true"):
        tokens = tokenizer.encode(FORCED_PREFIX + answer, add_special_tokens=False)
        if tokens[:-1] != prefix:
            raise ValueError(f"expected a single continuation token for {answer}")
        ids.append(tokens[-1])
    return ids


@torch.inference_mode()
def predict(model, prompts, chat):
    if chat:
        prompts = [model.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                       tokenize=False, add_generation_prompt=True)
                   for prompt in prompts]
    candidate_ids = boolean_ids(model.tokenizer)
    results = []
    for start in range(0, len(prompts), BATCH_SIZE):
        batch = prompts[start:start + BATCH_SIZE]
        free = model.decode([model.encode_text(prompt) for prompt in batch], MAX_NEW_TOKENS)
        forced = [model.encode_text(prompt + FORCED_PREFIX) for prompt in batch]
        embeddings, mask = model.inputs(forced)
        positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
        hidden = model.lm.model(inputs_embeds=embeddings, attention_mask=mask, position_ids=positions,
                                use_cache=False).last_hidden_state
        logits = model.lm.lm_head(hidden[:, -1])[:, candidate_ids]
        margins = (logits[:, 1] - logits[:, 0]).tolist()
        results.extend({"decoded": text, "forced_answer": margin > 0, "true_minus_false_logit": margin}
                       for text, margin in zip(free, margins, strict=True))
    return results


def write_rows(path, rows):
    path.write_bytes("".join(compact(row) + "\n" for row in rows).encode())
    return digest(path)


def score_predictions(rows, predictions):
    results = {}
    for mode in ("free", "forced"):
        scored = [{"id": row["id"], "decoded": pred["decoded"] if mode == "free"
                   else compact({"answer": pred["forced_answer"]})}
                  for row, pred in zip(rows, predictions, strict=True)]
        report = evaluate_rules(rows, scored)
        pairs = pair_scores(rows, scored)
        results[mode] = {"overall": report["overall"], "groups": report["groups"], "flips": report["flips"],
                         "definition_pairs": {role: pair_metrics([p for key, p in pairs.items() if key[2] == role])
                                              for role in ROLES}}
    return results


def apply_decisions(model, chat, rows, readouts, out):
    outcomes = {}
    prior_bits = [(row["observed_up"], row["apply_inverse"]) for row in readouts]
    given_bits = [(row["state"]["direction"] == "up",
                   row["state"]["role"] == "target" and row["state"]["mapping"] == "inverse") for row in rows]
    bits = tuple(product((False, True), repeat=2))
    for mode in ("booleans", "keep_reverse"):
        prompts = [render_decisions(up, flip, mode) for up, flip in bits]
        predictions = predict(model, prompts, chat)
        given = dict(zip(bits, predictions, strict=True))
        truth_cases = []
        for (up, flip), prompt, pred in zip(bits, prompts, predictions, strict=True):
            state = {"direction": "up" if up else "down", "mapping": "inverse" if flip else "identity", "role": "target"}
            score = score_rule({"state": state}, pred["decoded"])
            truth_cases.append({"observed_up": up, "apply_inverse": flip, "expected_answer": up != flip,
                                "prompt": prompt, **pred, "free_valid": score["json"], "free_correct": score["answer"]})
        sha256 = write_rows(out / f"{mode}.truth-table.jsonl", truth_cases)
        outcomes[mode] = {
            "four_distinct_prompts": {"n": 4, "free_json": sum(c["free_valid"] for c in truth_cases),
                                      "free_correct": sum(c["free_correct"] for c in truth_cases),
                                      "forced_correct": sum(c["forced_answer"] == c["expected_answer"] for c in truth_cases)},
            "correct_bits": score_predictions(rows, [given[b] for b in given_bits]),
            "previous_heads": score_predictions(rows, [given[b] for b in prior_bits]),
            "truth_table_sha256": sha256,
        }
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readout-run", type=Path, required=True)
    parser.add_argument("--snapshots", type=Path, required=True, help="directory containing the verified snapshots")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    prior = json.loads((args.readout_run / "summary.json").read_text())
    prior_manifest = json.loads((args.readout_run / "manifest.json").read_text())
    source = args.readout_run / f"{PROBE}.jsonl"
    readout_path = args.readout_run / f"{PROBE}.readouts.jsonl"
    prior_result = prior["splits"][PROBE]
    if (prior["status"] != "complete" or digest(source) != prior_manifest[PROBE]["sha256"]
            or digest(readout_path) != prior_result["composed"]["readouts_sha256"]):
        raise ValueError("prior comparison rows or readouts did not verify")
    rows, readouts = load_rows(source), load_rows(readout_path)
    if [r["id"] for r in rows] != [r["id"] for r in readouts]:
        raise ValueError("readouts do not match the frozen row order")
    prompts = variants(rows)
    args.out.mkdir(parents=True)
    dump(args.out / "manifest.json", freeze(prompts, args.out, False))
    summary = {"status": "running", "from_row_sha256": digest(source), "previous_readouts_sha256": digest(readout_path),
               "num_threads": 4, "max_new_tokens": MAX_NEW_TOKENS, "batch_size": BATCH_SIZE, "torch": str(torch.__version__),
               "references": {"trained_free": prior_result["free"], "previous_program_xor": prior_result["composed"]},
               "models": {}}
    torch.set_num_threads(summary["num_threads"])
    for name, base, directory, hashes, chat in MODELS:
        out = args.out / name
        out.mkdir()
        snapshot = args.snapshots / directory
        verify_snapshot(snapshot, hashes)
        spec = {"base": base, "revision": SUPPORTED_MODELS[base]}
        model = Model("A", "cpu", snapshot, **spec).requires_grad_(False).eval()
        result = {"model_spec": spec, "prompt_format": "native_user_chat" if chat else "plain_completion", "conditions": {}}
        for condition, items in prompts.items():
            predicted = predict(model, [r["prompt"] for r in items], chat)
            sha = write_rows(out / f"{condition}.predictions.jsonl",
                             [dict(p, id=r["id"]) for r, p in zip(items, predicted, strict=True)])
            scores = score_predictions(items, predicted)
            result["conditions"][condition] = {**scores, "predictions_sha256": sha}
            f, c = (scores[mode]["overall"] for mode in ("free", "forced"))
            print(f"{name} {condition}: free {f['answer']}/{f['n']}, JSON {f['json']}/{f['n']}, forced {c['answer']}/{c['n']}", flush=True)
        result["decision_formats"] = apply_decisions(model, chat, rows, readouts, out)
        summary["models"][name] = result
        dump(args.out / "summary.json", summary)
        del model
    summary.update(status="complete", elapsed_seconds=time.monotonic() - start)
    dump(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
