"""Separate Qwen text reasoning, value access, and native decoding on train/dev only."""
import argparse
import json
import platform
import random
import time
from pathlib import Path

import torch
import transformers

from qwen_readout import labels, readout, trend_rows
from rule_wording_recombination import design
from train_rule_curriculum import digest, freeze
from tensor_semantics.dataset import compact
from tensor_semantics.model import Model, QWEN, QWEN_REVISION
from tensor_semantics.protocol import cell, field, number
from tensor_semantics.render import serialize
from tensor_semantics.rule_curriculum import evaluate_rules
from tensor_semantics.scoring import compare, report, score
from tensor_semantics.tasks import endpoint_refs
from tensor_semantics.train import dataset_rows, dump

SEED = 741
THINK_TOKENS = 1536
DECODE_BATCH = 16
SAMPLING = {"do_sample": True, "temperature": .6, "top_p": .95, "top_k": 20}


def select_groups(rows, n):
    groups = sorted({r["group"] for r in rows})
    selected = set(random.Random(SEED).sample(groups, n))
    return [r for r in rows if r["group"] in selected]


def assisted_text(rows, *, supply_direction):
    """Provide either public endpoints or their observed direction as an explicit intervention."""
    assisted = []
    for row in rows:
        inp, query = row["input"], row["query"]
        definition = field(inp, query["field"])
        direction = "up" if labels(row)[0] else "down"
        if supply_direction:
            observation = "The observed measure x " + ("rose" if direction == "up" else "fell") + "."
        else:
            first, last = (number(cell(inp, *ref)) for ref in endpoint_refs(query))
            observation = f"The observed measure x was {first} at the first time and {last} at the last time."
        prompt = (f"All values are positive. {observation} {definition['definition']} {row['question']} "
                  'Respond only with JSON {"answer":true} or {"answer":false}.')
        assisted.append({"id": row["id"], "group": row["group"], "split": "dev", "prompt": prompt,
                         "state": {"direction": direction, "mapping": definition["mapping"],
                                   "role": query["kind"]}})
    return assisted


def panels(train, dev):
    rule_rows, _, _ = design()
    text = {name: rule_rows[name] for name in ("canonical", "known_recombinations")}
    for axis in ("direction", "mapping", "question"):
        name = "unseen_" + axis
        text[name] = select_groups(rule_rows[name], 4)
    tensor_panel = [r for r in select_groups(dev, 12) if (
        r["condition"].startswith("quad_") or r["condition"] in {"masked", "aligned", "shuffled", "base", "unit"})]
    assistance = select_groups(trend_rows(tensor_panel), 6)
    text["visible_endpoints"] = assisted_text(assistance, supply_direction=False)
    text["given_observed_direction"] = assisted_text(assistance, supply_direction=True)
    return text, tensor_panel, select_groups(trend_rows(train), 48), trend_rows(dev)


def decode_final(tokenizer, ids, thinking, cap):
    eos = tokenizer.eos_token_id
    end = ids.index(eos) if eos in ids else len(ids)
    tokens = ids[:end]
    finish = "eos" if end < len(ids) else "length" if len(ids) == cap else "stopped"
    think_tokens = 0
    if thinking:
        close = tokenizer.convert_tokens_to_ids("</think>")
        if close not in tokens:
            return {"decoded": "", "finish": finish, "thinking_closed": False,
                    "thinking_tokens": len(tokens), "generated_tokens": end}
        delimiter = tokens.index(close)
        think_tokens = delimiter
        tokens = tokens[delimiter + 1:]
    return {"decoded": tokenizer.decode(tokens, skip_special_tokens=True), "finish": finish,
            "thinking_closed": thinking, "thinking_tokens": think_tokens, "generated_tokens": end}


@torch.inference_mode()
def generate(model, rows, prompts, output, thinking):
    tokenizer = model.tokenizer
    examples = []
    for prompt in prompts:
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=thinking)
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        examples.append(model._example(ids, [], None))
    torch.manual_seed(SEED)
    predictions = []
    with output.open("x", encoding="utf-8") as stream:
        for start in range(0, len(examples), DECODE_BATCH):
            emb, mask = model.inputs(examples[start:start + DECODE_BATCH])
            tokens = model.lm.generate(inputs_embeds=emb, attention_mask=mask, pad_token_id=model.pad,
                                       eos_token_id=model.eos, max_new_tokens=THINK_TOKENS, **SAMPLING)
            batch = rows[start:start + DECODE_BATCH]
            for row, ids in zip(batch, tokens.tolist(), strict=True):
                prediction = {"id": row["id"], **decode_final(tokenizer, ids, thinking, THINK_TOKENS)}
                if "input" in row:
                    prediction.update({name: row[name] for name in ("group", "family", "region", "condition")})
                    prediction["score"] = score(row, prediction["decoded"])
                predictions.append(prediction)
                stream.write(compact(prediction) + "\n")
            stream.flush()
    return predictions


def zero_shot(model, text, tensor, out):
    model.eval()
    matrix = {}
    tensor_predictions = []
    for thinking in (False, True):
        mode = "thinking" if thinking else "direct"
        mode_root = out / mode
        mode_root.mkdir()
        matrix[mode] = {}
        selected = {**text, "tensor_panel": tensor}
        for name, rows in selected.items():
            is_tensor = name == "tensor_panel"
            prompts = [serialize(row) if is_tensor else row["prompt"] for row in rows]
            began = time.monotonic()
            predictions = generate(model, rows, prompts, mode_root / f"{name}.predictions.jsonl", thinking)
            metrics = report(predictions) if is_tensor else evaluate_rules(rows, predictions)
            if is_tensor:
                tensor_predictions.append(predictions)
            else:
                metrics.pop("passed")  # These diagnostic groups do not use the historical curriculum gate.
            metrics["generation"] = {"n": len(predictions), "length": sum(p["finish"] == "length" for p in predictions),
                                     "thinking_unclosed": sum(thinking and not p["thinking_closed"] for p in predictions),
                                     "generated_tokens": sum(p["generated_tokens"] for p in predictions),
                                     "seconds": time.monotonic() - began}
            matrix[mode][name] = metrics
            dump(mode_root / f"{name}.metrics.json", metrics)
            print(f"Qwen diagnostic {mode} {name} complete", flush=True)
    matrix["tensor_paired"] = compare(*tensor_predictions)
    return matrix


def checkpoint(root, record, arm, data_hash):
    path = root / f"pilot-{arm}" / "checkpoint.pt"
    expected = record["stages"]["pilot/dev"]["arms"][arm]
    if digest(path) != expected["checkpoint_sha256"]:
        raise ValueError(f"Qwen {arm} checkpoint differs from the audited L4 artifact")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    key = saved["run_key"]
    if ((key["base"], key["revision"], key["variant"], key["data_manifest"], saved["step"]) !=
            (QWEN, QWEN_REVISION, arm, data_hash, record["scale"]["common_steps"])
            or key["config"]["qwen_nf4"] or key["config"]["layers"] != 4):
        raise ValueError(f"unexpected Qwen {arm} source checkpoint configuration")
    return saved["weights"]


def diagnostics(data, checkpoints, source_record, out, model_source):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("Qwen checkpoint diagnostics require a native BF16 CUDA GPU")
    torch.set_num_threads(4)
    began = time.monotonic()
    source_record = json.loads(source_record.read_text())
    data_hash = digest(data / "manifest.json")
    if source_record["source_data_manifest_sha256"] != data_hash:
        raise ValueError("expected the same frozen core manifest as the source checkpoints")
    train, dev = (dataset_rows(data, split) for split in ("train", "dev"))
    text, tensor, probe_train, probe_dev = panels(train, dev)
    if {r["group"] for r in probe_train} & {r["group"] for r in probe_dev}:
        raise ValueError("readout groups must be disjoint")
    out.mkdir(parents=True)
    dump(out / "panel_manifest.json", freeze({**text, "tensor_panel": tensor}, out, False))
    dump(out / "readout_manifest.json", {"train": [r["id"] for r in probe_train],
                                         "dev": [r["id"] for r in probe_dev]})
    settings = {"base": QWEN, "revision": QWEN_REVISION, "data_manifest_sha256": data_hash,
                "checkpoint_sha256": {arm: source_record["stages"]["pilot/dev"]["arms"][arm]["checkpoint_sha256"]
                                      for arm in ("A", "B")},
                "generation": {"seed": SEED, "batch_size": DECODE_BATCH, "max_new_tokens": THINK_TOKENS, **SAMPLING},
                "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
                "transformers": transformers.__version__, "python": platform.python_version(), "dtype": "bfloat16"}
    dump(out / "settings.json", settings)
    results = {}
    torch.manual_seed(SEED)
    a = Model("A", "cuda", model_source, base=QWEN, revision=QWEN_REVISION)
    a.restore_parameters(checkpoint(checkpoints, source_record, "A", data_hash))
    probe_out = out / "readouts"
    probe_out.mkdir()
    work = probe_out / "trained_A"
    work.mkdir()
    results["trained_A"] = readout(a, probe_train, probe_dev, work)
    print("Qwen diagnostic trained_A readout complete", flush=True)
    del a
    torch.cuda.empty_cache()
    b = Model("B", "cuda", model_source, base=QWEN, revision=QWEN_REVISION)
    b.restore_parameters(checkpoint(checkpoints, source_record, "B", data_hash))
    for name, removed in (("trained_B", False), ("B_without_slots", True)):
        work = probe_out / name
        work.mkdir()
        results[name] = readout(b, probe_train, probe_dev, work, remove_slots=removed)
        print(f"Qwen diagnostic {name} readout complete", flush=True)
    updates = [p for name, p in b.trainable().items() if ".lora_B." in name]
    if not updates:
        raise ValueError("missing trained language adapters")
    with torch.no_grad():
        for update in updates:
            update.zero_()
    work = probe_out / "B_without_lora"
    work.mkdir()
    results["B_without_lora"] = readout(b, probe_train, probe_dev, work)
    print("Qwen diagnostic B_without_lora readout complete", flush=True)
    dump(out / "readouts.json", results)
    del b, updates
    torch.cuda.empty_cache()
    a = Model("A", "cuda", model_source, base=QWEN, revision=QWEN_REVISION)
    matrix = zero_shot(a, text, tensor, out)
    dump(out / "zero-shot.json", matrix)
    dump(out / "decision.json", {"status": "diagnostics_complete", "dev": "diagnostic_only", "test": "sealed",
                                  "worker_seconds": time.monotonic() - began})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--source-record", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    diagnostics(args.data, args.checkpoints, args.source_record, args.out, args.source)
