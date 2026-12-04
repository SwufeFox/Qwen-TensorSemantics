"""Run a small Qwen thinking comparison with an offline, source-matched GGUF."""
import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from qwen_bottleneck import SAMPLING, SEED, THINK_TOKENS, panels, select_groups
from train_rule_curriculum import digest, freeze
from tensor_semantics.dataset import compact
from tensor_semantics.model import QWEN, QWEN_REVISION
from tensor_semantics.render import serialize
from tensor_semantics.rule_curriculum import evaluate_rules
from tensor_semantics.scoring import compare, report, score
from tensor_semantics.train import dataset_rows, dump

ENGINE = "b12758"
WEIGHTS = "8d43d974efc48399cb58957ad49c8b26bf5a109c"
WEIGHTS_SHA256 = "217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14"
PORT = 19437
SLOTS = 4


def query(path, payload=None):
    request = Request(f"http://127.0.0.1:{PORT}{path}",
                      data=None if payload is None else compact(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=5 if payload is None else 3600) as response:
        return json.load(response)


def predict(case):
    row, tokenizer, thinking = case
    text = serialize(row) if "input" in row else row["prompt"]
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=thinking)
    rng = int.from_bytes(hashlib.sha256(f'{SEED}:{row["id"]}'.encode()).digest()[:4], "big") & 0x7fffffff
    payload = {key: SAMPLING[key] for key in ("temperature", "top_p", "top_k")}
    payload.update(prompt=prompt, seed=rng, min_p=0., repeat_penalty=1., n_predict=THINK_TOKENS,
                   cache_prompt=False, stop=["<|im_end|>"])
    output = query("/completion", payload)
    raw = output["content"]
    _, closing, answer = raw.partition("</think>") if thinking else ("", "", raw)
    prediction = {"id": row["id"], "decoded": answer if not thinking or closing else "",
                  "thinking_closed": bool(closing), "finish": output["stop_type"],
                  "generated_tokens": output["tokens_predicted"], "seed": rng}
    if "input" in row:
        prediction.update({k: row[k] for k in ("group", "family", "condition", "region")})
        prediction["score"] = score(row, prediction["decoded"])
    return prediction


def subset(data):
    # This CPU panel is fixed independently of prediction outcomes.
    text, tensor, _, _ = panels(*(dataset_rows(data, s) for s in ("train", "dev")))
    return {"canonical": text["canonical"],
            "known_recombinations": select_groups(text["known_recombinations"], 2),
            "unseen_mapping": select_groups(text["unseen_mapping"], 2),
            "given_observed_direction": select_groups(text["given_observed_direction"], 2),
            "visible_endpoints": select_groups(text["visible_endpoints"], 2),
            "tensor_panel": select_groups(tensor, 2)}


def baseline(engine, model, data, tokenizer_path, out, resume):
    from transformers import AutoTokenizer

    if digest(model) != WEIGHTS_SHA256:
        raise ValueError("GGUF differs from the pinned Qwen3.5-4B Q4_K_M artifact")
    version = subprocess.run([str(engine.resolve()), "--version"], check=True, capture_output=True, text=True)
    version = (version.stdout + version.stderr).strip()
    if ENGINE[1:] not in version:
        raise ValueError(f"expected llama.cpp {ENGINE}, got {version}")
    source = str(tokenizer_path) if tokenizer_path else QWEN
    tokenizer = AutoTokenizer.from_pretrained(source, revision=QWEN_REVISION)
    selected = subset(data)
    out.mkdir(parents=True, exist_ok=resume)
    manifest = freeze(selected, out, resume)
    if resume and json.loads((out / "manifest.json").read_text()) != manifest:
        raise ValueError("local baseline panel differs from saved run")
    dump(out / "manifest.json", manifest)
    dump(out / "settings.json", {"weights_repository": "ggml-org/Qwen3.5-4B-GGUF", "weights_revision": WEIGHTS,
           "weights_sha256": WEIGHTS_SHA256, "source_model": QWEN, "source_revision": QWEN_REVISION,
           "engine": version, "max_tokens": THINK_TOKENS, "sampling": SAMPLING, "parallel": SLOTS,
           "data_manifest_sha256": digest(data / "manifest.json")})
    try:
        query("/health")
    except URLError as exc:
        if getattr(exc, "code", None) is not None:
            raise ValueError(f"local inference port {PORT} is already in use") from exc
    else:
        raise ValueError(f"local inference port {PORT} is already in use")
    arguments = [str(engine.resolve()), "-m", str(model.resolve()), "--host", "127.0.0.1", "--port", str(PORT),
                 "--no-webui", "-np", str(SLOTS), "-c", "8192", "-t", "6", "-ngl", "0", "--offline"]
    with (out / "engine.log").open("a" if resume else "x", encoding="utf-8") as log:
        server = subprocess.Popen(arguments, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"llama-server exited with {server.returncode}")
                try:
                    if query("/health")["status"] == "ok":
                        break
                except URLError:
                    pass
                time.sleep(1)
            run_panels(selected, tokenizer, out)
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=30)


def run_panels(selected, tokenizer, out):
    summary, tensor_arms = {}, []
    for thinking in (False, True):
        name = "thinking" if thinking else "direct"
        mode = out / name
        mode.mkdir(exist_ok=True)
        summary[name] = {}
        with ThreadPoolExecutor(max_workers=SLOTS) as pool:
            for panel, rows in selected.items():
                prediction_path = mode / f"{panel}.predictions.jsonl"
                metrics_path = mode / f"{panel}.metrics.json"
                if prediction_path.is_file() and metrics_path.is_file():
                    predictions = [json.loads(line) for line in prediction_path.read_text().splitlines()]
                    if [p["id"] for p in predictions] != [r["id"] for r in rows]:
                        raise ValueError(f"local baseline panel differs: {prediction_path}")
                    summary[name][panel] = json.loads(metrics_path.read_text())
                    if panel == "tensor_panel":
                        tensor_arms.append(predictions)
                    continue
                start = time.monotonic()
                predictions = list(pool.map(predict, ((row, tokenizer, thinking) for row in rows)))
                if panel == "tensor_panel":
                    metrics = report(predictions)
                    tensor_arms.append(predictions)
                else:
                    metrics = evaluate_rules(rows, predictions)
                    metrics.pop("passed")
                metrics["generation"] = {"seconds": time.monotonic() - start,
                                         "generated_tokens": sum(p["generated_tokens"] for p in predictions),
                                         "length": sum(p["finish"] == "limit" for p in predictions),
                                         "thinking_unclosed": sum(thinking and not p["thinking_closed"] for p in predictions)}
                prediction_path.write_bytes("".join(compact(p) + "\n" for p in predictions).encode())
                dump(metrics_path, metrics)
                summary[name][panel] = metrics
                print(f"Qwen local {name} {panel} complete", flush=True)
    summary["tensor_paired"] = compare(*tensor_arms)
    dump(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/core"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    baseline(args.engine, args.model, args.data, args.tokenizer, args.out, args.resume)
