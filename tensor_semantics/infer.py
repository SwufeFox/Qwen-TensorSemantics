"""Run either checkpoint from only observable input and a question."""
import os
from pathlib import Path

import torch

from .dataset import compact, load_rows
from .model import BASE, Model
from .protocol import validate


def infer(checkpoint, source_data, out, device, base_source, batch, max_tokens):
    if batch < 1 or max_tokens < 1:
        raise ValueError("batch and generation token limit must be positive")
    torch.set_num_threads(int(os.environ.get("TSL_THREADS", "4")))
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    key = ckpt["run_key"]
    cfg = key["config"]
    model = Model(key["variant"], device, base_source, cfg["layers"],
                  output_order=cfg.get("output_order", "answer_first"),
                  trend_trace=cfg.get("trend_trace", False),
                  question_last=cfg.get("question_last", False),
                  base=key.get("base", BASE), revision=key["revision"], qwen_nf4=cfg.get("qwen_nf4", False))
    model.restore_parameters(ckpt["weights"])
    rows = load_rows(source_data)
    for row in rows:
        validate(row["input"])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            generations = model.decode([model.encode(r) for r in chunk], max_tokens)
            for j, (r, text) in enumerate(zip(chunk, generations, strict=True)):
                f.write(compact({"id": r.get("id", str(i + j)), "decoded": text}) + "\n")
    return {"variant": key["variant"], "checkpoint_step": ckpt["step"], "rows": len(rows),
            "output": str(out)}
