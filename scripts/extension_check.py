"""CPU-only vector and composed-expression integration check with real weights."""
import argparse
import json
from pathlib import Path

import torch

from tensor_semantics.dataset import compact, records
from tensor_semantics.model import Model
from tensor_semantics.scoring import score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    rows = [r for r in records("extension", {"train": 1}) if r["family"] != "primitive"]
    assert all(score(r, compact(r["target"]))["joint"] for r in rows)
    result = {"scope": "one CPU engineering update; extension training not_run", "variants": {}}
    for variant in ("A", "B"):
        torch.manual_seed(741)
        model = Model(variant, "cpu", a.source, layers=4)
        enc = [model.encode(r, supervised=True) for r in rows]
        max_perm_error = None
        if variant == "B":
            assert enc[0].ids == enc[1].ids
            with torch.no_grad():
                original, _ = model.inputs(enc[:1])
                permuted, _ = model.inputs(enc[1:2])
                max_perm_error = (original - permuted).abs().max().item()
                torch.testing.assert_close(original, permuted, atol=1e-6, rtol=1e-6)
                together, _ = model.inputs(enc[:2])
                batch_lane_error = (together[0] - together[1]).abs().max().item()
                torch.testing.assert_close(together[0], together[1], atol=1e-5, rtol=1e-5)
        opt = torch.optim.AdamW(model.trainable().values(), lr=0.00035)
        opt.zero_grad()
        loss = model.loss(enc)
        loss.backward()
        first = next(iter(model.trainable().values()))
        old = first.detach().clone()
        grad = sum(p.grad.abs().sum().item() for p in model.numeric.parameters()) if model.numeric else None
        assert torch.isfinite(loss) and (grad is None or grad > 0)
        opt.step()
        assert not torch.equal(old, first)
        decoded = model.decode([model.encode(r) for r in rows], 36)
        result["variants"][variant] = {"loss": loss.item(), "numeric_gradient_l1": grad,
                                        "max_permutation_embedding_error": max_perm_error,
                                        "max_batched_embedding_error": batch_lane_error if variant == "B" else None,
                                        "decode": [{"id": r["id"], "decoded": t, "score": score(r, t)}
                                                   for r, t in zip(rows, decoded, strict=True)]}
    a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
