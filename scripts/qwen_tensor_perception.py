"""Test whether Qwen reads a relationship between two channels on the tensor's time axis."""
from dataclasses import dataclass
from itertools import combinations
from math import isfinite
from random import Random
from statistics import fmean

import torch
from torch.nn.functional import softplus

from scripts.qwen_market_preflight import LOOKBACK
from scripts.qwen_market_ranker import encode_window

MIN_SHARED = 48
PERCEPTION_STRIDE = 5


@dataclass
class CorrelationPair:
    anchors: tuple[str, str]
    question: str
    positive: list
    negative: list


def correlation_pair(window, assets, rng):
    """Align or reverse one channel's ranks over dates observed in both channels."""
    channels = list(range(len(assets)))
    rng.shuffle(channels)
    for anchor, partner in combinations(channels, 2):
        shared = [i for i, (_, row) in enumerate(window) if row[anchor] is not None and row[partner] is not None]
        if len(shared) < MIN_SHARED:
            continue
        by_anchor = sorted(shared, key=lambda i: window[i][1][anchor])
        values = sorted(window[i][1][partner] for i in shared)
        if values[0] == values[-1] or window[by_anchor[0]][1][anchor] == window[by_anchor[-1]][1][anchor]:
            continue
        positive = [(day, list(row)) for day, row in window]
        negative = [(day, list(row)) for day, row in window]
        for i, aligned, reversed_value in zip(by_anchor, values, reversed(values), strict=True):
            positive[i][1][partner] = aligned
            negative[i][1][partner] = reversed_value
        anchors = (assets[anchor], assets[partner])
        question = (f"Over the dates with reported returns for both {anchors[0]} and {anchors[1]}, "
                    "is their Spearman rank correlation positive?")
        return CorrelationPair(anchors, question, positive, negative)
    return None


def perception_ends(row_count):
    return range(LOOKBACK - 1, row_count, PERCEPTION_STRIDE)


def _encoded_pairs(tokenizer, frame, rows, assets, center, scale, *, use_blocks, seed, ends):
    for end in ends:
        day = rows[end][0].isoformat()
        window = rows[end - LOOKBACK + 1:end + 1]
        pair = correlation_pair(window, assets, Random(f"{seed}:{day}"))
        if pair is None:
            continue
        def encode(dated_values):
            return encode_window(tokenizer, frame, dated_values, assets, center, scale,
                                 use_blocks=use_blocks, question=pair.question)
        yield day, pair.anchors, encode(pair.positive), encode(pair.negative)


def train_perception(model, tokenizer, frame, rows, assets, center, scale, *, steps, seed, optimizer,
                     max_grad_norm, alignment_steps=0):
    """Use paired supervision, with optional connector and head updates before joint tuning."""
    ends = list(perception_ends(len(rows)))
    if steps < 1 or not ends:
        raise ValueError("positive steps and at least one complete perception window are required")
    if not 0 <= alignment_steps <= steps:
        raise ValueError("alignment steps must be between zero and the total steps")
    rng = Random(seed)
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    parameters = list(trainable.values())
    alignment_parameters = [p for name, p in trainable.items() if not name.startswith("lm.")]
    history = []
    first_norms = first_gradient = None
    model.train()
    while len(history) < steps:
        before = len(history)
        examples = _encoded_pairs(tokenizer, frame, rows, assets, center, scale, use_blocks=model.projector is not None,
                                  seed=seed, ends=rng.sample(ends, len(ends)))
        for day, anchors, positive, negative in examples:
            alignment = len(history) < alignment_steps
            active = alignment_parameters if alignment else parameters
            first = not history
            if first and model.projector is not None:
                first_norms = model.numeric_norm_stats(positive)
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for example, sign in ((positive, -1), (negative, 1)):
                loss = softplus(sign * model(example)[0]) / 2
                value = loss.item()
                if not isfinite(value):
                    raise RuntimeError(f"nonfinite perception loss on {day}")
                loss.backward(inputs=active)
                losses.append(value)
            if first and model.arm == "trained-block":
                first_gradient = sum(p.grad.abs().sum().item() for p in model.projector.parameters() if p.grad is not None)
                if not isfinite(first_gradient) or first_gradient <= 0:
                    raise RuntimeError("trained-block projector received no finite nonzero gradient")
            norm = torch.nn.utils.clip_grad_norm_(active, max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            history.append({"step": len(history) + 1, "decision": day, "assets": anchors,
                            "stage": "alignment" if alignment else "joint",
                            "input_tokens": [len(positive.ids), len(negative.ids)],
                            "loss": sum(losses), "gradient_norm": norm.item()})
            if len(history) == steps:
                break
        if before == len(history):
            raise ValueError("no window has two nonconstant channels with sufficient shared observations")
    optimizer.zero_grad(set_to_none=True)
    return {"history": history, "first_numeric_norms": first_norms, "first_numeric_gradient_l1": first_gradient}


@torch.inference_mode()
def evaluate_perception(model, tokenizer, frame, rows, assets, center, scale, *, seed, limit=None):
    """Measure score ordering and joint correctness under the same visible metadata."""
    model.eval()
    audit = []
    ends = perception_ends(len(rows))
    examples = _encoded_pairs(tokenizer, frame, rows, assets, center, scale, use_blocks=model.projector is not None,
                              seed=seed, ends=ends)
    for day, anchors, positive, negative in examples:
        high, low = model(positive)[0].item(), model(negative)[0].item()
        if not isfinite(high) or not isfinite(low):
            raise RuntimeError(f"nonfinite perception score on {day}")
        audit.append({"decision": day, "assets": anchors, "positive_score": high, "negative_score": low,
                      "positive_correct": high > 0, "negative_correct": low <= 0,
                      "paired_correct": high > 0 >= low, "correct_order": high > low,
                      "input_tokens": [len(positive.ids), len(negative.ids)]})
        if len(audit) == limit:
            break
    if not audit:
        raise ValueError("no eligible development pair")
    return audit, {"pairs": len(audit), "window_count": len(ends), "limit": limit,
                   "positive_accuracy": fmean(row["positive_correct"] for row in audit),
                   "negative_accuracy": fmean(row["negative_correct"] for row in audit),
                   "paired_accuracy": fmean(row["paired_correct"] for row in audit),
                   "paired_order_accuracy": fmean(row["correct_order"] for row in audit)}
