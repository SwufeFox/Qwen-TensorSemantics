"""Read small, independently supervised heads from fixed Qwen checkpoints."""
import random
from contextlib import contextmanager
from dataclasses import replace

import torch
from torch.nn.functional import linear

from tensor_semantics.dataset import compact
from tensor_semantics.protocol import cell, field
from tensor_semantics.tasks import endpoint_refs
from tensor_semantics.train import dump

LABELS = ("observed_up", "apply_inverse", "answer")
CASES = ("quad_0_identity", "quad_0_inverse", "quad_1_identity", "quad_1_inverse")
RIDGE = .01


def trend_rows(rows):
    return [r for r in rows if r["family"] in {"joint", "observed"} and r["condition"] in CASES]


def observed_up(row):
    first, last = (cell(row["input"], *ref) for ref in endpoint_refs(row["query"]))
    if first is None or last is None or first == last:
        raise ValueError("trend diagnostic requires visible, unequal endpoints")
    return last > first


def labels(row):
    query = row["query"]
    inverse = field(row["input"], query["field"])["mapping"] == "inverse"
    applied = query["kind"] == "target" and inverse
    direction = observed_up(row)
    answer = direction != applied
    if row["target"]["answer"] is not answer:
        raise ValueError("trend labels disagree with the visible-input oracle")
    return direction, applied, answer


def answer_tokens(tokenizer):
    """Find the common prefix before the two single-token Boolean choices."""
    prefix = tokenizer.encode('{"answer":', add_special_tokens=False)
    encodings = [tokenizer.encode('{"answer":' + word + ',', add_special_tokens=False)
                 for word in ("false", "true")]
    if any(tokens[:len(prefix)] != prefix for tokens in encodings):
        raise ValueError("JSON Boolean alternatives have different prefixes")
    choices = [tokens[len(prefix)] for tokens in encodings]
    if choices[0] == choices[1] or any(
        tokenizer.decode([choice], skip_special_tokens=False) != word
        for choice, word in zip(choices, ("false", "true"), strict=True)
    ):
        raise ValueError("expected one Qwen token per Boolean alternative")
    return prefix, choices


def assert_numeric_pairs(rows, examples):
    by_case = {(r["group"], r["family"], r["condition"]): ex for r, ex in zip(rows, examples, strict=True)}
    for (group, family, case), ex in by_case.items():
        if not case.startswith("quad_0_"):
            continue
        other = by_case[group, family, case.replace("quad_0_", "quad_1_")]
        left = [slot for _, slot in ex.slots]
        right = [slot for _, slot in other.slots]
        if (ex.ids != other.ids or [p for p, _ in ex.slots] != [p for p, _ in other.slots]
                or not left or left != right[::-1] or left == right):
            raise ValueError("B numeric reversal does not isolate numeric slots")


@torch.inference_mode()
def states(model, rows, batch_size, *, remove_slots=False, check_pairs=False):
    """Read the last prompt state before and after the four adapted layers."""
    model.eval()
    prefix, choices = answer_tokens(model.tokenizer)
    examples = [model.encode(r) for r in rows]
    with_value_slots = bool(examples[0].slots) and not remove_slots
    if check_pairs:
        assert_numeric_pairs(rows, examples)
    traces = {"before_adapters": [], "final": []}
    if with_value_slots:
        traces["numeric_slots_before_adapters"] = []
        traces["numeric_slots_final"] = []
    margins = []
    head_weights = model.lm.lm_head.weight[choices].float()
    trunk = model.lm.model
    adapted_layers = [i for i, layer in enumerate(trunk.layers) if any(p.requires_grad for p in layer.parameters())]
    if not adapted_layers or adapted_layers[0] == 0:
        raise ValueError("expected frozen layers before Qwen adapters")
    for start in range(0, len(rows), batch_size):
        batch = examples[start:start + batch_size]
        examples_with_prefix = [replace(ex, ids=ex.ids + prefix, slots=[] if remove_slots else ex.slots)
                                for ex in batch]
        embeddings, mask = model.inputs(examples_with_prefix, training=True)
        previous = []
        # Keeping only one intermediate tensor avoids retaining every Qwen block output.
        with saved_layer(trunk.layers[adapted_layers[0] - 1], previous):
            final = trunk(inputs_embeds=embeddings, attention_mask=mask, use_cache=False).last_hidden_state
        index = torch.arange(len(batch), device=model.device)
        last_prompt = torch.tensor([len(ex.ids) - 1 for ex in batch], device=model.device)
        if with_value_slots:
            positions = torch.tensor([[ex.slots[0][0], ex.slots[-1][0]] for ex in batch], device=model.device)
        for name, hidden in zip(("before_adapters", "final"), (previous[0], final), strict=True):
            traces[name].append(hidden[index, last_prompt].float().cpu())
            if with_value_slots:
                traces["numeric_slots_" + name].append(hidden[index[:, None], positions].float().cpu())
        logits = linear(final[index, last_prompt + len(prefix)].float(), head_weights)
        margins.extend((logits[:, 1] - logits[:, 0]).tolist())
    return {k: torch.cat(parts) for k, parts in traces.items()}, margins


@contextmanager
def saved_layer(layer, captured):
    hook = layer.register_forward_hook(lambda _layer, _args, hidden: captured.append(hidden))
    try:
        yield
    finally:
        hook.remove()


def ridge(train, targets, dev):
    """Centered dual ridge with a fixed penalty, fit using train groups only."""
    train, targets, dev = train.double(), targets.double(), dev.double()
    center = train.mean(0)
    train = train - center
    scale = train.square().sum(dim=1).mean().clamp_min(1e-12).sqrt()
    train, dev = train / scale, (dev - center) / scale
    offset = targets.mean(0)
    gram = train @ train.T
    gram.diagonal().add_(RIDGE)
    return (dev @ train.T) @ torch.linalg.solve(gram, targets - offset) + offset


def score_trends(rows, predictions):
    truth = dict(zip((r["id"] for r in rows), map(labels, rows), strict=True))
    by_case = {(r["group"], r["family"], r["condition"]): r["id"] for r in rows}
    result = {}
    fields = next(iter(predictions.values())).keys()
    for column, name in enumerate(LABELS):
        if name in fields:
            result[name] = {"correct": sum(predictions[key][name] == value[column] for key, value in truth.items()),
                            "n": len(truth)}
    if "observed_up" in result:
        result["composed_answer"] = {"correct": sum((row["observed_up"] != row["apply_inverse"]) == truth[key][2]
                                                    for key, row in predictions.items()), "n": len(truth)}
    groups = sorted({r["group"] for r in rows})
    answer_correct = {key: p["answer"] == truth[key][2] for key, p in predictions.items()}
    result["target_quad"] = {
        "correct": sum(all(answer_correct[by_case[group, "joint", case]] for case in CASES) for group in groups),
        "n": len(groups),
    }
    contrasts = {
        "numeric_flip": [("joint", CASES[0], "joint", CASES[2]), ("joint", CASES[1], "joint", CASES[3])],
        "definition_flip": [("joint", CASES[0], "joint", CASES[1]), ("joint", CASES[2], "joint", CASES[3])],
        "question_flip": [("joint", case, "observed", case) for case in (CASES[1], CASES[3])],
    }
    for name, pairs in contrasts.items():
        outcomes = []
        for group in groups:
            for left, a, right, b in pairs:
                ia, ib = by_case[group, left, a], by_case[group, right, b]
                p, q = predictions[ia], predictions[ib]
                outcomes.append((p["answer"] == truth[ia][2] and q["answer"] == truth[ib][2],
                                 p["answer"] != q["answer"], abs(p["answer_margin"] - q["answer_margin"])))
        result[name] = {"both_correct": sum(a for a, _, _ in outcomes), "prediction_flips": sum(b for _, b, _ in outcomes),
                        "mean_absolute_margin_shift": sum(c for _, _, c in outcomes) / len(outcomes), "n": len(outcomes)}
    return result


def readout(model, train, dev, out, *, remove_slots=False):
    fit, _ = states(model, train, 12, remove_slots=remove_slots)
    probe, margins = states(model, dev, 12, remove_slots=remove_slots,
                            check_pairs=model.numeric is not None)
    truth = torch.tensor([labels(r) for r in train], dtype=torch.float64)
    shuffled = list(truth[:, 0].tolist())
    random.Random(741).shuffle(shuffled)
    fit_labels = torch.column_stack((truth, torch.tensor(shuffled, dtype=torch.float64)))
    results = {}
    for level in ("before_adapters", "final"):
        estimates = ridge(fit[level], fit_labels, probe[level]) - .5
        predictions = {}
        for row, (observed, flip, answer, control) in zip(dev, estimates.tolist(), strict=True):
            predictions[row["id"]] = {"observed_up": observed > 0, "apply_inverse": flip > 0,
                                      "answer": answer > 0, "answer_margin": answer,
                                      "permuted_observed_up": control > 0}
        results[level] = score_trends(dev, predictions)
        results[level]["permuted_observed_up"] = {
            "correct": sum(predictions[r["id"]]["permuted_observed_up"] == observed_up(r) for r in dev), "n": len(dev)}
        (out / f"{level}.jsonl").write_text("".join(compact({"id": r["id"], **predictions[r["id"]]}) + "\n" for r in dev),
                                           encoding="utf-8")
    vocabulary = {r["id"]: {"answer": margin > 0, "answer_margin": margin} for r, margin in zip(dev, margins, strict=True)}
    # Vocabulary scoring has no component heads and therefore only an answer prediction.
    results["restricted_boolean"] = score_trends(dev, vocabulary)
    (out / "restricted_boolean.jsonl").write_text("".join(compact({"id": r["id"], **vocabulary[r["id"]]}) + "\n" for r in dev),
                                                  encoding="utf-8")
    if "numeric_slots_final" in probe:
        def endpoint_values(rows):
            return torch.tensor([[float(cell(r["input"], *ref)) for ref in endpoint_refs(r["query"])]
                                 for r in rows], dtype=torch.float64)

        train_values, dev_values = endpoint_values(train), endpoint_values(dev)
        for level in ("numeric_slots_before_adapters", "numeric_slots_final"):
            prediction = ridge(fit[level].flatten(end_dim=1), train_values.flatten(),
                               probe[level].flatten(end_dim=1)).reshape(-1, 2)
            results[level] = {"values": dev_values.numel(), "mae": (prediction - dev_values).abs().mean().item(),
                              "direction_correct": ((prediction[:, 1] > prediction[:, 0]) ==
                                                    (dev_values[:, 1] > dev_values[:, 0])).sum().item(),
                              "rows": len(dev)}
            (out / f"{level}.jsonl").write_text("".join(compact({"id": r["id"], "values": values}) + "\n"
                                                       for r, values in zip(dev, prediction.tolist(), strict=True)),
                                               encoding="utf-8")
    dump(out / "metrics.json", results)
    return results
