"""Evaluate tensor grounding with Qwen's full-vocabulary next-token decision."""

import json
from collections import defaultdict
from contextlib import nullcontext
from math import isfinite
from pathlib import Path

import numpy as np
import torch

from scripts.qwen_sense_data import TASKS, question_for


MODES = ("tensor", "blank")


def _fraction(count, total):
    return count / total if total else None


def _decisions(model, values, names, questions, *, blank):
    logits = model(values, names, questions, blank=blank)
    winning_scores, winning_ids = logits.max(dim=-1)
    scores = torch.stack((winning_scores, logits[:, model.true_id], logits[:, model.false_id]), dim=1)
    rows = []
    for token, (winning, true, false) in zip(winning_ids.tolist(), scores.tolist(), strict=True):
        if not all(map(isfinite, (winning, true, false))):
            raise ValueError("nonfinite next-token score in tensor QA evaluation")
        valid = token in (model.true_id, model.false_id)
        # Match full-vocabulary argmax tie breaking when restricting to the two native IDs.
        choice = true > false or (true == false and model.true_id < model.false_id)
        rows.append({"argmax_id": token, "argmax_logit": winning, "true_logit": true,
                     "false_logit": false, "margin": true - false, "invalid": not valid,
                     "prediction": token == model.true_id if valid else None,
                     "choice_prediction": choice})
    return rows


def _pairs(groups, mode):
    complete = eligible = strict = ordered = choice_strict = tied = 0
    for members in groups.values():
        if len(members) != 2 or members[0]["variant"] == members[1]["variant"]:
            continue
        complete += 1
        first, second = members
        if first["gold"] == second["gold"]:
            continue
        eligible += 1
        pos, neg = (first[mode], second[mode]) if first["gold"] else (second[mode], first[mode])
        strict += pos["correct"] and neg["correct"]
        choice_strict += pos["choice_correct"] and neg["choice_correct"]
        ordered += pos["margin"] > neg["margin"]
        tied += pos["margin"] == neg["margin"]
    return {"groups": len(groups), "complete": complete, "incomplete": len(groups) - complete,
            "non_opposite": complete - eligible, "eligible": eligible,
            "coverage": _fraction(eligible, len(groups)), "strict_correct": strict,
            "strict_accuracy": _fraction(strict, eligible), "choice_strict_correct": choice_strict,
            "choice_strict_accuracy": _fraction(choice_strict, eligible), "ordered": ordered,
            "tied": tied, "ordering_accuracy": _fraction(ordered, eligible)}


def _panel(model, samples, *, batch_size, device, wording, render_question, panel, audit):
    groups = {task: defaultdict(list) for task in TASKS}
    conflicting = 0
    both = dict.fromkeys(MODES, 0)
    both_choice = dict.fromkeys(MODES, 0)
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        values = torch.as_tensor(np.stack([sample.values for sample in batch]), device=device)
        names = [sample.names for sample in batch]
        batch_records = [[] for _ in batch]
        for index, task in enumerate(TASKS):
            questions = [render_question(task, fields, wording=wording) for fields in names]
            decisions = {mode: _decisions(model, values, names, questions, blank=mode == "blank")
                         for mode in MODES}
            for i, sample in enumerate(batch):
                gold = bool(sample.labels[index])
                record = {"variant": sample.variant, "gold": gold}
                for mode in MODES:
                    decision = decisions[mode][i]
                    decision["correct"] = decision["prediction"] == gold
                    decision["choice_correct"] = decision["choice_prediction"] == gold
                    record[mode] = decision
                groups[task][sample.group].append(record)
                batch_records[i].append(record)
                if audit is not None:
                    row = {"panel": panel, "group": sample.group, "day": sample.day, "names": sample.names,
                           "task": task, "wording": wording, "question": questions[i], **record}
                    audit.write(json.dumps(row, allow_nan=False) + "\n")
        for records in batch_records:
            if len({record["gold"] for record in records}) > 1:
                conflicting += 1
                for mode in MODES:
                    both[mode] += all(record[mode]["correct"] for record in records)
                    both_choice[mode] += all(record[mode]["choice_correct"] for record in records)

    tasks = {}
    for task, by_group in groups.items():
        tasks[task] = {}
        for mode in MODES:
            valid = correct = choice_correct = 0
            for members in by_group.values():
                for member in members:
                    decision = member[mode]
                    valid += not decision["invalid"]
                    correct += decision["correct"]
                    choice_correct += decision["choice_correct"]
            total = len(samples)
            tasks[task][mode] = {"total": total, "correct": correct, "valid": valid, "invalid": total - valid,
                                 "accuracy": _fraction(correct, total), "coverage": _fraction(valid, total),
                                 "choice_correct": choice_correct, "choice_accuracy": _fraction(choice_correct, total),
                                 "pairs": _pairs(by_group, mode)}
    disagreement = {mode: {"eligible": conflicting, "coverage": _fraction(conflicting, len(samples)),
                           "both_correct": both[mode], "accuracy": _fraction(both[mode], conflicting),
                           "choice_both_correct": both_choice[mode],
                           "choice_accuracy": _fraction(both_choice[mode], conflicting)} for mode in MODES}
    return {"examples": len(samples), "tasks": tasks, "disagreeing_questions": disagreement}


@torch.inference_mode()
def evaluate(model, panels, *, batch_size, device, output_path=None, wording=2, render_question=question_for):
    """Return JSON-ready metrics and optionally write one JSONL row per example and task.

    Accuracy includes invalid greedy outputs as errors. Coverage is the fraction of
    raw outputs in the two-token answer set. Pair metrics require a group with two
    distinct variants and opposite labels for the specific question. Ordering uses
    the true-minus-false logit margin. Empty denominators produce JSON null.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if model.true_id == model.false_id:
        raise ValueError("true and false require distinct vocabulary IDs")
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
    training = model.training
    model.eval()
    try:
        with (output_path.open("w", encoding="utf-8") if output_path else nullcontext()) as audit:
            results = {panel: _panel(model, samples, batch_size=batch_size, device=device, wording=wording,
                                     render_question=render_question, panel=panel, audit=audit) for panel, samples in panels.items()}
    finally:
        model.train(training)
    return {"wording": wording, "true_id": model.true_id, "false_id": model.false_id, "panels": results}
