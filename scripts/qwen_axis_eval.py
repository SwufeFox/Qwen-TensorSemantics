"""Evaluate learned tensor-axis routing and full-vocabulary answers."""

import json
from collections import defaultdict
from contextlib import contextmanager
from itertools import chain, islice, product
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch


DIMENSIONS = ('option', 'inverse', 'swapped')
CORNERS = tuple(product(range(2), repeat=3))


def _rate(correct, eligible):
    return {'correct': correct, 'eligible': eligible, 'accuracy': correct / eligible if eligible else None}


@contextmanager
def _audit(output_path):
    if output_path is None:
        yield None
        return
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            yield stream
            stream.close()
            temp.replace(path)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)


def _decide(model, values, schemas, questions, routes, *, blank=False):
    logits = model.answer_logits(values, schemas, questions, routes, blank=blank)
    winners, ids = logits.max(dim=1)
    margins = logits[:, model.true_id].float() - logits[:, model.false_id].float()
    results = []
    for token, winner, margin in zip(ids.tolist(), winners.tolist(), margins.tolist(), strict=True):
        if not isfinite(winner) or not isfinite(margin):
            raise ValueError('Non-finite native score or True-minus-False margin')
        prediction = token == model.true_id if token in (model.true_id, model.false_id) else None
        results.append({'argmax_id': token, 'prediction': prediction, 'margin': margin})
    return results


def _names(schema, indices):
    return tuple(None if i == -1 else schema[i] for i in indices)


def _batch(model, batch, device, controls):
    values = torch.as_tensor(np.stack([q.values for q in batch]), device=device)
    schemas = [q.assets for q in batch]
    questions = [q.question for q in batch]
    routes = model.choose(model.pointer_logits(schemas, questions))
    answers = _decide(model, values, schemas, questions, routes)
    if controls:
        blanks = _decide(model, values, schemas, questions, routes, blank=True)
        perm = tuple(reversed(range(values.shape[-1])))
        if len(perm) < 2:
            raise ValueError('Permutation control requires at least two columns')
        reordered = [tuple(schema[i] for i in perm) for schema in schemas]
        reordered_routes = model.choose(model.pointer_logits(reordered, questions))
        perm_answers = _decide(model, values[:, :, list(perm)], reordered, questions, reordered_routes)
        perm_indices = reordered_routes.tolist()
    for i, (q, indices, answer) in enumerate(zip(batch, routes.tolist(), answers, strict=True)):
        selected = _names(q.assets, indices)
        fields = tuple(q.fields) + (None,) * (2 - len(q.fields))
        gold_indices = tuple(q.assets.index(f) if f is not None else -1 for f in fields)
        row = dict(group=q.group, day=q.day, task=q.task, option=int(q.option), inverse=bool(q.inverse),
                   swapped=bool(q.swapped), schema=q.assets, question=q.question, gold=bool(q.gold),
                   gold_names=fields, gold_indices=gold_indices, selected_names=selected,
                   selected_indices=indices, ordered=selected == fields, exact_set=set(selected) == set(fields), **answer)
        if controls:
            perm_names = _names(reordered[i], perm_indices[i])
            row.update(blank=blanks[i], permutation=dict(**perm_answers[i], selected_names=perm_names,
                       selected_indices=perm_indices[i], schema=reordered[i]),
                       stable=perm_names == selected and answer['argmax_id'] == perm_answers[i]['argmax_id'])
        yield row


def _matched(groups, blocks, prediction):
    missing = duplicate = non_opposite = eligible = correct = 0
    for cells in groups.values():
        for block in blocks:
            if any(key not in cells for key in block):
                missing += 1
                continue
            if any(len(cells[key]) != 1 for key in block):
                duplicate += 1
                continue
            # Each intervention flips the answer. XOR with corner parity recovers the base label.
            if len({cells[key][0][0] ^ (sum(key) % 2) for key in block}) != 1:
                non_opposite += 1
                continue
            eligible += 1
            correct += all(cells[key][0][prediction] for key in block)
    return dict(**_rate(correct, eligible), missing=missing, duplicate=duplicate, non_opposite=non_opposite)


@torch.inference_mode()
def score_axis(model, groups, *, device, batch_size, output_path=None, controls=True):
    if batch_size <= 0:
        raise ValueError('batch_size must be positive')
    counts = {t: defaultdict(int) for t in ('correlation', 'trend')}
    cells = {t: defaultdict(dict) for t in counts}
    training = model.training
    model.eval()
    try:
        with _audit(output_path) as audit:
            queries = chain.from_iterable(groups)
            while batch := list(islice(queries, batch_size)):
                for row in _batch(model, batch, device, controls):
                    if audit is not None:
                        audit.write(json.dumps(row, allow_nan=False) + '\n')
                    task = row['task']
                    cnt = counts[task]
                    cnt['examples'] += 1
                    correct = row['prediction'] == row['gold']
                    cnt['correct'] += correct
                    cnt['invalid'] += row['prediction'] is None
                    cnt['ordered'] += row['ordered']
                    cnt['set'] += row['exact_set']
                    blank_correct = controls and row['blank']['prediction'] == row['gold']
                    if controls:
                        cnt['blank'] += blank_correct
                        cnt['stable'] += row['stable']
                    key = tuple(row[d] for d in DIMENSIONS)
                    cells[task][row['group']].setdefault(key, []).append((row['gold'], correct, blank_correct))
    finally:
        model.train(training)
    tasks = {}
    for task, cnt in counts.items():
        size = cnt['examples']
        matched = cells[task]
        pairs = {}
        for axis, dimension in enumerate(DIMENSIONS):
            blocks = [(k, k[:axis] + (1,) + k[axis + 1:]) for k in CORNERS if k[axis] == 0]
            pairs[dimension] = _matched(matched, blocks, 1)
            if controls and dimension == 'swapped':
                blank_swapped = _matched(matched, blocks, 2)
        ordered = _rate(cnt['ordered'], size)['accuracy']
        exact_set = _rate(cnt['set'], size)['accuracy']
        tasks[task] = dict(examples=size, groups=len(matched), accuracy=_rate(cnt['correct'], size)['accuracy'],
                           invalid=cnt['invalid'], ordered_route_accuracy=ordered, set_route_accuracy=exact_set,
                           route_accuracy=exact_set if task == 'correlation' else ordered,
                           pairs=pairs, all_eight=_matched(matched, [CORNERS], 1))
        if controls:
            tasks[task].update(blank_accuracy=_rate(cnt['blank'], size)['accuracy'], blank_swapped=blank_swapped,
                               permutation_stability=_rate(cnt['stable'], size))
    return {'true_id': model.true_id, 'false_id': model.false_id, 'tasks': tasks}
