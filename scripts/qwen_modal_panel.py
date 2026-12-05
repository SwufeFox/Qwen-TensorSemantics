"""Matched full-window questions for frozen numeric-modality experiments."""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from random import Random

import numpy as np

from scripts.qwen_axis_data import _scene
from scripts.qwen_market_preflight import LOOKBACK
from scripts.qwen_sense_data import _centered_ranks, _trend


LEVEL_THRESHOLD = Decimal('0.50')  # Raw percentage points.


@dataclass(frozen=True, eq=False)
class ModalGroup:
    day: str
    task: str
    dates: tuple[date, ...]
    assets: tuple[str, ...]
    values: tuple[np.ndarray, np.ndarray]
    questions: tuple[str, str]
    gold: tuple[tuple[bool, bool], tuple[bool, bool]]


def modal_questions(task, dates, assets, targets, *, anchor=None):
    """Render from visible axes and the requested addresses alone."""
    questions = []
    for target in targets:
        if task == 'correlation':
            ask = (f'From {dates[0].isoformat()} through {dates[-1].isoformat()}, is the Spearman rank '
                   f'correlation between the daily returns of {assets[anchor]} and {assets[target]} '
                   'positive? Use jointly observed sessions and average ranks for ties.')
        else:
            row, column = target
            subject = f'the return for {assets[column]} on {dates[row].isoformat()}'
            if task == 'level':
                ask = f'Was {subject} greater than {LEVEL_THRESHOLD} percentage points?'
            elif task == 'missing':
                ask = f'Was {subject} missing? An observed return of zero percentage points counts as present.'
            else:
                raise ValueError(f'unknown task {task!r}')
        questions.append(ask)
    return tuple(questions)


def _positive_correlation(matrix, anchor, target):
    pair = matrix[:, [anchor, target]]
    joint = pair[np.isfinite(pair).all(axis=1)]
    a, b = (_centered_ranks(column) for column in joint.T)
    # The Spearman denominator is positive for the two nonconstant series in a scene.
    numerator = int(a @ b)
    if numerator == 0:
        raise ValueError('expected a strictly signed candidate correlation')
    return numerator > 0


def _correlation(raw, dates, assets, rng):
    changes = [_trend(raw[:, i:i + 1]) for i in range(len(assets))]
    scene = _scene(raw, assets, changes, False, rng)
    if scene is None:
        raise ValueError(f'cannot construct a correlation scene ending {dates[-1]}')
    arranged, anchor, targets, _ = scene
    # The trend control in _scene can reverse an unrelated column. Only the two
    # correlation competitors are part of this intervention.
    first = raw.copy()
    first[:, targets] = arranged[:, targets]
    second = first.copy()
    second[:, targets] = first[:, targets[::-1]]
    questions = modal_questions('correlation', dates, assets, targets, anchor=anchor)
    gold = tuple(tuple(_positive_correlation(v, anchor, t) for t in targets) for v in (first, second))
    return (first, second), questions, gold


def _point_targets(raw, same_date, task, rng):
    lines = raw if same_date else raw.T
    for index in rng.sample(range(len(lines)), len(lines)):
        if task == 'level':
            values = lines[index]
            low = np.flatnonzero(values < float(LEVEL_THRESHOLD))
            high = np.flatnonzero(values > float(LEVEL_THRESHOLD))
            if not len(low) or not len(high):
                continue
            pair = sorted((int(rng.choice(low)), int(rng.choice(high))))
        else:
            pair = sorted(rng.sample(range(lines.shape[1]), 2))
        return tuple((index, other) if same_date else (other, index) for other in pair)
    raise ValueError(f'no aligned pair brackets {LEVEL_THRESHOLD} percentage points')


def _points(raw, dates, assets, task, same_date, rng):
    targets = _point_targets(raw, same_date, task, rng)
    if task == 'level' and rng.getrandbits(1):
        targets = targets[::-1]
    a, b = targets
    first = raw.copy()
    if task == 'missing':
        first[a], first[b] = 0.0, np.nan
        excluded = set(np.ravel_multi_index(np.array(targets).T, raw.shape))
        distractors = rng.sample([i for i in range(raw.size) if i not in excluded], 8)
        first.flat[distractors[:4]] = 0.0
        first.flat[distractors[4:]] = np.nan
        if rng.getrandbits(1):
            first[a], first[b] = first[b], first[a]
    second = first.copy()
    second[a], second[b] = first[b], first[a]
    questions = modal_questions(task, dates, assets, targets)
    if task == 'missing':
        gold = tuple(tuple(bool(np.isnan(v[t])) for t in targets) for v in (first, second))
    else:
        gold = tuple(tuple(bool(v[t] > float(LEVEL_THRESHOLD)) for t in targets) for v in (first, second))
    return (first, second), questions, gold


def make_panel(assets, rows, *, count, seed) -> list[ModalGroup]:
    """Select count disjoint windows, then construct all three groups on each."""
    assets = tuple(assets)
    if len(assets) != 30 or len(set(assets)) != 30:
        raise ValueError('expected 30 distinct industry names')
    if count < 1 or len(rows) < count * LOOKBACK:
        raise ValueError(f'partition cannot provide {count} nonoverlapping {LOOKBACK}-session windows')
    if any(rows[i][0] <= rows[i - 1][0] for i in range(1, len(rows))):
        raise ValueError('partition dates must be strictly increasing')
    span = len(rows) - LOOKBACK
    starts = [span // 2] if count == 1 else [i * span // (count - 1) for i in range(count)]
    groups = []
    for ordinal, start in enumerate(starts):
        dates, source = zip(*rows[start:start + LOOKBACK], strict=True)
        day = dates[-1].isoformat()
        raw = np.asarray(source, dtype=np.float64)
        if raw.shape != (LOOKBACK, 30) or np.isinf(raw).any():
            raise ValueError(f'invalid raw matrix for window ending {day}')
        for task in ('correlation', 'level', 'missing'):
            rng = Random(f'{seed}:{day}:{task}')
            if task == 'correlation':
                values, questions, gold = _correlation(raw, dates, assets, rng)
            else:
                values, questions, gold = _points(raw, dates, assets, task, ordinal % 2 == 0, rng)
            if gold[0][0] == gold[0][1] or gold[1] != gold[0][::-1]:
                raise ValueError(f'unbalanced {task} controls ending {day}')
            for matrix in values:
                matrix.flags.writeable = False
            groups.append(ModalGroup(day, task, dates, assets, values, questions, gold))
    return groups


def decimal_window(group, variant) -> list[tuple[date, list[Decimal | None]]]:
    """Reconstruct decimal source hundredths for market_prompt_parts and _market_blocks."""
    return [(day, [None if np.isnan(value) else Decimal(format(value, '.2f')) for value in row])
            for day, row in zip(group.dates, group.values[variant], strict=True)]
