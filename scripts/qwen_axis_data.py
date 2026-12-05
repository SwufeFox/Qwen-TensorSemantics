"""Full market windows with counterfactual questions and visible column schemas."""
from dataclasses import dataclass
from random import Random

import numpy as np

from scripts.qwen_sense_data import HOLDOUT_ASSETS, _permuted, _rho, _trend, _windows
from scripts.qwen_tensor_perception import MIN_SHARED


@dataclass(frozen=True, eq=False)
class AxisQuery:
    group: str
    day: str
    task: str
    option: int
    inverse: bool
    swapped: bool
    assets: tuple[str, ...]
    values: np.ndarray
    question: str
    fields: tuple[str, ...]
    gold: bool


# Each wording has the same argument order and paired complementary predicates.
_CORRELATION = (
    'On shared reporting dates, is the Spearman correlation between {a} and {b} {sign}?',
    'For {a} and {b}, rank their returns on dates when both report. Is the correlation of those ranks {sign}?',
    'Using only jointly observed returns for {a} and {b}, is their rank correlation {sign}?',
    'Consider the dates covered by both {a} and {b}. Is their Spearman rank correlation {sign}?',
    'On dates with both returns available, does the rank correlation of {a} with {b} fall {side}?',
    'Do the returns of {a} and {b} have a Spearman correlation {side} on the dates they share?',
)
_TREND = (
    'Is the mean reported return of {a} in the last ten sessions {degree} its mean in the first ten?',
    'For {a}, is the average observed return over the closing ten sessions {degree} the average over the opening ten?',
    'Comparing the first and final ten sessions for {a}, is its mean reported return {relative} in the final ten?',
    'Take the first ten and last ten sessions of {a}. Is the average of its reported returns {relative} in the last ten?',
    'For {a}, does the mean observed return in the final ten sessions fall {side} its mean in the first ten?',
    'Looking at reported returns for {a}, is the closing ten-session mean {degree} the opening ten-session mean?',
)
_ASIDES = (
    'Set {other} aside. {ask}', '{ask} Leave {other} out of the calculation.',
    'Instead of using {other}, consider this question. {ask}', '{ask} Ignore {other} for this comparison.',
    'Disregard {other} here. {ask}', '{ask} The comparison excludes {other}.',
)
# Dev and test each mix familiar syntax with a different unseen formulation.
_WORDINGS = {'train': (0, 1, 2, 3), 'calibration': (0, 1, 2, 3),
             'dev': (0, 1, 2, 3, 4), 'test': (0, 1, 2, 3, 5)}


def _trend_pairs(window, order, require_held, names, changes):
    for k, i in enumerate(order):
        if not np.isfinite(changes[i]):
            continue
        for j in order[k + 1:]:
            if require_held and names[i] not in HOLDOUT_ASSETS and names[j] not in HOLDOUT_ASSETS:
                continue
            if np.isfinite(changes[j]) and (changes[i] > 0) != (changes[j] > 0):
                yield (i, j), None
    # Exhaust natural pairs before altering the time order of a spare column.
    for j in order:
        column = window[:, j].copy()
        observed = np.isfinite(column)
        column[observed] = column[observed][::-1]
        reverse = _trend(column[:, None])
        if not np.isfinite(reverse):
            continue
        for i in order:
            if i == j or (require_held and names[i] not in HOLDOUT_ASSETS and names[j] not in HOLDOUT_ASSETS):
                continue
            if np.isfinite(changes[i]) and (changes[i] > 0) != (reverse > 0):
                yield (i, j), (j, column)


def _scene(window, names, changes, require_held, rng):
    order = rng.sample(range(len(names)), len(names))
    # Draw the axis order independently for each task so an anchor can also be a trend target.
    anchors = [i for i in rng.sample(order, len(order)) if not require_held or names[i] in HOLDOUT_ASSETS]
    bounds = rng.choice(((0.30, 0.60), (0.60, 0.90)))
    first_positive = rng.choice((False, True))
    cache = {}

    def partner(a, b, positive):
        key = a, b, positive
        if key not in cache:
            pair = window[:, [a, b]]
            shared = pair[np.isfinite(pair).all(axis=1)]
            result = None
            if len(shared) >= MIN_SHARED and (shared.min(axis=0) < shared.max(axis=0)).all():
                result = _permuted(pair, positive, bounds, rng)
            cache[key] = result
        return cache[key]

    partner_order = rng.sample(order, len(order))
    for trends, reversal in _trend_pairs(window, order, require_held, names, changes):
        for a in anchors:
            if reversal is not None and reversal[0] == a:
                continue
            candidates = [i for i in partner_order if i != a and i not in trends]
            for b in candidates:
                first = partner(a, b, first_positive)
                if first is None:
                    continue
                for c in candidates:
                    if b == c:
                        continue
                    second = partner(a, c, not first_positive)
                    if second is None:
                        continue
                    values = window.copy(order='C')
                    values[:, b] = first[:, 1]
                    values[:, c] = second[:, 1]
                    if reversal is not None:
                        j, column = reversal
                        values[:, j] = column
                    values.flags.writeable = False
                    return values, a, (b, c), rng.sample(trends, 2)
    return None


def _queries(values, names, anchor, axes, *, task, day, split, draw, seed):
    group = f'{split}:{day}:{draw}:{task}'
    rng = Random(f'{seed}:{group}:wording')
    indices = _WORDINGS[split]
    wording = rng.choice(indices)
    aside = rng.choice(indices)
    reverse_order = rng.choice((False, True))
    x, y = axes
    renamed = list(names)
    renamed[x], renamed[y] = renamed[y], renamed[x]
    renamed = tuple(renamed)
    others = [name for i, name in enumerate(names) if i not in axes and (task == 'trend' or i != anchor)]
    extra = rng.choice(others) if others and rng.randrange(3) == 0 else None
    if task == 'correlation':
        stats = [_rho(values[:, [anchor, axis]]) for axis in axes]
    else:
        stats = [_trend(values[:, axis:axis + 1]) for axis in axes]
    if not all(np.isfinite(stats)) or (stats[0] > 0) == (stats[1] > 0):
        raise ValueError(f'ineligible pair of {task} outcomes in {group}')
    sign = rng.choice((('positive', 'non-positive'), ('greater than zero', 'at most zero'),
                       ('above zero', 'at or below zero')))
    degree, relative = rng.choice(((('higher than', 'no higher than'), ('higher', 'no higher')),
                                   (('greater than', 'less than or equal to'), ('greater', 'no greater'))))
    rows = []
    for option, target in enumerate(axes):
        fields = (names[target],)
        if task == 'correlation':
            fields = (names[anchor], names[target])
            if reverse_order:
                fields = fields[::-1]
        other = names[axes[1 - option]]
        if extra is not None:
            other = f'{other} and {extra}'
        for inverse in (False, True):
            if task == 'correlation':
                ask = _CORRELATION[wording].format(a=fields[0], b=fields[1],
                    sign=sign[inverse], side='at or below zero' if inverse else 'above zero')
            else:
                ask = _TREND[wording].format(a=fields[0], degree=degree[inverse],
                    relative=relative[inverse], side='at or below' if inverse else 'above')
            question = _ASIDES[aside].format(ask=ask, other=other)
            for swapped, schema in ((False, names), (True, renamed)):
                gold = bool(stats[1 - option if swapped else option] > 0) != inverse
                rows.append(AxisQuery(group, day, task, option, inverse, swapped, schema, values, question, fields, gold))
    return rows


def build_groups(rows, assets, *, seed, draws_per_window, split):
    """Build both eight-member task groups per eligible draw from a caller-sliced date partition."""
    if split not in _WORDINGS or draws_per_window < 1:
        raise ValueError('expected a known split and at least one draw per window')
    if len(set(assets)) != len(assets):
        raise ValueError('visible asset names must be unique')
    evaluation = split in ('dev', 'test')
    columns = [i for i, name in enumerate(assets) if evaluation or name not in HOLDOUT_ASSETS]
    if len(columns) < 4:
        return []
    groups = []
    for ordinal, (_, day, raw) in enumerate(_windows(rows)):
        if raw.shape[1] != len(assets):
            raise ValueError('schema width differs from the market window')
        changes = {i: _trend(raw[:, i:i + 1]) for i in columns}
        for draw in range(draws_per_window):
            rng = Random(f'{seed}:{split}:{day}:{draw}:scene')
            physical = rng.sample(columns, len(columns))
            names = tuple(assets[i] for i in physical)
            reserve = evaluation and (ordinal * draws_per_window + draw) % 3 == 0 and any(n in HOLDOUT_ASSETS for n in names)
            scene = _scene(raw[:, physical], names, [changes[i] for i in physical], reserve, rng)
            if scene is None:
                continue
            values, anchor, correlation_axes, trend_axes = scene
            for task, axes in (('correlation', correlation_axes), ('trend', trend_axes)):
                groups.append(_queries(values, names, anchor, axes, task=task, day=day, split=split, draw=draw, seed=seed))
    return groups
