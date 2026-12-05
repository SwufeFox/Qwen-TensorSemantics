"""Raw time-aligned tensor samples for the two named-channel questions."""
from dataclasses import dataclass
from decimal import Decimal
from itertools import permutations
from random import Random

import numpy as np

from scripts.qwen_market_preflight import LOOKBACK
from scripts.qwen_tensor_perception import MIN_SHARED, correlation_pair, perception_ends

TASKS = ('correlation', 'trend')
HOLDOUT_ASSETS = ('Oil', 'Chems', 'Fin', 'Util')


@dataclass(frozen=True, eq=False)
class SenseSample:
    group: str
    day: str
    variant: str
    names: tuple[str, str]
    values: np.ndarray
    labels: tuple[bool, bool]


def route_channels(values, asset_names, fields):
    """Select columns by the ordered names supplied with the question."""
    names = tuple(asset_names)
    fields = tuple(fields)
    if len(set(names)) != len(names) or len(fields) != 2 or fields[0] == fields[1]:
        raise ValueError('expected unique asset names and two distinct named fields')
    raw = np.asarray(values)
    if raw.shape != (LOOKBACK, len(names)):
        raise ValueError(f'expected a {LOOKBACK}-session time-by-asset tensor')
    routed = np.ascontiguousarray(raw[:, [names.index(field) for field in fields]], dtype=np.float32)
    if np.isinf(routed).any():
        raise ValueError('use NaN for missing returns')
    return routed


def question_for(task, names, wording=0):
    a, b = names
    if wording not in (0, 1, 2):
        raise ValueError('unknown question wording')
    if task == 'correlation':
        return (
            f'Over the dates with reported returns for both {a} and {b}, is their Spearman rank correlation positive?',
            f'Using only sessions when both {a} and {b} have returns, do their return ranks have positive correlation?',
            f'For {a} and {b}, rank each series on their shared reporting dates. Is the correlation of those ranks above zero?',
        )[wording]
    if task == 'trend':
        return (
            f'Is the mean reported return of {a} in the last 10 sessions higher than in the first 10 sessions?',
            f'Comparing the first and final ten sessions for {a}, is its average observed return greater in the final ten?',
            f'Does {a} have a larger average return over the closing ten sessions than over the opening ten, ignoring missing observations?',
        )[wording]
    raise ValueError(f'unknown task {task!r}')


def _centered_ranks(x):
    # Twice the centered midrank is integral even for ties.
    _, groups, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (2 * counts.cumsum() - counts - len(x))[groups]


def _rho(values):
    shared = values[np.isfinite(values).all(axis=1)]
    if len(shared) < 2:
        return np.nan
    x, y = (_centered_ranks(column) for column in shared.T)
    denom = np.sqrt(float(x @ x) * float(y @ y))
    return float(x @ y) / denom if denom else np.nan


def _trend(values):
    first, last = values[:10, 0], values[-10:, 0]
    first, last = first[np.isfinite(first)], last[np.isfinite(last)]
    if not len(first) or not len(last):
        return np.nan
    # Both public sources publish decimal quotes. Float32 is the model input format.
    first_sum = sum(Decimal(str(value)) for value in first)
    last_sum = sum(Decimal(str(value)) for value in last)
    difference = last_sum * len(first) - first_sum * len(last)
    return float(difference / (len(first) * len(last)))


def _sample(group, day, variant, names, values):
    rho, trend = _rho(values), _trend(values)
    if not (np.isfinite(rho) and np.isfinite(trend)):
        return None
    return SenseSample(group, day, variant, names, values, (bool(rho > 0), bool(trend > 0)))


def _pick(window, assets, candidates, rng, *, reversible=False):
    # Visit candidates without replacement only if the initial draw is ineligible.
    if not candidates:
        return None
    start = rng.randrange(len(candidates))
    for offset in range(len(candidates)):
        i, j = candidates[(start + offset) % len(candidates)]
        names = (assets[i], assets[j])
        values = route_channels(window, assets, names)
        if (np.isfinite(values).all(axis=1).sum() >= MIN_SHARED and np.isfinite(_rho(values))
                and np.isfinite(change := _trend(values)) and (not reversible or change != 0)):
            return names, values
    return None


def _permuted(values, positive, bounds, rng):
    """Permute only the second channel's jointly observed raw returns."""
    shared = np.flatnonzero(np.isfinite(values).all(axis=1))
    ordered = shared[np.argsort(values[shared, 0], kind='stable')]
    partner = np.sort(values[shared, 1])
    if not positive:
        partner = partner[::-1]
    low, high = bounds
    for _ in range(32):
        # Scrambling a subset preserves some rank agreement while its size sets strength.
        fraction = 1 - rng.uniform(low, high)
        positions = rng.sample(range(len(shared)), round(fraction * len(shared)))
        shuffled = positions.copy()
        rng.shuffle(shuffled)
        arranged = partner.copy()
        arranged[positions] = partner[shuffled]
        result = values.copy()
        result[ordered, 1] = arranged
        strength = _rho(result) * (1 if positive else -1)
        if low <= strength <= high:
            return result
    return None


def _controlled(values, bounds, rng, *, natural=False):
    rho = _rho(values)
    variants = []
    for positive in (True, False):
        variant = 'positive' if positive else 'negative'
        if natural and rho != 0 and (rho > 0) == positive:
            variants.append(('original', values))
        else:
            permuted = _permuted(values, positive, bounds, rng)
            if permuted is None:
                return []
            variants.append((variant, permuted))
    return variants


def _windows(rows):
    raw = np.asarray([row for _, row in rows], dtype=np.float32)
    for end in perception_ends(len(rows)):
        yield end, rows[end][0].isoformat(), raw[end - LOOKBACK + 1:end + 1]


def make_training(rows, assets, *, seed, draws_per_window=4):
    if draws_per_window < 1:
        raise ValueError('draws_per_window must be positive')
    candidates = list(permutations([i for i, a in enumerate(assets) if a not in HOLDOUT_ASSETS], 2))
    strengths = ((0.04, 0.3), (0.3, 0.65), (0.65, 0.92), (0.92, 1.0))
    samples = []
    for _, day, window in _windows(rows):
        rng = Random(f'{seed}:train:{day}')
        for draw in range(draws_per_window):
            picked = _pick(window, assets, candidates, rng, reversible=True)
            if picked is None:
                break
            names, values = picked
            variants = _controlled(values, rng.choice(strengths), rng, natural=draw % 2 == 0)
            for orientation in ('forward', 'reversed'):
                group = f'train:{day}:{draw}:{orientation}'
                for variant, tensor in variants:
                    data = tensor if orientation == 'forward' else tensor[::-1].copy()
                    samples.append(_sample(group, day, variant, names, data))
    return samples


def make_panels(rows, assets, *, seed):
    panels = {name: [] for name in ('counterfactual', 'trend-reversal', 'natural', 'heldout')}
    candidates = list(permutations(range(len(assets)), 2))
    withheld = [(i, j) for i, j in candidates if assets[i] in HOLDOUT_ASSETS or assets[j] in HOLDOUT_ASSETS]
    for end, day, window in _windows(rows):
        legacy = correlation_pair(rows[end - LOOKBACK + 1:end + 1], assets, Random(f'{seed}:{day}'))
        if legacy is not None:
            pair = []
            for variant, dated in (('positive', legacy.positive), ('negative', legacy.negative)):
                values = route_channels([row for _, row in dated], assets, legacy.anchors)
                sample = _sample(f'counterfactual:{day}', day, variant, legacy.anchors, values)
                if sample is None:
                    break
                if sample.labels[0] != (variant == 'positive'):
                    raise ValueError(f'legacy pair has unexpected rank sign on {day}')
                pair.append(sample)
            if len(pair) == 2:
                panels['counterfactual'].extend(pair)

        rng = Random(f'{seed}:natural:{day}')
        picked = _pick(window, assets, candidates, rng)
        if picked is not None:
            names, values = picked
            panels['natural'].append(_sample(f'natural:{day}', day, 'original', names, values))

        rng = Random(f'{seed}:trend-reversal:{day}')
        picked = _pick(window, assets, candidates, rng, reversible=True)
        if picked is not None:
            names, values = picked
            for variant, data in (('original', values), ('reversed', values[::-1].copy())):
                panels['trend-reversal'].append(_sample(f'trend-reversal:{day}', day, variant, names, data))

        rng = Random(f'{seed}:heldout:{day}')
        picked = _pick(window, assets, withheld, rng)
        if picked is not None:
            names, values = picked
            for variant, tensor in _controlled(values, (0.25, 0.7), rng):
                panels['heldout'].append(_sample(f'heldout:{day}', day, variant, names, tensor))
    return panels
