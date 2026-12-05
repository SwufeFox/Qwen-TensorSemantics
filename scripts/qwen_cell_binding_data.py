"""Cell binding interventions on the eight archived windows after the addressing pilot."""
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from random import Random
from typing import TypedDict

import numpy as np


Cell = tuple[int, int]
CellPair = tuple[Cell, Cell]
BoolPair = tuple[bool, bool]


class Targets(TypedDict):
    compare: CellPair
    missing: CellPair
    anchor: Cell


@dataclass(frozen=True, eq=False)
class BindingScene:
    """For numeric questions use values[v] and marks[0]. For address use values[0] and marks[v].

    Render only the complete arrays, public axes, and question. Targets and gold are scorer metadata.
    All cell coordinates index (date, industry). Gold indexes (intervention variant, question).
    """
    day: str
    dates: tuple[date, ...]
    assets: tuple[str, ...]
    values: tuple[np.ndarray, np.ndarray]
    marks: tuple[np.ndarray, np.ndarray]
    questions: dict[str, tuple[str, str]]
    gold: dict[str, tuple[BoolPair, BoolPair]]
    targets: Targets

    @property
    def comparison_sign(self) -> str:
        return 'positive' if self.values[0][self.targets['anchor']] > 0 else 'negative'


def _level_windows(panel_dir):
    metadata = json.loads((panel_dir / 'panel.json').read_text(encoding='utf-8'))
    payload = (panel_dir / 'panel.npz').read_bytes()
    if sha256(payload).hexdigest() != metadata['values_sha256']:
        raise ValueError('panel.npz SHA-256 differs from panel.json')
    if metadata['units'] != 'percentage points':
        raise ValueError('expected source units of percentage points')
    groups = metadata['groups']
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        values = archive['values']
        observed = archive['observed']
    if values.shape != (len(groups), 2, 60, 30) or values.dtype.kind != 'f':
        raise ValueError('expected two 60x30 floating point variants per group')
    if (observed.dtype != np.bool_ or not np.array_equal(observed, np.isfinite(values))
            or np.isinf(values).any()):
        raise ValueError('panel observed mask must match finite values with NaN for missing')

    level = {}
    axes = {}
    for index, group in enumerate(groups):
        day = group['day']
        dates = tuple(map(date.fromisoformat, group['dates']))
        assets = tuple(group['assets'])
        if (len(dates) != 60 or any(a >= b for a, b in zip(dates, dates[1:]))
                or dates[-1].isoformat() != day or len(assets) != 30 or len(set(assets)) != 30
                or not all(isinstance(a, str) and a.strip() for a in assets)):
            raise ValueError(f'invalid date or industry axes for {day}')
        if axes.setdefault(day, (dates, assets)) != (dates, assets):
            raise ValueError(f'groups disagree on axes for {day}')
        if group['task'] == 'level':
            if day in level:
                raise ValueError(f'duplicate level group for {day}')
            level[day] = index
    days = sorted(axes)
    if len(days) != 12 or level.keys() != axes.keys():
        raise ValueError('expected one level group for each of 12 archived windows')
    for earlier, later in zip(days, days[1:]):
        if axes[earlier][0][-1] >= axes[later][0][0] or axes[earlier][1] != axes[later][1]:
            raise ValueError('expected disjoint windows and consistent industry order')
    for day in days[4:]:
        dates, assets = axes[day]
        yield day, dates, assets, values[level[day], 0]


def _cell(line, offset, same_date):
    return (line, offset) if same_date else (offset, line)


def _comparison(raw, marks, same_date, prefer_positive, low_mark, rng):
    # Work at the archive's published precision so a 0.20 gap qualifies exactly.
    lines = raw if same_date else raw.T
    tags = marks if same_date else marks.T
    cents = np.rint(lines * 100)
    for positive in (prefer_positive, not prefer_positive):
        for line in rng.sample(range(len(lines)), len(lines)):
            row = cents[line]
            eligible = (row > 0) if positive else (row < 0)
            anchors = np.flatnonzero(eligible & (row != 50)).tolist()
            rng.shuffle(anchors)
            for anchor in anchors:
                reference = row[anchor]
                peers = eligible & ((row < 50) if reference < 50 else (row > 50))
                lows = np.flatnonzero(peers & (row <= reference - 20) & (tags[line] == low_mark))
                highs = np.flatnonzero(peers & (row >= reference + 20) & (tags[line] != low_mark))
                if len(lows) and len(highs):
                    return tuple(_cell(line, p, same_date) for p in
                                 (int(rng.choice(lows)), int(rng.choice(highs)), anchor))
    raise ValueError('no aligned, opposite-mark comparison pair brackets an eligible reference')


def _missing_cells(raw, excluded, same_date, rng):
    # Start on naturally observed nonzero cells so every injection has a distinct effect.
    available = np.isfinite(raw) & (raw != 0)
    for cell in excluded:
        available[cell] = False
    lines = available if same_date else available.T
    for line in rng.sample(range(len(lines)), len(lines)):
        offsets = np.flatnonzero(lines[line]).tolist()
        if len(offsets) >= 2:
            targets = tuple(_cell(line, i, same_date) for i in rng.sample(offsets, 2))
            break
    else:
        raise ValueError('no aligned pair for the missing intervention')
    for cell in targets:
        available[cell] = False
    nuisance = rng.sample(np.flatnonzero(available).tolist(), 8)
    return targets, nuisance


def _scene(day, dates, assets, raw, ordinal, seed):
    def stream(label):
        return Random(f'{seed}:{day}:{label}')

    # Draw the entire field before choosing any questions or reading any values.
    mark_rng = stream('reference marks')
    tags = np.fromiter((mark_rng.getrandbits(1) for _ in range(raw.size)), dtype=np.uint8,
                       count=raw.size).reshape(raw.shape)
    same_date = ordinal % 2 == 0
    # Alternate signs within each geometry, with opposite starting signs.
    prefer_positive = ordinal % 4 in (0, 3)
    low_first = stream('comparison order').getrandbits(1)
    first_mark = stream('address orientation').getrandbits(1)
    low_mark = first_mark if low_first else 1 - first_mark
    low, high, anchor = _comparison(raw, tags, same_date, prefer_positive, low_mark,
                                    stream('comparison cells'))
    candidates = (low, high) if low_first else (high, low)
    missing, nuisance = _missing_cells(raw, (low, high, anchor), same_date, stream('missing cells'))
    first = raw.copy()
    first.flat[nuisance[:4]] = 0.0
    first.flat[nuisance[4:]] = np.nan
    a, b = missing
    if stream('missing orientation').getrandbits(1):
        first[a], first[b] = np.nan, 0.0
    else:
        first[a], first[b] = 0.0, np.nan
    second = first.copy()
    second[a], second[b] = first[b], first[a]
    second[low], second[high] = first[high], first[low]
    values = (first, second)
    marks = (tags, 1 - tags)
    for matrix in (*values, *marks):
        matrix.flags.writeable = False

    def point(cell):
        row, column = cell
        return f'{assets[column]} on {dates[row].isoformat()}'

    questions = {
        'address': tuple(f'Is the marker for {point(cell)} B?' for cell in candidates),
        'missing': tuple(f'Is the return for {point(cell)} missing?' for cell in missing),
        'compare': tuple(f'Is the return for {point(cell)} greater than the return for {point(anchor)}?'
                         for cell in candidates),
    }
    gold = {
        'address': tuple(tuple(bool(m[cell]) for cell in candidates) for m in marks),
        'missing': tuple(tuple(bool(np.isnan(v[cell])) for cell in missing) for v in values),
        'compare': tuple(tuple(bool(v[cell] > v[anchor]) for cell in candidates) for v in values),
    }
    return BindingScene(day, dates, assets, values, marks, questions, gold,
                        Targets(compare=candidates, missing=missing, anchor=anchor))


def binding_scenes(panel_dir: str | Path, seed: int = 741) -> tuple[BindingScene, ...]:
    """Load and validate the archive, skip the four pilot windows, and construct eight scenes."""
    return tuple(_scene(day, dates, assets, raw, ordinal, seed)
                 for ordinal, (day, dates, assets, raw) in enumerate(_level_windows(Path(panel_dir))))
