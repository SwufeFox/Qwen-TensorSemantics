"""Render complete, coordinate-addressable matrices or replace each scalar with two continuous slots."""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

import numpy as np
import torch

from scripts.qwen_literal_alignment import spelling


@dataclass(frozen=True)
class Layout:
    ids: list[int]
    cells: list[int]
    slots: list[int]
    boundaries: list[int]


GRAMMAR = {
    'grid': 'Each Date header names the industry columns of the table below it, in order.',
    'keyed': 'Each line gives one trading date followed by industry=return entries.',
    'verbose': 'Each line names an industry followed by trading-date=return entries.',
}


def render_layout(dates, assets, raw, encode, chat_prefix, style, *, soft):
    """Keep original axes, raw percentage points and nulls. No question enters this function."""
    values = np.asarray(raw)
    nr, nc = len(dates), len(assets)
    if values.shape != (nr, nc) or not nr or not nc:
        raise ValueError('the matrix and its two nonempty axes must agree')
    if len(set(dates)) != nr or len(set(assets)) != nc:
        raise ValueError('axes must identify each coordinate uniquely')
    if any(not name or any(c in name for c in '|=\r\n') for name in assets):
        raise ValueError('industry names must be representable as delimited fields')
    if np.isinf(values).any():
        raise ValueError('missing returns use NaN')
    present = np.isfinite(values)
    source = values[present].astype(np.float64, copy=False)
    if not np.allclose(source * 100, np.rint(source * 100), rtol=0, atol=.001):
        raise ValueError('the frozen portfolio source publishes returns in whole hundredths of a percentage point')
    if style not in GRAMMAR:
        raise ValueError(f'unknown layout {style!r}')
    header = ('Daily US industry portfolio returns in percentage points. '
              'A null is missing. Zero is an observed return. ' + GRAMMAR[style])
    ids = list(encode(chat_prefix + header))
    end_cell, = encode('|')
    placeholder, = encode('@')
    cells, slots, boundaries = [], [], []
    days = [d.isoformat() for d in dates]

    def cell(r, c):
        cells.append(r * nc + c)
        if soft:
            slots.append(len(ids))
            ids.extend((placeholder, placeholder))
        else:
            cents = int(round(float(values[r, c]) * 100)) if present[r, c] else None
            ids.extend(encode(spelling(cents)))
        boundaries.append(len(ids))
        ids.append(end_cell)

    if style == 'grid':
        for r0 in range(0, nr, 10):
            for c0 in range(0, nc, 5):
                ids.extend(encode('\nDate|' + '|'.join(assets[c0:c0+5]) + '|'))
                for r in range(r0, min(r0 + 10, nr)):
                    ids.extend(encode('\n' + days[r] + '|'))
                    for c in range(c0, min(c0 + 5, nc)):
                        cell(r, c)
    elif style == 'keyed':
        for r, day in enumerate(days):
            ids.extend(encode('\n' + day + '|'))
            for c, name in enumerate(assets):
                ids.extend(encode(name + '='))
                cell(r, c)
    else:
        for c, name in enumerate(assets):
            for start in range(0, nr, 10):
                ids.extend(encode('\nIndustry ' + name + '|'))
                for r in range(start, min(start + 10, nr)):
                    ids.extend(encode(days[r] + '='))
                    cell(r, c)
    return Layout(ids, cells, slots, boundaries)


def layout_embeddings(layout, raw, embedding, adapter=None):
    device, dtype = embedding.weight.device, embedding.weight.dtype
    native = embedding(torch.tensor(layout.ids, device=device))
    if adapter is None:
        if layout.slots:
            raise ValueError('continuous slots require a value adapter')
        return native
    if len(layout.slots) != np.size(raw) or len(layout.cells) != len(layout.slots):
        raise ValueError('the adapter must receive every cell once')
    raw_flat = torch.tensor(np.asarray(raw).reshape(-1), dtype=torch.float32, device=device)
    ordered = raw_flat.index_select(0, torch.tensor(layout.cells, device=device))
    pairs = adapter(ordered, torch.isfinite(ordered)).reshape(-1, native.shape[-1])
    pos = torch.tensor(layout.slots, device=device)[:, None] + torch.arange(2, device=device)
    return native.index_copy(0, pos.flatten(), pairs.to(dtype))


def decode_text_layout(text, style):
    """Independently reconstruct coordinates and values from the tokenizer's decoded public text."""
    days, assets, entries = {}, {}, {}
    columns = ()

    def put(day, name, value):
        key = (day, name)
        if key in entries:
            raise ValueError(f'duplicate cell {key}')
        days[day] = assets[name] = None
        entries[key] = np.nan if value == 'null' else float(Decimal(value))

    for line in text.splitlines():
        if '|' not in line or not line.endswith('|'):
            continue
        first, *fields = line[:-1].split('|')
        if style == 'verbose':
            if not first.startswith('Industry '):
                continue
            for field in fields:
                day, value = field.split('=', 1)
                put(date.fromisoformat(day), first[len('Industry '):], value)
        elif style == 'grid' and first == 'Date':
            columns = fields
        elif len(first) == 10 and first[4] == first[7] == '-':
            day = date.fromisoformat(first)
            pairs = (zip(columns, fields, strict=True) if style == 'grid' else
                     (f.split('=', 1) for f in fields))
            for name, value in pairs:
                put(day, name, value)
    if not days or len(entries) != len(days) * len(assets):
        raise ValueError('decoded content does not contain a complete rectangular matrix')
    return tuple(days), tuple(assets), np.array([[entries[d, a] for a in assets] for d in days], dtype=np.float64)
