"""Create parallel logical forms and factual sentences from complete training panels.

Both formats use exactly the same facts. The reductions are for offline supervision
and execution checks only. No rankings or derived features enter the model input.
"""
import argparse
from collections import defaultdict
from decimal import Decimal
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import median

from tensor_semantics.protocol import panel_axis_labels


REDUCTIONS = {'maximum': max, 'minimum': min, 'median': median, 'range': lambda x: max(x) - min(x)}
WORLDS = ('original', 'changed')


def measurements(obj):
    """Index observed members by row and optional field without assigning dates inside bags."""
    names, labels = panel_axis_labels(obj)
    rows, cols = obj['axes']
    if rows['type'] not in ('nominal', 'ordinal') or obj['kind'] not in ('matrix', 'set'):
        raise ValueError('expected a series panel with labeled rows')
    if cols['name'] == '(date, field)':
        keys = [json.loads(text)[1] for text in labels]
    elif cols['type'] == 'temporal':
        keys = [''] * len(labels)
    else:
        raise ValueError('expected dates or explicit date and field pairs')
    observed = defaultdict(list)
    for name, row in zip(names, obj['values'], strict=True):
        for field, cell in zip(keys, row, strict=True):
            members = cell if obj['kind'] == 'set' else [cell]
            observed[name, field].extend(Decimal(str(v)) for v in members if v is not None)
    return {key: values for key, values in observed.items() if values}


def _name(key):
    row, field = key
    return f'{row} in field {field}' if field else row


def render(op, a, b):
    logic = json.dumps(['greater', [op, *a], [op, *b]], ensure_ascii=False)
    verbal = f'The {op} of the observed values for {_name(a)} exceeded the {op} for {_name(b)}.'
    return logic, verbal


def execute(text, series, *, verbal=False):
    """Parse the declared grammar. None denotes malformed or ungrounded output."""
    if verbal:
        match = re.fullmatch(r'The (\w+) of the observed values for (.+?) exceeded the \1 for (.+)\.', text.strip())
        if not match:
            return None
        op, left, right = match.groups()
        names = {_name(k): k for k in series}
        a, b = names.get(left), names.get(right)
    else:
        try:
            expr = json.loads(text)
        except json.JSONDecodeError:
            return None
        match expr:
            case ['greater', [str(op), str(row1), str(field1)], [str(other), str(row2), str(field2)]] if op == other:
                a, b = (row1, field1), (row2, field2)
            case _:
                return None
    if op not in REDUCTIONS or a not in series or b not in series:
        return None
    return REDUCTIONS[op](series[a]) > REDUCTIONS[op](series[b])


def examples(pair):
    panels = [measurements(pair[w]) for w in WORLDS]
    if panels[0].keys() != panels[1].keys():
        raise ValueError('different observed series across counterfactuals')
    for op, reduce in REDUCTIONS.items():
        scores = [{k: reduce(v) for k, v in panel.items()} for panel in panels]
        # Keep one coordinate fixed for a two-field comparison. Ties and invariant
        # statements carry no information about which member of the pair was used.
        eligible = [(a, b) for a, b in combinations(sorted(scores[0]), 2)
                    if (a[0] == b[0] or a[1] == b[1]) and
                    (scores[0][a] - scores[0][b]) * (scores[1][a] - scores[1][b]) < 0]
        if not eligible:
            raise ValueError(f"no reversible {op} comparison for {pair['id']}")
        if op in ('maximum', 'median'):
            within = [(a, b) for a, b in eligible if a[0] == b[0]]
            if within:
                eligible = within
        key = f"{pair['id']}/{op}"
        a, b = min(eligible, key=lambda ab: hashlib.sha256(f'{key}|{ab}'.encode()).digest())
        for i, world in enumerate(WORLDS):
            high, low = (a, b) if scores[i][a] > scores[i][b] else (b, a)
            logic, verbal = render(op, high, low)
            for use_words, text in enumerate((logic, verbal)):
                if [execute(text, view, verbal=use_words) for view in panels] != [i == 0, i == 1]:
                    raise ValueError(f'failed execution check for {key}')
            yield dict(id=key, world=world, logic=logic, verbal=verbal)


def generate(source, out):
    out.mkdir(parents=True, exist_ok=True)
    with source.open(encoding='utf-8') as src, (out/'pairs.jsonl').open('w', encoding='utf-8') as objects, \
         (out/'logic.jsonl').open('w', encoding='utf-8') as logic, (out/'verbal.jsonl').open('w', encoding='utf-8') as words:
        for line in src:
            pair = json.loads(line)
            for row in examples(pair):
                if row['world'] == WORLDS[0]:
                    print(json.dumps({**pair, 'id': row['id']}, ensure_ascii=False), file=objects)
                for fmt, stream in [('logic', logic), ('verbal', words)]:
                    target = dict(id=row['id'], world=row['world'], caption=row[fmt])
                    print(json.dumps(target, ensure_ascii=False), file=stream)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    generate(args.source, args.out)
