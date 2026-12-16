"""Check generated Evidence blocks against the original labeled rows, independently of verdicts."""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re

from tensor_semantics.protocol import panel_axis_labels


def _observations(block, name):
    matches = re.findall(r'(?<![\w-])' + re.escape(name) + r'\s*=\s*([^;\n]+)', block)
    if len(matches) != 1:
        return None
    try:
        cells = [json.loads(cell.strip(), parse_float=Decimal, parse_int=Decimal)
                 for cell in matches[0].strip().removesuffix('.').split('|')]
    except json.JSONDecodeError:
        return None
    for cell in cells:
        for value in cell if isinstance(cell, list) else [cell]:
            if value is not None and not isinstance(value, Decimal):
                return None
    return cells


def _number(value):
    return None if value is None else Decimal(str(value))


def check_rows(text, obj, key):
    evidence = re.search(r'(?im)^\s*(?:\*\*)?Evidence\b', text)
    claim = re.search(r'(?im)^\s*(?:\*\*)?Conclusion\b', text)
    order = 'other'
    if evidence and claim:
        order = 'evidence' if evidence.start() < claim.start() else 'conclusion'
    end = claim.start() if order == 'evidence' else len(text)
    block = text[evidence.start():end].strip() if evidence else ''
    labels, columns = panel_axis_labels(obj)
    dual = key['layout'] == 'two-fields'
    field = key['field']
    axes = []
    for index, column in enumerate(columns):
        date, kind = json.loads(column) if dual else (column, None)
        if field is None or kind == field:
            axes.append((index, date, kind))
    if not axes:
        raise ValueError('requested field absent from source')
    dates_ok = re.findall(r'\b\d{4}-\d{2}-\d{2}\b', block) == [date for _, date, _ in axes]
    fields = re.findall(r'\bfield\s+([FG])\b', block, re.I)
    expected = [field] if field else [kind for _, _, kind in axes]
    field_ok = not dual or [s.upper() for s in fields] == expected
    sets = obj['kind'] == 'set'
    positions = {}
    matches = {}
    count = correct = 0
    for name in key['subjects']:
        cells = _observations(block, name)
        if (cells is None or len(cells) != len(axes)
                or any(isinstance(value, list) != sets for value in cells)):
            matches[name] = False
            continue
        row = obj['values'][labels.index(name)]
        hits = []
        for value, (index, _, _) in zip(cells, axes, strict=True):
            if sets:
                actual, reference = Counter(value), Counter(map(_number, row[index]))
                hits.append(actual == reference)
                correct += sum((actual & reference).values())
                count += max(len(value), len(row[index]))
            else:
                hits.append(value == _number(row[index]))
                correct += hits[-1]
                count += 1
        positions[name] = hits
        matches[name] = all(hits)
    both = all(matches.values())
    return dict(order=order, all_parsed=len(positions) == len(matches), both_values=both,
                exact_coordinates_and_values=both and dates_ok and field_ok, dates_ok=dates_ok,
                field_ok=field_ok, raw_slots=count, matching_slots=correct,
                subject_matches=matches, position_matches=positions)


def audit(probe, objects):
    keys = json.loads((probe / 'keys.json').read_bytes())
    with objects.open(encoding='utf-8') as source:
        tables = {(item['scene'], item['world']): item['obj'] for item in map(json.loads, source)}
    with (probe / 'review/delivered.jsonl').open(encoding='utf-8') as responses:
        for item in map(json.loads, responses):
            key = keys[item['id']]
            if (key['scene'], key['world']) != (item['scene'], item['world']):
                raise ValueError(f"incorrect source for {item['uid']}")
            source = tables[key['scene'], key['world']]
            yield dict(uid=item['uid'], arm=item['arm'], id=item['id'], split=key['split'],
                       relation=key['relation'], eligible=key['winner'] is not None,
                       stop=item['stop'], **check_rows(item['response'], source, key))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--objects', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with args.out.open('w', encoding='utf-8', newline='\n') as stream:
        for record in audit(args.probe, args.objects):
            print(json.dumps(record, ensure_ascii=False, separators=(',', ':')), file=stream)


if __name__ == '__main__':
    main()
