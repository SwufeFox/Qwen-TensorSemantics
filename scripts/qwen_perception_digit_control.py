"""Reassign observed financial cells without changing any visible non-digit position."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from scripts.qwen_perception_interface import cell_members, cell_text, financial_fields
from scripts.qwen_perception_view_panel import fields


def _pattern(cell, kind):
    ordered = cell_members(cell, kind)
    repeats = tuple(a == b for a, b in zip(ordered, ordered[1:]))
    return re.sub('[0-9]', '#', cell_text(cell, kind)), tuple(x == 0 for x in ordered), repeats


def _rotate(field, visible, seed):
    kind = visible['kind']
    groups = defaultdict(list)
    for i, row in enumerate(visible['values']):
        for j, cell in enumerate(row):
            groups[_pattern(cell, kind)].append((i, j))
    raw = field['values']
    values = [row.copy() for row in raw]
    moved = []
    for group in groups.values():
        if len(group) < 2:
            continue
        group.sort(key=lambda ij: sha256(f'{seed}|{ij[0]}|{ij[1]}'.encode()).digest())
        for index, (i, j) in enumerate(group):
            r, c = group[index - 1]
            source = visible['values'][r][c]
            target = visible['values'][i][j]
            if Counter(cell_members(source, kind)) == Counter(cell_members(target, kind)):
                continue
            if kind == 'matrix':
                values[i][j] = source
            else:
                # Exchange whole visible bags, leaving invisible members and padding in place.
                cell = raw[i][j].copy()
                active = (k for k, x in enumerate(target) if x is not None)
                observed = (x for x in source if x is not None)
                for k, number in zip(active, observed, strict=True):
                    cell[k] = number
                values[i][j] = cell
            moved.append([i, j, r, c])
    return {**field, 'values': values}, moved


def digit_control(scene, obj):
    """Rotate same-pattern cells separately within each field and retain physical coordinates."""
    visible = [f for _, f in financial_fields(obj)] if 'fields' in obj else [obj]
    changed, ledger = [], []
    for index, (field, view) in enumerate(zip(fields(obj), visible, strict=True)):
        seed = f'745|{scene}|{index}|{view["field"]}'
        result, moves = _rotate(field, view, seed)
        changed.append(result)
        ledger.append(dict(field=view['field'], seed=seed, moves=moves))
    if not any(entry['moves'] for entry in ledger):
        raise ValueError(f'{scene} has no distinct reassignment at fixed digit layout')
    return ({**obj, 'fields': changed} if 'fields' in obj else changed[0]), ledger


def generate(sources, out):
    pairs, ledger = [], {}
    for path in sources:
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['world'] != 'original':
                    continue
                scene, obj = row['scene'], row['obj']
                if scene in ledger:
                    raise ValueError(f'duplicate source {scene}')
                changed, ledger[scene] = digit_control(scene, obj)
                for world, view in [('original', obj), ('changed', changed)]:
                    pairs.append(dict(scene=scene, world=world, obj=view, facts=''))
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'objects.jsonl').open('w', encoding='utf-8', newline='\n') as f:
        for pair in pairs:
            print(json.dumps(pair, ensure_ascii=False, allow_nan=False), file=f)
    record = dict(coordinates='Zero-based [target row, target column, donor row, donor column]. Unchanged cells omitted.',
                  objects_sha256=sha256((out / 'objects.jsonl').read_bytes()).hexdigest(), scenes=ledger)
    (out / 'assignments.json').write_bytes((json.dumps(record, ensure_ascii=False, indent=2) + '\n').encode())
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--objects', type=Path, action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(generate(args.objects, args.out)['objects_sha256'])
