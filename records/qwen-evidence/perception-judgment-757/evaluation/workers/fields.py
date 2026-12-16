"""Reconstruct semantic references for both orders of the French industry fields."""
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path
import re


def field_scores(obj, *, advantage):
    definitions, _ = json.JSONDecoder().raw_decode(obj['field'].split('Field definitions: ', 1)[1])
    equal, = (k for k, v in definitions.items() if 'stocks weighted equally' in v)
    market, = (k for k, v in definitions.items() if 'stocks weighted by market capitalization' in v)
    columns = [json.loads(label) for label in obj['axes'][1]['labels']]
    if set(definitions) != {equal, market} or len({tuple(c) for c in columns}) != len(columns):
        raise ValueError('expected unique date-field observations')
    result = {}
    for name, row in zip(obj['axes'][0]['labels'], obj['values'], strict=True):
        dates = defaultdict(dict)
        for (date, key), value in zip(columns, row, strict=True):
            if value is None:
                raise ValueError('the complete-field diagnostic requires observed data')
            dates[date][key] = Decimal(str(value))
        if any(set(d) != {equal, market} for d in dates.values()):
            raise ValueError('incomplete date-field pairs')
        result[name] = max(d[equal] - d[market] if advantage else d[equal] for d in dates.values())
    return result, equal, market


def leaders(scores):
    best = max(scores.values())
    return sorted(n for n, v in scores.items() if v == best)


def replace_names(options, old, new):
    # Replace simultaneously so a name shared by old and new references cannot be moved twice.
    rename = dict(zip(old, new, strict=True))
    pat = r'(?<!\w)(?:' + '|'.join(map(re.escape, old)) + r')(?!\w)'
    return {k: [re.sub(pat, lambda m: rename[m.group()], text) for text in pair] for k, pair in options.items()}


def reconstruct(archive, variant):
    panel = archive / ('panel' if variant == 'whole' else 'evaluation/digits/panel')
    folder = archive / 'evaluation' / ('sensitivity' if variant == 'whole' else 'digits')
    data = {(v['scene'], v['world']): v['obj'] for v in map(json.loads, (panel / 'test.objects.jsonl').read_bytes().splitlines())}
    entries = json.loads((folder / 'targets.json').read_bytes())['disjoint']
    corrected, changes, check = [], [], {}
    for item in entries:
        scene, options = item['scene'], item['examples']
        if not scene.startswith('two-fields-'):
            corrected.append(item)
            continue
        old = [s.removesuffix('.').split()[-1] for s in options['name']]
        advantage = 'positive daily gap' in options['name'][0]
        rows = []
        for world in ('original', 'changed'):
            scores, eq, cap = field_scores(data[scene, world], advantage=advantage)
            assert field_scores(data['permuted-' + scene, world], advantage=advantage)[0] == scores
            rows.append(dict(world=world, equal_weighted=eq, market_cap_weighted=cap, leaders=leaders(scores),
                             scores={name: str(value) for name, value in scores.items()}))
        if any(len(r['leaders']) != 1 for r in rows) or rows[0]['leaders'] == rows[1]['leaders']:
            check[scene] = dict(old=old, new=None, by_world=rows, excluded='no unique change of leader')
            continue
        new = [r['leaders'][0] for r in rows]
        revised = dict(scene=scene, examples=replace_names(options, old, new))
        corrected.append(revised)
        check[scene] = dict(old=old, new=new, by_world=rows)
        if old != new:
            changes.append(revised)
    return corrected, changes, check


def build(archive):
    whole, whole_delta, full = reconstruct(archive, 'whole')
    digits, digits_delta, partial = reconstruct(archive, 'digits')
    visible = json.loads((archive / 'evaluation/both-subjects/targets.json').read_bytes())['disjoint']
    fixed = []
    for entry in visible:
        row = partial.get(entry['scene'])
        if row and row['new'] is None:
            continue
        if row is None or row['old'] == row['new']:
            fixed.append(entry)
        else:
            fixed.append(dict(scene=entry['scene'], examples=replace_names(entry['examples'], row['old'], row['new'])))
    return dict(whole=whole, digits=digits, both=fixed, whole_delta=whole_delta, digits_delta=digits_delta,
                both_delta=[r for r in fixed if r not in visible], checks=dict(whole=full, digits=partial))


if __name__ == '__main__':
    source = Path(__file__).resolve().parents[3] / 'perception-view-756'
    print(json.dumps(build(source), ensure_ascii=False, indent=2))
