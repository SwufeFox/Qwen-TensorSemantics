"""Construct a held-out Treasury transfer panel from the archived FRED release."""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path


COLUMNS = ('DGS2', 'DGS5', 'DGS10')
NAMES = ('2-year', '5-year', '10-year')
FIELD = 'US Treasury constant-maturity annualized yield, quoted on an investment basis'
UNIT = 'percent per year'
WEEKS = (0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25)
FAMILIES = ('curve_orientation', 'period_repricing', 'evidence_sufficiency')


def instrument_facts(obj, decimal_places=2):
    """A dated ledger and daily rankings, identical across requests about this object."""
    lines = [f"This ledger records {obj['field']}. The units are {obj['unit']}."]
    for day, row in zip(obj['dates'], obj['values'], strict=True):
        quotes = ['unreported' if v is None else f'{v:.{decimal_places}f}%' for v in row]
        pairs = sorted(((v, name) for name, v in zip(obj['assets'], row, strict=True) if v is not None), reverse=True)
        ranks = []
        for value in sorted({v for v, _ in pairs}, reverse=True):
            ranks.append(' = '.join(name for v, name in pairs if v == value))
        ledger = ', '.join(f'{name} {quote}' for name, quote in zip(obj['assets'], quotes, strict=True))
        lines.append(f"{day}: {ledger}." + (' Descending yields: ' + ' > '.join(ranks) + '.' if ranks else ' No quotes.'))
    return '\n'.join(lines)


def questions(family, first, last, chosen):
    if family == 'curve_orientation':
        return ["On every date with both quotes, would a holder of the shortest maturity have seen a higher quoted yield than a holder of the longest maturity?",
                "On at least one date with both quotes, was the shortest-maturity yield at or below the longest-maturity yield?"]
    if family == 'period_repricing':
        return [f"Comparing the first and last available 5-year observations in the period {first} through {last}, would it be accurate to describe the 5-year yield as having risen?",
                f"Comparing the first and last available 5-year observations in the period {first} through {last}, did the 5-year yield finish unchanged or lower?"]
    return [f"Could an analyst compare the shortest and longest maturities on {chosen} using only reported yields on that date?",
            f"Would comparing the shortest and longest maturities on {chosen} require supplying at least one unavailable observation?"]


def truth(obj, family, chosen):
    a, b, c = (obj['assets'].index(n) for n in NAMES)
    rows = obj['values']
    if family == 'curve_orientation':
        both = [(r[a], r[c]) for r in rows if r[a] is not None and r[c] is not None]
        if not both:
            raise ValueError('no simultaneous 2- and 10-year observations')
        return all(left > right for left, right in both)
    if family == 'period_repricing':
        series = [r[b] for r in rows if r[b] is not None]
        if len(series) < 2:
            raise ValueError('insufficient 5-year observations')
        return series[-1] > series[0]
    day = rows[obj['dates'].index(chosen)]
    return day[a] is not None and day[c] is not None


def build(path, weeks=WEEKS):
    with path.open(encoding='utf-8-sig', newline='') as f:
        source = list(csv.DictReader(f))
    if len(source) != 130 or tuple(source[0]) != ('observation_date', *COLUMNS):
        raise ValueError('expected the archived 26-week FRED release')
    objects, cases = [], []
    counts = {'flipped': 0, 'stable_edits': 0}
    for ordinal, week in enumerate(weeks):
        family = FAMILIES[ordinal % len(FAMILIES)]
        records = source[week * 5: week * 5 + 5]
        days = [r['observation_date'] for r in records]
        values = [[float(Decimal(r[k])) if r[k] not in ('', '.') else None for k in COLUMNS] for r in records]
        complete = [d for d, row in enumerate(values) if all(v is not None for v in row)]
        chosen = days[complete[len(complete) // 2]]
        scene = 'treasury-' + days[0]
        changed = [row.copy() for row in values]
        if family == 'curve_orientation':
            for row in changed:
                row[0], row[2] = row[2], row[0]
        elif family == 'period_repricing':
            avail = [d for d, row in enumerate(values) if row[1] is not None]
            i, j = avail[0], avail[-1]
            changed[i][1], changed[j][1] = changed[j][1], changed[i][1]
        else:
            changed[days.index(chosen)][2] = None
        permutation = (1, 2, 0) if ordinal % 2 else (2, 0, 1)
        views = [('original', list(NAMES), values), ('changed', list(NAMES), changed),
                 ('permuted', [NAMES[j] for j in permutation], [[row[j] for j in permutation] for row in values])]
        expected = {}
        for world, names, table in views:
            obj = dict(kind='matrix', dates=days, assets=names, values=table, field=FIELD, unit=UNIT)
            objects.append(dict(scene=scene, world=world, obj=obj, facts=instrument_facts(obj)))
            good = truth(obj, family, chosen)
            expected[world] = good
            for q, question in enumerate(questions(family, days[0], days[-1], chosen)):
                cases.append(dict(id=f'{scene}/{world}/q{q}', scene=scene, world=world, family=family,
                                  question=question, gold=good if q == 0 else not good))
            if ordinal in (0, 4, 8):
                cases.append(dict(id=f'{scene}/{world}/open', scene=scene, world=world,
                                  family='open_treasury', question='Brief a reader on this yield table. Give one notable relationship, the instruments or dates it refers to, and one claim that the displayed evidence cannot establish.', gold=None))
        assert expected['permuted'] == expected['original']
        counts['flipped' if expected['original'] != expected['changed'] else 'stable_edits'] += 1
    return objects, cases, counts


def save_inputs(directory, objects, cases):
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for filename, items in [('test.objects.jsonl', objects), ('test.cases.jsonl', cases)]:
        data = ''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in items).encode()
        (directory / filename).write_bytes(data)
        hashes[filename] = hashlib.sha256(data).hexdigest()
    return hashes


def scale_diagnostic(directory, objects):
    originals = [record for record in objects if record['world'] == 'original'][::3]
    enrolled = {record['scene'] for record in originals}
    prompts = ('Were all reported annualized Treasury yields in this table at least one percent?',
               'Did any reported annualized Treasury yield in this table fall below one percent?')
    controls, cases = [], []
    for record in objects:
        if record['scene'] not in enrolled or record['world'] == 'changed':
            continue
        scene = record['scene'] + '-absolute-scale'
        original = record['obj']
        views = [(record['world'], original, 2)]
        if record['world'] == 'original':
            scaled = [[None if v is None else float(Decimal(str(v)).scaleb(-1)) for v in row] for row in original['values']]
            views.append(('changed', dict(original, values=scaled), 3))
        for world, obj, places in views:
            good = all(v >= 1 for row in obj['values'] for v in row if v is not None)
            controls.append(dict(scene=scene, world=world, obj=obj, facts=instrument_facts(obj, places)))
            for i, question in enumerate(prompts):
                cases.append(dict(id=f'{scene}/{world}/{i}', scene=scene, world=world, family='absolute_yield',
                                  question=question, gold=good if i == 0 else not good))
    hashes = save_inputs(directory, controls, cases)
    design = dict(source='Supplement to the fixed FRED Treasury panel; every third enrolled original week.',
                  purpose='Absolute-scale diagnostic. Dividing every observed quote by ten preserves rankings, missingness and exact integer coefficients at the corresponding finer common power. The decoder sees the scale and the original physical unit.',
                  scenes=sorted(enrolled), objects=len(controls), cases=len(cases), sha256=hashes)
    (directory / 'design.json').write_bytes((json.dumps(design, indent=2) + '\n').encode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('records/qwen-bottleneck/treasury/yields.csv'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--scale-out', type=Path, help='optional independent absolute-yield diagnostic')
    args = p.parse_args()
    objects, cases, counts = build(args.source)
    hashes = save_inputs(args.out, objects, cases)
    if args.scale_out:
        scale_diagnostic(args.scale_out, objects)
    design = dict(source='Archived FRED DGS2/DGS5/DGS10 CSV, 2024-01-01 through 2024-06-28',
                  source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(), weeks=WEEKS,
                  sampling='Fixed week indices and families rotating in order before evaluating any weights; all ties retained.',
                  worlds={'original':'published observations','changed':'synthetic, swap the two maturity columns, swap the first and last valid 5-year values, or mask one originally observed 10-year quote according to the family',
                          'permuted':'all three yields and their public labels reordered together'},
                  family_order=FAMILIES, unit=UNIT, use='cross-domain transfer only',
                  training_exposure='No Treasury objects in the current adapter fit. The public archived source was used in a prior separate numerical-head study.',
                  applicable_counts=counts, scenes=len(WEEKS), objects=len(objects), questions=len(cases),
                  open_audit='Check claims against recorded dates, maturities, observed signs/ranks and missingness. General caveats alone do not demonstrate use of data.',
                  sha256=hashes)
    (args.out / 'design.json').write_bytes((json.dumps(design, indent=2) + '\n').encode())
    print(json.dumps(design))


if __name__ == '__main__':
    main()
