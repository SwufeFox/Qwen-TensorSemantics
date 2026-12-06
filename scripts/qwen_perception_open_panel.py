"""Freeze eight published objects and their paired within-field controls."""
import argparse
import csv
from io import TextIOWrapper
from itertools import groupby
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

from scripts import qwen_perception_multifield as multi
from scripts import qwen_perception_treasury as treasury
from scripts.qwen_market_preflight import digest
from scripts.qwen_perception_data import MATRIX_FIELD, WEEK_FIELD, ZIP_HASH, panel, shuffle_observed_values

QUESTION = 'In three sentences, describe these measurements to a colleague who cannot see them. Choose the relationships, changes or exceptions you consider important, and support your description with evidence from the object.'
TREASURY_HASH = '4e4301522f4c71d3746d2de205b3f3dfc855b7363441d6067a1d584f099da38f'
WEEKS = (22, 24)
SEED = 74901


def originals(industry_zip, treasury_csv):
    with ZipFile(industry_zip) as archive, archive.open('30_Industry_Portfolios_Daily.csv') as raw, TextIOWrapper(raw, encoding='utf-8-sig', newline='') as text:
        assets, tables = multi.read_sections(csv.reader(text))
    quarters = {q: sorted(d for d in tables[0] if (d.month - 1) // 3 + 1 == q) for q in range(1, 5)}

    def values(day):
        return [None if tables[0][day][a] is None else float(tables[0][day][a]) for a in assets]

    for q in (1, 3):
        dates = quarters[q][5:10]
        obj = panel('matrix', dates, assets, [values(d) for d in dates], MATRIX_FIELD, 'percentage points')
        yield f'open-matrix-2025-q{q}', obj, dict(quarter=f'2025-Q{q}')
    for q in (2, 4):
        groups = [list(g) for _, g in groupby(quarters[q][5:], key=lambda d: d.isocalendar()[:2])]
        weeks = [g for g in groups if len(g) == 5][:2]
        cells = [[list(cell) for cell in zip(*(values(d) for d in week), strict=True)] for week in weeks]
        obj = panel('set', [g[-1] for g in weeks], assets, cells, WEEK_FIELD, 'percentage points')
        yield f'open-set-2025-q{q}', obj, dict(quarter=f'2025-Q{q}', source_trading_dates=[[d.isoformat() for d in g] for g in weeks])
    for index, q in enumerate((1, 3)):
        dates = quarters[q][15:20]
        _, obj = next(multi.worlds(dates, assets, tables, index))
        yield f'open-multifield-2025-q{q}', obj, dict(quarter=f'2025-Q{q}')
    records, _, _ = treasury.build(treasury_csv, weeks=WEEKS)
    for index, row in zip(WEEKS, (r for r in records if r['world'] == 'original'), strict=True):
        yield 'open-' + row['scene'], row['obj'], dict(source_week_index=index)


def generate(industry_zip, treasury_csv, out):
    sources = dict(industry_zip=digest(industry_zip), treasury_csv=digest(treasury_csv))
    if sources != dict(industry_zip=ZIP_HASH, treasury_csv=TREASURY_HASH):
        raise ValueError('source hash mismatch')
    objects, cases, enrollment, status = [], [], {}, {}
    for index, (scene, original, metadata) in enumerate(originals(industry_zip, treasury_csv)):
        seed = SEED + index
        enrollment[scene] = dict(metadata, dates=original['dates'], scene_index=index, shuffle_seed=seed)
        changed = shuffle_observed_values(original, Random(seed))
        for world, obj in [('original', original), ('changed', changed)]:
            key = f'{scene}/{world}'
            objects.append(dict(scene=scene, world=world, obj=obj, facts=''))
            cases.append(dict(id=key + '/open', scene=scene, world=world, family='open_source', question=QUESTION, gold=None))
            status[key] = 'published' if world == 'original' else 'controlled'
    out.mkdir(parents=True, exist_ok=False)
    hashes = treasury.save_inputs(out, objects, cases)
    design = dict(source_sha256=sources, seed=SEED, question=QUESTION, enrollment=enrollment, object_status=status,
                  scenes=len(enrollment), objects=len(objects), questions=len(cases), sha256=hashes)
    (out / 'design.json').write_bytes((json.dumps(design, indent=2) + '\n').encode())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--industry-zip', type=Path, required=True)
    parser.add_argument('--treasury', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    generate(args.industry_zip, args.treasury, args.out)
