"""Freeze the prospective industry and Treasury observation panels."""
import argparse
from datetime import date
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from scripts import qwen_perception_data as industry
from scripts import qwen_perception_treasury as treasury

SEED = 74811
NATURAL = ('peak_order', 'decline_breadth', 'lead_change', 'sample_overlap', 'range_containment')
WEEKS = tuple(i for i in range(26) if i not in treasury.WEEKS)[:12]
TREASURY_HASH = '4e4301522f4c71d3746d2de205b3f3dfc855b7363441d6067a1d584f099da38f'


def industry_panel(path):
    names, rows, _ = industry.read_industry_rows(path, date(2017, 1, 1), date(2020, 12, 31))
    daily = [(d, [None if v is None else float(v) for v in row]) for d, row in rows]
    weekly = industry.weeks(daily)
    rng = Random(SEED)
    objects, cases, enrollment = [], [], {}
    for family in NATURAL:
        for replica in range(2):
            scene = f'fresh-industry-{family}-{replica + 1:02}'
            worlds, coord, source = industry.scene_worlds('test', family, replica, daily, weekly, names, rng, None)
            original = worlds['original']
            prompts = industry.questions('test', family, original, coord)
            if replica == 1 and family in ('lead_change', 'range_containment'):
                prompts += industry.open_questions(original)
            enrollment[scene] = dict(source=source, dates=original['dates'], assets=original['assets'], control=industry.CONTROL[family])
            for world, obj in worlds.items():
                objects.append(dict(scene=scene, world=world, obj=obj, facts=industry.facts(obj)))
                first = (replica == 0) != (world == 'changed')
                for i, question in enumerate(prompts):
                    tag = family if i < 2 else ('open_description', 'open_followup')[i - 2]
                    cases.append(dict(id=f'{scene}/{world}/{i}', scene=scene, world=world, family=tag,
                                      question=question, gold=(first if i == 0 else not first) if i < 2 else None))
    rng.shuffle(cases)
    rng.shuffle(objects)
    return objects, cases, dict(source='Kenneth French 30 Industry Portfolios, daily value-weighted returns',
        source_sha256=industry.ZIP_HASH, seed=SEED, years=[2017, 2020], enrollment=enrollment,
        sampling='Two eligible scenes per natural family. First peak window uses the first 60 sessions and all 30 portfolios. Synthetic batch-state excluded to study resolution of published observations.',
        worlds='Original published observations, changed by the stated family control, permuted with labels and unordered batch members reordered.')


def treasury_panel(path):
    objects, cases, counts = treasury.build(path, WEEKS)
    return objects, cases, dict(source='Archived FRED DGS2/DGS5/DGS10 CSV', source_sha256=TREASURY_HASH,
        weeks=WEEKS, excluded_original_weeks=treasury.WEEKS, family_order=treasury.FAMILIES,
        enrollment=[r['scene'] for r in objects if r['world'] == 'original'], applicable_counts=counts,
        sampling='First twelve unused five-row weeks in calendar order. Families rotate and ties remain enrolled.',
        worlds='Original published quotes; changed by exchanging shortest and longest yields, exchanging first and last observed 5-year quotes, or masking the middle complete date’s 10-year quote; permuted by reordering yields and labels together.')


def generate(industry_zip, treasury_file, out):
    for path, expected in ((industry_zip, industry.ZIP_HASH), (treasury_file, TREASURY_HASH)):
        if industry.digest(path) != expected:
            raise ValueError(f'Archived source hash mismatch: {path}')
    panels = [('fresh-industry', industry_panel, industry_zip), ('fresh-treasury', treasury_panel, treasury_file)]
    for name, _, _ in panels:
        if (out / name).exists():
            raise FileExistsError(out / name)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as stage:
        for name, build, path in panels:
            directory = Path(stage) / name
            objects, cases, design = build(path)
            hashes = treasury.save_inputs(directory, objects, cases)
            design.update(scenes=len(design['enrollment']), objects=len(objects), questions=len(cases),
                          binary=sum(c['gold'] is not None for c in cases), open=sum(c['gold'] is None for c in cases), sha256=hashes)
            (directory / 'design.json').write_bytes((json.dumps(design, indent=2) + '\n').encode())
        for name, _, _ in panels:
            (Path(stage) / name).rename(out / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--industry-zip', required=True, type=Path)
    parser.add_argument('--treasury', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    generate(args.industry_zip, args.treasury, args.out)


if __name__ == '__main__':
    main()
