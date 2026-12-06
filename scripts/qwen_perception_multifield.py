"""Freeze the 2025 quarterly industry weighting comparison panel."""
import argparse
import csv
from datetime import date
from io import TextIOWrapper
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.qwen_market_preflight import daily_value, digest
from scripts.qwen_perception_data import ZIP_HASH
from scripts.qwen_perception_treasury import save_inputs
from tensor_semantics.protocol import normalization

TITLES = ('Average Value Weighted Returns -- Daily', 'Average Equal Weighted Returns -- Daily')
DEFS = (
    'Daily industry portfolio return with stocks weighted by market capitalization. Raw percentage points. True mask means observed, false means missing.',
    'Daily industry portfolio return with stocks weighted equally. Raw percentage points. True mask means observed, false means missing.',
)
ANCHORS = ('Food', 'Oil', 'Fin', 'Util')
WORLDS = ('original', 'changed', 'definitions', 'both', 'permuted')
FAMILIES = ('negative_breadth', 'daily_wins', 'same_sign')
OPEN = 'Explain this whole object to a reader. Support your explanation with numbers, dates and named industries, and describe what the observations can establish.'


def read_sections(rows, year=2025):
    prefix = f'{year:04d}'
    sections = {}
    reader = iter(rows)
    for row in reader:
        if len(row) != 1 or row[0].strip() not in TITLES:
            continue
        title = row[0].strip()
        header = next(reader)
        names = [name.strip() for name in header[1:]]
        if title in sections or header[0].strip() or len(names) != 30 or len(set(names)) != 30 or '' in names:
            raise ValueError(f'invalid or duplicate section {title}')
        table = {}
        sections[title] = names, table
        for row in reader:
            if not row or not row[0].strip():
                break
            stamp = row[0].strip()
            if stamp.startswith(prefix):
                day = date.fromisoformat(stamp)
                if day in table or len(row) != len(header):
                    raise ValueError(f'invalid row for {day} in {title}')
                table[day] = {name: daily_value(cell) for name, cell in zip(names, row[1:], strict=True)}
    if set(sections) != set(TITLES) or set(sections[TITLES[0]][0]) != set(sections[TITLES[1]][0]):
        raise ValueError('expected matching industry universes in both daily sections')
    return sections[TITLES[0]][0], [sections[t][1] for t in TITLES]


def field(name, definition, values):
    result = dict(name=name, kind='matrix', unit='percentage points', mapping='identity', definition=definition,
                  values=values, mask=[[v is not None for v in row] for row in values])
    result['norm'] = normalization(result)
    return result


def worlds(dates, assets, tables, index):
    payloads = [[[None if table[d][a] is None else float(table[d][a]) for a in assets] for d in dates] for table in tables]
    for world in WORLDS:
        fields = []
        for slot, name in enumerate(('F', 'G')):
            scheme = slot ^ (index % 2)
            fields.append(field(name, DEFS[scheme ^ (world in ('definitions', 'both'))],
                                payloads[scheme ^ (world in ('changed', 'both'))]))
        if world == 'permuted':
            fields.reverse()
        yield world, dict(dates=[d.isoformat() for d in dates], assets=assets,
                          axes=['time (trading date ascending)', 'asset (named industry portfolio)'], fields=fields)


def measures(obj):
    by_scheme = {f['definition']: f for f in obj['fields']}
    cap, equal = (by_scheme[k] for k in DEFS)
    breadth, industries = [], {a: [0, 0, 0] for a in obj['assets']}
    first = {}
    for i, _ in enumerate(obj['dates']):
        cap_neg = equal_neg = observed = 0
        for j, a in enumerate(obj['assets']):
            c, e = (f['values'][i][j] if f['mask'][i][j] else None for f in (cap, equal))
            if i == 0:
                first[a] = (c, e)
            if c is None or e is None:
                continue
            observed += 1
            cap_neg += c < 0
            equal_neg += e < 0
            industries[a][0 if e > c else 1 if e < c else 2] += 1
        breadth.append((cap_neg, equal_neg, observed))
    return breadth, industries, first


def facts(obj, breadth, industries, first):
    lines = [f"{f['name']}: {f['definition']}" for f in obj['fields']]
    lines.append('Negative counts (capitalization-weighted, equal-weighted, jointly observed industries):')
    lines.extend(f'{d}: {c}, {e}, {n}' for d, (c, e, n) in zip(obj['dates'], breadth, strict=True))
    lines.append(f"Five-date equal-weight wins, losses, ties on observed pairs; {obj['dates'][0]} returns (capitalization-weighted, equal-weighted) in percentage points:")
    for a, (w, l, t) in industries.items():
        quotes = ', '.join('missing' if v is None else str(v) for v in first[a])
        lines.append(f'{a}: {w}, {l}, {t}; {quotes}')
    return '\n'.join(lines)


def judgments(metrics, anchor, index):
    breadth, industries, first = metrics
    c, e, _ = breadth[-1]
    w, l, _ = industries[anchor]
    a, b = first[anchor]
    same = a is not None and b is not None and (a > 0) - (a < 0) == (b > 0) - (b < 0)
    return (e > c if index % 2 else c > e, l > w if index % 2 else w > l, same)


def build(path, *, session_offset=0):
    if session_offset < 0:
        raise ValueError('session offset must be nonnegative')
    with ZipFile(path) as z, z.open('30_Industry_Portfolios_Daily.csv') as raw, TextIOWrapper(raw, encoding='utf-8-sig', newline='') as text:
        assets, tables = read_sections(csv.reader(text))
    common = sorted(tables[0].keys() & tables[1].keys())
    objects, cases, enrollment = [], [], {}
    for i, anchor in enumerate(ANCHORS):
        dates = [d for d in common if (d.month - 1) // 3 == i][session_offset:session_offset + 5]
        if len(dates) != 5:
            raise ValueError(f'incomplete quarter {i + 1}')
        scene = f'multifield-2025-q{i + 1}'
        if session_offset:
            scene += f'-session-{session_offset + 1}'
        enrollment[scene] = dict(dates=[d.isoformat() for d in dates], anchor=anchor)
        more, other = ('capitalization', 'equal') if i % 2 == 0 else ('equal', 'capitalization')
        questions = [f'On {dates[-1]}, among industries with both returns observed, did {more} weighting produce more negative industry returns than {other} weighting?',
                     f'For {anchor} over these five dates, counting only dates with both returns observed, did {other} weighting have more daily wins (higher returns) than losses against {more} weighting?',
                     f'On {dates[0]}, were both returns for {anchor} observed and of the same sign (negative, zero or positive)?']
        for world, obj in worlds(dates, assets, tables, i):
            metrics = measures(obj)
            objects.append(dict(scene=scene, world=world, obj=obj, facts=facts(obj, *metrics)))
            prompts = list(zip(FAMILIES, questions, judgments(metrics, anchor, i), strict=True))
            if world in ('original', 'changed', 'definitions'):
                prompts.append(('open_multifield', OPEN, None))
            for family, question, gold in prompts:
                cases.append(dict(id=f'{scene}/{world}/{family}', scene=scene, world=world, family=family, question=question, gold=gold))
    return objects, cases, enrollment


def generate(path, out):
    if digest(path) != ZIP_HASH:
        raise ValueError('industry archive source hash mismatch')
    objects, cases, enrollment = build(path)
    out.mkdir(parents=True, exist_ok=False)
    hashes = save_inputs(out, objects, cases)
    design = dict(source='Kenneth French 30 Industry Portfolios daily CSV, value-weighted and equal-weighted sections', source_sha256=ZIP_HASH,
                  sampling='First five common trading dates of each quarter in 2025, all industries, no filtering on ties or outcomes.',
                  enrollment=enrollment, worlds=dict(original='Published values and definitions.', changed='Exchange value and mask payloads.',
                  definitions='Exchange definitions.', both='Exchange definitions and payloads.', permuted='Reverse complete field order.'),
                  mask='True means observed. Missing values are null with a false mask. Returns are raw percentage points.',
                  scenes=len(enrollment), objects=len(objects), questions=len(cases), binary=sum(c['gold'] is not None for c in cases),
                  open=sum(c['gold'] is None for c in cases), sha256=hashes)
    (out / 'design.json').write_bytes((json.dumps(design, indent=2) + '\n').encode())


def product_columns(obj, *, adjacent):
    """Expose an explicit (industry, field) product axis for same-unit scalar fields."""
    from scripts.qwen_perception_interface import financial_fields

    fields = list(financial_fields(obj))
    units = {field['unit'] for _, field in fields}
    if len(units) != 1 or any(field['kind'] != 'matrix' for _, field in fields):
        raise ValueError('a product-column panel requires same-unit scalar fields')
    definitions = {field['field']: definition for definition, field in fields}
    if len(definitions) != len(fields):
        raise ValueError('field names must be unique')
    industries = range(len(obj['assets']))
    field_indices = range(len(fields))
    coordinates = ([(j, i) for j in industries for i in field_indices] if adjacent else
                   [(j, i) for i in field_indices for j in industries])
    description = ('Daily returns of named industry portfolios. Column labels are (industry, field) pairs. '
                   'Field definitions: ' + json.dumps(definitions, ensure_ascii=False, sort_keys=True)
                   + '. Original axes: ' + json.dumps(obj['axes'], ensure_ascii=False))
    labels = [json.dumps([obj['assets'][j], fields[i][1]['field']], ensure_ascii=False, separators=(',', ':'))
              for j, i in coordinates]
    values = [[fields[i][1]['values'][t][j] for j, i in coordinates] for t in range(len(obj['dates']))]
    return dict(kind='matrix', field=description, unit=next(iter(units)), dates=obj['dates'], assets=labels, values=values)


def generate_layouts(path, out):
    if digest(path) != ZIP_HASH:
        raise ValueError('industry archive source hash mismatch')
    if out.exists():
        raise FileExistsError(out)
    objects, cases, enrollment = build(path, session_offset=30)
    worlds = {'original', 'changed', 'definitions'}
    cases = [c for c in cases if c['world'] in worlds and c['family'] in ('negative_breadth', 'daily_wins')]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary) / 'release'
        for name in ('blocked', 'adjacent'):
            rows = [dict(scene=r['scene'], world=r['world'], obj=product_columns(r['obj'], adjacent=name == 'adjacent'), facts='')
                    for r in objects if r['world'] in worlds]
            directory = stage / name
            hashes = save_inputs(directory, rows, cases)
            design = dict(source='Both published French 30-industry daily portfolio weighting schemes', source_sha256=ZIP_HASH,
                          sampling='Trading sessions 31 through 35 of each 2025 quarter, all industries and both fields.',
                          layout=name, enrollment=enrollment, worlds=sorted(worlds), questions=len(cases), sha256=hashes)
            (directory / 'design.json').write_bytes((json.dumps(design, indent=2) + '\n').encode())
        stage.rename(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--industry-zip', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--layout-study', action='store_true', help='generate equal-length product-axis orders on a separate four-window release')
    args = parser.parse_args()
    if args.layout_study:
        generate_layouts(args.industry_zip, args.out)
    else:
        generate(args.industry_zip, args.out)
