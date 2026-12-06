"""Freeze eight financial windows and their four coordinate/value views (CPU only)."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
from io import TextIOWrapper
from itertools import groupby
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

from scripts import qwen_perception_multifield as multi
from scripts import qwen_perception_treasury as treasury
from scripts.qwen_market_preflight import FRED_SERIES, LOOKBACK, digest, fred_training_rows
from scripts.qwen_perception_data import MATRIX_FIELD, WEEK_FIELD, ZIP_HASH, jsonl, panel, shuffle_observed_values
from scripts.qwen_perception_interface import financial_fields
from scripts.qwen_perception_open_panel import QUESTION
from tensor_semantics.protocol import normalization

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'records/qwen-evidence/perception-744'
CACHE = ROOT / 'runs/qwen-market-preflight'
ZIP = CACHE / '30_Industry_Portfolios_daily_CSV.zip'
CSV = CACHE / 'fred-treasury-train.csv'
MEMBER = '30_Industry_Portfolios_Daily.csv'
OUT = STUDY / 'object-alignment/views'
FRED_HASH = '4a14be1c5a03e5072411af6b0d58b19fe903aa6e85d46e8f857868b898295d1f'
PAIR_HASH = '065aab57e2471c138cbd8476e791f827059e35a711f55996223b844efbee3929'
SEED = 755
GROUPS = ('daily', 'unordered', 'two-fields', 'treasury')
MATURITIES = ('1-month', '3-month', '6-month', '1-year', '2-year', '3-year', '5-year', '7-year', '10-year', '20-year', '30-year')
PRIOR = ('data/train.jsonl', 'data/dev.objects.jsonl', 'data/test.objects.jsonl', 'treasury/test.objects.jsonl',
         'fresh-industry/test.objects.jsonl', 'fresh-treasury/test.objects.jsonl', 'multifield/test.objects.jsonl',
         'open-source/test.objects.jsonl', 'field-order/adjacent/test.objects.jsonl', 'field-order/blocked/test.objects.jsonl',
         'grounded-captions/open/test.objects.jsonl', 'grounded-captions/train-pairs.jsonl')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def key(*parts):
    return sha256('|'.join(map(str, (SEED, *parts))).encode('utf-8')).hexdigest()


def dump_json(path, data):
    path.write_bytes((json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8'))


def french_scan(path, selected=None):
    """Read the actual CSV header of each section. On replay retain the untouched cell strings."""
    calendar, ledger = [], []
    with ZipFile(path) as archive, archive.open(MEMBER) as raw, TextIOWrapper(raw, encoding='utf-8-sig', newline='') as text:
        reader = csv.reader(text)
        for line in reader:
            if len(line) != 1 or line[0].strip() not in multi.TITLES:
                continue
            section = line[0].strip()
            columns = [v.strip() for v in next(reader)[1:]]
            for line in reader:
                if not line or not line[0].strip():
                    break
                day = date.fromisoformat(line[0].strip())
                if selected is None:
                    if section == multi.TITLES[0]:
                        calendar.append(day)
                elif (section, day) in selected:
                    require(len(line) == 1 + len(columns), 'French CSV width mismatch')
                    ledger.append(dict(source='French', section=section, date=day.isoformat(), csv_line=reader.line_num,
                                       columns=columns, raw_cells=line[1:]))
            if selected is None and calendar:
                break
    return ledger if selected is not None else calendar


def exclusions(study, calendar, fred_rows, extra_files=()):
    weeks = defaultdict(list)
    for day in calendar:
        weeks[day.isocalendar()[:2]].append(day)
    all_dates = {'French': set(), 'FRED': set()}
    files = {}
    for filename in dict.fromkeys((*PRIOR, *extra_files)):
        path = study / filename
        checksum = digest(path)
        if filename.endswith('train-pairs.jsonl'):
            require(checksum == PAIR_HASH, 'wrong training pair corpus')
        dates = defaultdict(set)
        sources = Counter()
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if row.get('world', 'original') != 'original':
                    continue
                obj = row['obj'] if 'obj' in row else row['original']
                if 'changed' in row:
                    require(row['changed']['dates'] == obj['dates'], 'pair dates differ')
                field = obj.get('field', '')
                if field.startswith('synthetic '):
                    sources['synthetic station'] += 1
                    continue
                if field == treasury.FIELD:
                    source = 'FRED'
                else:
                    require('fields' in obj or 'industry' in field, f'unknown source in {filename}')
                    source = 'French'
                sources[source] += 1
                for stamp in obj['dates']:
                    day = date.fromisoformat(stamp)
                    if field == WEEK_FIELD:
                        members = weeks[day.isocalendar()[:2]]
                        require(members and members[-1] == day, f'unknown French week ending {day}')
                        dates[source].update(members)
                    else:
                        dates[source].add(day)
        files[filename] = dict(sha256=checksum, originals_by_source=sources,
                               directly_represented_dates={s: sorted(d.isoformat() for d in days) for s, days in dates.items()})
        for source, selected in dates.items():
            all_dates[source].update(selected)

    # Earlier Treasury work sampled pairs of maturities inside larger published windows.
    # Reserve their entire date spans separately from the directly enrolled 744 objects.
    fred_days = [day for day, _ in fred_rows]
    guards = {}
    for name in ('native-tensor-qa/a100-seed741/treasury/summary.json', 'market-preflight/summary.json'):
        path = study.parent / name
        metadata = json.loads(path.read_bytes())
        if name.startswith('market-preflight'):
            block = metadata['fred']
            ends = [block['sample_last']]
        else:
            ends = metadata['decision_dates']
        reserved = set()
        windows = []
        for end in ends:
            i = fred_days.index(date.fromisoformat(end))
            days = fred_days[i + 1 - LOOKBACK:i + 1]
            require(len(days) == LOOKBACK, 'short prior Treasury lookback')
            reserved.update(days)
            windows.append([days[0].isoformat(), end])
        guards[name] = dict(sha256=digest(path), lookback_rows=LOOKBACK, inclusive_windows=windows)
        all_dates['FRED'].update(reserved)
    return all_dates, files, guards


def quarter(day):
    return f'{day.year}-Q{(day.month - 1) // 3 + 1}'


def full_weeks(days):
    result = []
    for _, grouped in groupby(days, key=lambda d: d.isocalendar()[:2]):
        week = tuple(grouped)
        if tuple(d.weekday() for d in week) == (0, 1, 2, 3, 4):
            result.append(week)
    return result


def choose_windows(french_days, fred_rows, prior):
    sessions = sorted(french_days)
    five = [tuple(sessions[i:i + 5]) for i in range(len(sessions) - 4)]
    weeks = full_weeks(sessions)
    pairs = [a + b for a, b in zip(weeks, weeks[1:]) if b[0] - a[0] == timedelta(days=7)]
    curves = full_weeks(day for day, row in fred_rows if day.year == 2016 and any(v is not None for v in row))
    candidates = {'unordered': pairs, 'daily': five, 'two-fields': five, 'treasury': curves}
    reserved = {'French': set(), 'FRED': set()}
    selected, decisions = {}, []
    for group, windows in candidates.items():
        source = 'FRED' if group == 'treasury' else 'French'
        selected[group] = []
        quarters = set()
        ordered = sorted((key('window', group, *(d.isoformat() for d in w)), w) for w in windows)
        for rank, (rank_key, w) in enumerate(ordered, 1):
            q = quarter(w[0])
            if quarter(w[-1]) != q:
                status = 'crosses quarter'
            elif prior[source].intersection(w):
                status = 'prior same-source dates'
            elif reserved[source].intersection(w):
                status = 'already enrolled same-source dates'
            elif q in quarters:
                status = 'quarter already enrolled for group'
            elif len(selected[group]) == 2:
                status = 'quota filled'
            else:
                status = 'selected'
                selected[group].append(w)
                reserved[source].update(w)
                quarters.add(q)
            decisions.append(dict(group=group, rank=rank, sha256=rank_key, first=w[0].isoformat(), last=w[-1].isoformat(), status=status))
        require(len(selected[group]) == 2, f'no disjoint pair of windows for {group}')
    return selected, decisions


def source_object(group, days, assets, tables, fred, index):
    if group == 'two-fields':
        return next(multi.worlds(days, assets, tables, index))[1]
    if group == 'treasury':
        values = [[None if v is None else float(v) for v in fred[d]] for d in days]
        return panel('matrix', days, list(MATURITIES), values, treasury.FIELD, treasury.UNIT)
    values = [[None if tables[0][d][a] is None else float(tables[0][d][a]) for a in assets] for d in days]
    if group == 'unordered':
        bags = [[list(cell) for cell in zip(*values[i:i + 5], strict=True)] for i in (0, 5)]
        return panel('set', (days[4], days[9]), assets, bags, WEEK_FIELD, 'percentage points')
    return panel('matrix', days, assets, values, MATRIX_FIELD, 'percentage points')


def fields(obj):
    return obj['fields'] if 'fields' in obj else [obj]


def reindex(obj, order):
    require(sorted(order) == list(range(len(obj['assets']))), 'invalid column bijection')
    result = {**obj, 'assets': [obj['assets'][j] for j in order]}
    def apply(field):
        return {**field, **{k: [[row[j] for j in order] for row in field[k]]
                            for k in ('values', 'mask', 'lengths') if k in field}}
    if 'fields' in obj:
        result['fields'] = [apply(f) for f in obj['fields']]
        return result
    return apply(result)


def visible_fields(obj):
    if 'fields' in obj:
        for field in obj['fields']:
            require(field['norm'] == normalization(field), 'normalization metadata mismatch')
        return [f for _, f in financial_fields(obj)]
    return [obj]


def members(field):
    for row in field['values']:
        for cell in row:
            yield cell if field['kind'] == 'set' else [cell]


def make_views(scene, original):
    order = sorted(range(len(original['assets'])), key=lambda j: key('column', scene, original['assets'][j]))
    require(order != list(range(len(order))), 'identity column permutation')
    inverse = [order.index(j) for j in range(len(order))]
    seeds = [int(key('values', scene, i), 16) for i in range(len(fields(original)))]
    changed_fields = [shuffle_observed_values(f, Random(seed)) for f, seed in zip(fields(original), seeds, strict=True)]
    changed = {**original, 'fields': changed_fields} if 'fields' in original else changed_fields[0]
    controls = []
    for first, second, seed in zip(visible_fields(original), visible_fields(changed), seeds, strict=True):
        old, new = list(members(first)), list(members(second))
        require([[v is None for v in cell] for cell in old] == [[v is None for v in cell] for cell in new], 'active mask or bag size changed')
        old_values = [v for cell in old for v in cell if v is not None]
        new_values = [v for cell in new for v in cell if v is not None]
        donors = list(range(len(old_values)))
        Random(seed).shuffle(donors)
        require(new_values == [old_values[k] for k in donors], 'within-field source permutation failed replay')
        require(any(Counter(a) != Counter(b) for a, b in zip(old, new, strict=True)), 'identical visible field after reassignment')
        controls.append(dict(field=first['field'], seed_hex=f'{seed:064x}', observed_donor_indices=donors))
    worlds = dict(original=original, changed=changed, permuted=reindex(original, order), changed_permuted=reindex(changed, order))
    for base, other in ((original, worlds['permuted']), (changed, worlds['changed_permuted'])):
        require(reindex(other, inverse) == base, 'column permutation failed inverse replay')
        for f, g in zip(visible_fields(base), visible_fields(other), strict=True):
            require(reindex(g, inverse) == f, 'rendered field failed inverse replay')
    return worlds, dict(new_to_old_columns=order, old_to_new_columns=inverse, fields=controls)


def raw_cells(industry, fred, enrolled):
    selections = {(section, day) for group in GROUPS[:-1] for w in enrolled[group] for day in w
                  for section in (multi.TITLES if group == 'two-fields' else multi.TITLES[:1])}
    ledger = french_scan(industry, selections)
    selected_fred = {day.isoformat() for w in enrolled['treasury'] for day in w}
    with fred.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        require(header == ['observation_date', *FRED_SERIES], 'Treasury series mismatch')
        for row in reader:
            if row[0] in selected_fred:
                require(len(row) == len(header), 'Treasury width mismatch')
                ledger.append(dict(source='FRED', section='yields', date=row[0], csv_line=reader.line_num,
                                   columns=header[1:], raw_cells=row[1:]))
    index = {(r['section'], r['date']): dict(zip(r['columns'], r['raw_cells'], strict=True)) for r in ledger}
    require(len(index) == len(ledger) == len(selections) + len(selected_fred), 'duplicated or missing source row')
    return ledger, index


def verify_original(obj, group, dates, raw):
    cells = observed = 0
    for i, field in enumerate(visible_fields(obj)):
        if group == 'treasury':
            section, columns = 'yields', FRED_SERIES
            require(obj['assets'] == list(MATURITIES), 'Treasury maturity label mismatch')
        else:
            scheme = multi.DEFS.index(obj['fields'][i]['definition']) if group == 'two-fields' else 0
            section, columns = multi.TITLES[scheme], obj['assets']
        values = []
        for day in dates:
            record = raw[section, day.isoformat()]
            require(set(columns) == set(record), 'missing source columns')
            row = []
            for column in columns:
                literal = record[column].strip()
                value = None if literal in ('', '.') else Decimal(literal)
                if group != 'treasury' and value in (Decimal('-99.99'), Decimal('-999')):
                    value = None
                row.append(value)
            values.append(row)
        if group == 'unordered':
            values = [[list(cell) for cell in zip(*values[j:j + 5], strict=True)] for j in (0, 5)]
        expected = dict(kind=field['kind'], values=values)
        stamps = dates[4::5] if group == 'unordered' else dates
        require(field['dates'] == [day.isoformat() for day in stamps], 'source date coordinate mismatch')
        for wanted, actual in zip(members(expected), members(field), strict=True):
            require(wanted == [None if v is None else Decimal(str(v)) for v in actual], 'source observation mismatch')
            cells += len(actual)
            observed += sum(v is not None for v in actual)
    return dict(source_scalars_checked=cells, observed=observed, missing=cells-observed)


def generate(industry=ZIP, treasury_csv=CSV, out=OUT, study=STUDY, *, extra_files=(), industry_year=2025):
    sources = dict(French=digest(industry), FRED=digest(treasury_csv))
    require(sources == dict(French=ZIP_HASH, FRED=FRED_HASH), 'source hash mismatch')
    with ZipFile(industry) as archive, archive.open(MEMBER) as raw, TextIOWrapper(raw, encoding='utf-8-sig', newline='') as text:
        assets, tables = multi.read_sections(csv.reader(text), industry_year)
    require(tables[0].keys() == tables[1].keys(), 'source field dates differ')
    fred_rows = fred_training_rows(treasury_csv)
    fred = dict(fred_rows)
    prior, history, guards = exclusions(study, french_scan(industry), fred_rows, extra_files)
    enrolled, decisions = choose_windows(tables[0], fred_rows, prior)
    ledger, csv_index = raw_cells(industry, treasury_csv, enrolled)
    records, open_rows, cases = [], [], []
    enrollment, categories, fidelity, coordinates = {}, {}, {}, {}
    used = {'French': set(), 'FRED': set()}
    for group in GROUPS:
        source = 'FRED' if group == 'treasury' else 'French'
        for i, days in enumerate(enrolled[group]):
            scene = f'{group}-{days[0].isoformat()}'
            require(not (prior[source] | used[source]).intersection(days), 'same-source date reuse')
            used[source].update(days)
            obj = source_object(group, days, assets, tables, fred, i)
            fidelity[scene] = verify_original(obj, group, days, csv_index)
            worlds, coordinates[scene] = make_views(scene, obj)
            categories[scene] = group
            enrollment[scene] = dict(group=group, source=source, quarter=quarter(days[0]), dates=obj['dates'],
                                     source_dates=[d.isoformat() for d in days], columns=obj['assets'])
            for world, view in worlds.items():
                record = dict(scene=scene, world=world, obj=view, facts='')
                records.append(record)
                if world in ('original', 'changed'):
                    open_rows.append(record)
                    cases.append(dict(id=f'{scene}/{world}/open', scene=scene, world=world, family='open_source', question=QUESTION, gold=None))
    out.mkdir(parents=True, exist_ok=False)
    jsonl(out / 'views.objects.jsonl', records)
    treasury.save_inputs(out / 'open', open_rows, cases)
    jsonl(out / 'source.cells.jsonl', ledger)
    jsonl(out / 'candidate-windows.jsonl', decisions)
    dump_json(out / 'coordinates.json', dict(columns='Both permuted worlds use new_to_old_columns. Both recover the original coordinate order with old_to_new_columns.',
              value_order='Per-field observed donor indices map changed to original values in active row-major, column-major-within-row, then member order, skipping missing members. Invert by scattering back to the donor indices. Bag member order specifies source traceability only.', scenes=coordinates))
    dump_json(out / 'fidelity.json', dict(checks=['Every original scalar, mask and active member compared to the Decimal literal or missing sentinel at its named section, date and source column.',
              'Each independently seeded field shuffle replayed with exact donor indices. Checked the active missing pattern and bag sizes and required an observable reassignment in each field.',
              'Inverted the column bijection on both raw objects and renderer-visible fields with exact equality, including row order, column labels, masks, lengths and field definitions.',
              'Checked stored native-field normalization against repository normalization in all four worlds. Single-field panels use raw units.'],
              scenes=fidelity, total_source_scalars_checked=sum(v['source_scalars_checked'] for v in fidelity.values())))
    dump_json(out / 'provenance.json', dict(sources={'French': dict(file=ZIP.relative_to(ROOT).as_posix(), member=MEMBER, sha256=ZIP_HASH, sections=multi.TITLES),
              'FRED': dict(file=CSV.relative_to(ROOT).as_posix(), sha256=FRED_HASH, series=FRED_SERIES, maturity_labels=MATURITIES)},
              prior_scope='Direct same-source dates in the listed perception-744 original objects, including the entire parent train corpus and the pinned realized training pairs. Weekly French endpoints expand to all actual trading dates in that ISO week. Synthetic station records have a separate physical source. Field-order projections expose the dates present in their archived grids. An enrollment in another source on the same calendar date is independent.',
              prior_files=history, supplementary_lookback_guards=guards,
              lookback_scope='Additionally reserve the entire published 60-row FRED lookbacks for the earlier two-channel Treasury projection and the 60-row market-preflight sample. The two-channel projection selects maturities within each lookback. This conservative date reservation is distinct from direct exposures in the listed perception study objects. The upstream CSV covers many more dates. The disjointness claim is limited to the documented corpus and windows.',
              selected_source_dates={s: sorted(d.isoformat() for d in days) for s, days in used.items()}))
    artifacts = [p for p in out.rglob('*') if p.is_file()]
    design = dict(seed=SEED, category=categories, enrollment=enrollment, scenes=len(enrollment), views=len(records), open_cases=len(cases),
                  question=QUESTION, source_sha256=sources, worlds=['original', 'changed', 'permuted', 'changed_permuted'],
                  sampling='Enroll unordered, daily, two-fields, then treasury. Within each group sort by ascending SHA-256 of UTF-8 text 755|window|GROUP|DATE1|...|DATEn (ISO dates). Take the first two eligible windows in distinct quarters. Reject prior or newly reserved dates within the physical source. Every considered candidate and its disposition is in candidate-windows.jsonl.',
                  candidates=f'French uses calendar year {industry_year}. Daily and two-fields use sliding runs of five consecutive published sessions. Unordered uses two consecutive Monday–Friday ISO weeks, each with five published sessions. All windows stay within a quarter. Treasury uses whole Monday–Friday weeks in 2016 with some published yield on every date, retaining all eleven columns and any missing cells.',
                  coordinates='Column order sorts labels by SHA-256 of 755|column|SCENE|LABEL. Whole labeled columns move together. Dates, physical field order and within-bag source storage order stay fixed. Independent value shuffles use Random(int(SHA256(755|values|SCENE|FIELD_INDEX),16)) for each zero-based field.',
                  sha256={p.relative_to(out).as_posix(): digest(p) for p in sorted(artifacts)})
    dump_json(out / 'design.json', design)
    return design


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--industry-zip', type=Path, default=ZIP)
    parser.add_argument('--treasury', type=Path, default=CSV)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--industry-year', type=int, default=2025)
    parser.add_argument('--exclude-objects', action='append', default=[], metavar='JSONL',
                        help='reserve dates from an additional object file relative to the study directory')
    args = parser.parse_args()
    design = generate(args.industry_zip, args.treasury, args.out, extra_files=args.exclude_objects, industry_year=args.industry_year)
    print(json.dumps(dict(groups=design['category'], sha256=design['sha256']), indent=2))
