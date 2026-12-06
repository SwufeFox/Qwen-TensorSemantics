from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
from io import TextIOWrapper
import csv
import json
from zipfile import ZipFile

from scripts import qwen_perception_multifield as multi
from scripts import qwen_perception_view_panel as panel
from scripts.qwen_perception_interface import financial_fields
from scripts.qwen_perception_open_panel import QUESTION
from tensor_semantics.protocol import normalization


def load(name):
    return json.loads((panel.OUT / name).read_bytes())


def lines(name):
    return [json.loads(line) for line in (panel.OUT / name).read_bytes().splitlines()]


def test_same_enrollment_worlds_and_open_runner_inputs(tmp_path):
    design = load('design.json')
    rows = lines('views.objects.jsonl')
    keys = [(r['scene'], r['world']) for r in rows]
    assert len(keys) == len(set(keys)) == 32
    assert set(keys) == {(s, w) for s in design['category'] for w in ('original', 'changed', 'permuted', 'changed_permuted')}
    assert all(set(r) == {'scene', 'world', 'facts', 'obj'} and r['facts'] == '' for r in rows)
    assert Counter(design['category'].values()) == dict.fromkeys(('daily', 'unordered', 'two-fields', 'treasury'), 2)
    opens = lines('open/test.objects.jsonl')
    assert opens == [r for r in rows if r['world'] in ('original', 'changed')]
    cases = lines('open/test.cases.jsonl')
    assert len(cases) == len(opens) == 16
    for case, record in zip(cases, opens, strict=True):
        assert case == dict(id=f"{record['scene']}/{record['world']}/open", scene=record['scene'], world=record['world'],
                            question=QUESTION, family='open_source', gold=None)
    regenerated = tmp_path / 'views'
    panel.generate(out=regenerated)
    for name in ['design.json', *design['sha256']]:
        assert (regenerated / name).read_bytes() == (panel.OUT / name).read_bytes()


def test_selection_ranks_and_underlying_source_day_exclusion():
    design, prior = load('design.json'), load('provenance.json')
    blocked = defaultdict(set)
    for record in prior['prior_files'].values():
        for source, dates in record['directly_represented_dates'].items():
            blocked[source].update(dates)
    training = prior['prior_files']['grounded-captions/train-pairs.jsonl']
    assert training['originals_by_source'] == {'French': 24, 'synthetic station': 8}
    with ZipFile(panel.ZIP) as archive, archive.open(panel.MEMBER) as raw, TextIOWrapper(raw, encoding='utf-8-sig') as text:
        reader = csv.reader(text)
        for line in reader:
            if [s.strip() for s in line] == [multi.TITLES[0]]:
                break
        next(reader)
        weeks = defaultdict(list)
        for line in reader:
            if not line:
                break
            day = date.fromisoformat(line[0].strip())
            weeks[day.isocalendar()[:2]].append(day.isoformat())
    for filename, meta in prior['prior_files'].items():
        direct = defaultdict(set)
        for line in (panel.STUDY / filename).read_bytes().splitlines():
            record = json.loads(line)
            if record.get('world', 'original') != 'original':
                continue
            obj = record.get('obj', record.get('original'))
            if obj.get('unit') in ('degrees Celsius', 'milliseconds', 'millivolts'):
                continue
            source = 'FRED' if obj.get('unit') == 'percent per year' else 'French'
            for day in obj['dates']:
                if obj.get('kind') == 'set':
                    direct[source].update(weeks[date.fromisoformat(day).isocalendar()[:2]])
                else:
                    direct[source].add(day)
        assert {s: sorted(days) for s, days in direct.items()} == meta['directly_represented_dates']
    selected = defaultdict(set)
    by_group = defaultdict(list)
    for r in lines('candidate-windows.jsonl'):
        by_group[r['group']].append(r)
    for group, decisions in by_group.items():
        assert [r['sha256'] for r in decisions] == sorted(r['sha256'] for r in decisions)
        accepted = [r for r in decisions if r['status'] == 'selected']
        entries = [e for e in design['enrollment'].values() if e['group'] == group]
        assert len(accepted) == len(entries) == len({e['quarter'] for e in entries}) == 2
        for e, r in zip(entries, accepted, strict=True):
            src, days = e['source'], e['source_dates']
            expected = '|'.join(['755', 'window', group, *days])
            assert sha256(expected.encode()).hexdigest() == r['sha256']
            assert not (blocked[src] | selected[src]).intersection(days)
            selected[src].update(days)
            if src == 'FRED':
                for guard in prior['supplementary_lookback_guards'].values():
                    assert not any(first <= day <= last for day in days for first, last in guard['inclusive_windows'])
            if group == 'unordered':
                first = date.fromisoformat(days[0])
                assert first.weekday() == 0
                assert days == [(first + timedelta(days=n)).isoformat() for n in (0, 1, 2, 3, 4, 7, 8, 9, 10, 11)]


def test_all_originals_reconstruct_from_pinned_csv_lines():
    design = load('design.json')
    ledger = lines('source.cells.jsonl')
    french = {r['csv_line']: r for r in ledger if r['source'] == 'French'}
    fred = {r['csv_line']: r for r in ledger if r['source'] == 'FRED'}
    raw_values = {}
    with ZipFile(panel.ZIP) as archive, archive.open(panel.MEMBER) as raw, TextIOWrapper(raw, encoding='utf-8-sig') as text:
        reader = csv.reader(text)
        for line in reader:
            if len(line) == 1 and line[0].strip() in multi.TITLES:
                section = line[0].strip()
                columns = [v.strip() for v in next(reader)[1:]]
            if reader.line_num in french:
                record = french[reader.line_num]
                day = date.fromisoformat(line[0].strip()).isoformat()
                assert (section, day, columns, line[1:]) == (record['section'], record['date'], record['columns'], record['raw_cells'])
                raw_values[section, day] = {a: Decimal(v.strip()) for a, v in zip(columns, line[1:], strict=True)}
    with panel.CSV.open(encoding='utf-8-sig') as text:
        reader = csv.reader(text)
        columns = next(reader)[1:]
        for line in reader:
            if reader.line_num in fred:
                record = fred[reader.line_num]
                assert (line[0], columns, line[1:]) == (record['date'], record['columns'], record['raw_cells'])
                raw_values['yields', line[0]] = {a: Decimal(v) if v not in ('', '.') else None for a, v in zip(columns, line[1:], strict=True)}
    source_scalars = 0
    for r in lines('views.objects.jsonl'):
        if r['world'] != 'original':
            continue
        obj, e = r['obj'], design['enrollment'][r['scene']]
        group, dates = e['group'], e['source_dates']
        fields = list(financial_fields(obj)) if 'fields' in obj else [(None, obj)]
        assert len(fields) == (2 if group == 'two-fields' else 1)
        for definition, field in fields:
            if group == 'treasury':
                section = 'yields'
                columns = ['DGS' + a.split('-')[0] + ('MO' if a.endswith('month') else '') for a in obj['assets']]
                assert len(columns) == len(set(columns)) == 11
            else:
                section = multi.TITLES[multi.DEFS.index(definition)] if definition else multi.TITLES[0]
                columns = obj['assets']
                assert len(columns) == len(set(columns)) == 30
            assert field['dates'] == (dates[4::5] if group == 'unordered' else dates)
            for i, d in enumerate(dates):
                assert set(columns) == set(raw_values[section, d])
                for j, col in enumerate(columns):
                    value = field['values'][i // 5][j][i % 5] if group == 'unordered' else field['values'][i][j]
                    expected = raw_values[section, d][col]
                    if section != 'yields' and expected in (Decimal('-99.99'), Decimal('-999')):
                        expected = None
                    assert (None if value is None else Decimal(str(value))) == expected
                    source_scalars += 1
    assert source_scalars == 1610 == load('fidelity.json')['total_source_scalars_checked']


def test_reindex_and_value_shuffle_respect_native_active_masks_and_definitions():
    bag = dict(name='V', definition='Visible unordered samples', mapping='identity', unit='u', kind='set',
               lengths=[[2, 1, 3, 0]], values=[[[7, None, 910], [8, 911], [9, 9, 10], [912]]],
               mask=[[[True, False, False], [True, False], [True, True, True], [False]]])
    scalar = dict(name='S', definition='Second field', mapping='identity', unit='v', kind='matrix',
                  values=[[100, 200, 300, 913]], mask=[[True, True, True, False]])
    for f in (bag, scalar):
        f['norm'] = normalization(f)
    original = dict(dates=['2025-01-07'], assets=list('abcd'), axes=['date', 'named column'], fields=[bag, scalar])
    worlds, meta = panel.make_views('masked-native-fields', original)
    for name, transformed in worlds.items():
        source = worlds['changed'] if name.startswith('changed') else original
        for old, new in zip(source['fields'], transformed['fields'], strict=True):
            assert old['definition'] == new['definition'] and new['norm'] == normalization(new)
            for a, label in enumerate(original['assets']):
                b = transformed['assets'].index(label)
                for key in ('values', 'mask', 'lengths'):
                    if key in old:
                        assert old[key][0][a] == new[key][0][b]
    changed_bag, changed_scalar = worlds['changed']['fields']
    assert changed_bag['values'][0][0][1:] == [None, 910]
    assert changed_bag['values'][0][1][1:] == [911]
    assert changed_bag['values'][0][3] == [912]
    assert changed_scalar['values'][0][3] == 913
    for i, (definition, f) in enumerate(financial_fields(worlds['changed'])):
        assert definition == original['fields'][i]['definition']
        values = f['values'][0]
        if i == 0:
            assert list(map(len, values)) == [2, 1, 3, 0] and values[0][1] is None
            visible = [v for cell in values for v in cell if v is not None]
            before = [7, 8, 9, 9, 10]
        else:
            assert values[3] is None
            visible = values[:3]
            before = [100, 200, 300]
        donors = meta['fields'][i]['observed_donor_indices']
        assert sorted(donors) == list(range(len(before)))
        assert visible == [before[k] for k in donors]
