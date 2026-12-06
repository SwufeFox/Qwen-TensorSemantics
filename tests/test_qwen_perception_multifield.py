import csv
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import qwen_perception_multifield as panel


ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / 'runs/qwen-market-preflight/30_Industry_Portfolios_daily_CSV.zip'
RECORDS = ROOT / 'records/qwen-evidence/perception-744/multifield'


@pytest.mark.skipif(not ZIP.is_file(), reason='archived French industry source is unavailable locally')
def test_pinned_observations_and_hashes():
    objects, cases, enrollment = panel.build(ZIP)
    design = json.loads((RECORDS / 'design.json').read_bytes())
    assert design['enrollment'] == enrollment
    assert panel.digest(ZIP) == design['source_sha256'] == panel.ZIP_HASH
    for filename, expected in [('test.objects.jsonl', objects), ('test.cases.jsonl', cases)]:
        assert panel.digest(RECORDS / filename) == design['sha256'][filename]
        assert [json.loads(line) for line in (RECORDS / filename).read_bytes().splitlines()] == expected
    originals = [r['obj'] for r in objects if r['world'] == 'original']
    dates = [['01-02', '01-03', '01-06', '01-07', '01-08'], ['04-01', '04-02', '04-03', '04-04', '04-07'],
             ['07-01', '07-02', '07-03', '07-07', '07-08'], ['10-01', '10-02', '10-03', '10-06', '10-07']]
    for obj, days in zip(originals, dates, strict=True):
        assert obj['dates'] == ['2025-' + d for d in days]
    # Compare every selected cell directly with its dated line and named CSV column.
    with ZipFile(ZIP) as archive, archive.open('30_Industry_Portfolios_Daily.csv') as raw, TextIOWrapper(raw) as stream:
        reader = csv.reader(stream)
        for title, definition in zip(panel.TITLES, panel.DEFS, strict=True):
            next(r for r in reader if len(r) == 1 and r[0].strip() == title)
            columns = [a.strip() for a in next(reader)[1:]]
            rows = {r[0].strip(): r[1:] for r in iter(lambda: next(reader, []), []) if r[0].strip().startswith('2025')}
            for obj in originals:
                assert set(obj) == {'dates', 'assets', 'axes', 'fields'}
                assert set(obj['assets']) == set(columns) and len(columns) == 30
                f = next(f for f in obj['fields'] if f['definition'] == definition)
                for d, values, mask in zip(obj['dates'], f['values'], f['mask'], strict=True):
                    source = rows[d.replace('-', '')]
                    assert values == [float(source[columns.index(a)]) for a in obj['assets']]
                    assert all(mask)


def test_fixed_ids_and_worlds():
    from scripts.qwen_perception_eval import load_split

    cases, indexed, _ = load_split(RECORDS, 'test')
    objects = list(indexed.values())
    assert {c['shape'] for c in cases} == {'fields:2x5x30'}
    assert len(objects) == 20 and len(cases) == 72
    by_id = {c['id']: c for c in cases}
    original_gold = ['000', '111', '111', '100']
    changed_gold = ['110', '001', '001', '000']
    for i in range(4):
        scene = f'multifield-2025-q{i + 1}'
        views = {r['world']: r['obj']['fields'] for r in objects if r['scene'] == scene}
        original = views['original']
        assert [f['name'] for f in original] == ['F', 'G']
        assert original[i % 2]['definition'] == panel.DEFS[0]
        assert views['permuted'] == original[::-1]
        for world in ('original', 'changed', 'definitions', 'both', 'permuted'):
            for j, family in enumerate(('negative_breadth', 'daily_wins', 'same_sign')):
                case = by_id[f'{scene}/{world}/{family}']
                target = changed_gold if world in ('changed', 'definitions') else original_gold
                assert case['gold'] is (target[i][j] == '1')
                assert case['question'] == by_id[f'{scene}/original/{family}']['question']
            if world in ('original', 'changed', 'definitions'):
                case = by_id[f'{scene}/{world}/open_multifield']
                assert case['gold'] is None and case['question'] == panel.OPEN
            if world != 'permuted':
                for j, f in enumerate(views[world]):
                    assert f['name'] == original[j]['name']
                    assert f['definition'] == original[j ^ (world in ('definitions', 'both'))]['definition']
                    source = original[j ^ (world in ('changed', 'both'))]
                    assert all(f[key] == source[key] for key in ('values', 'mask', 'norm'))


def test_sections_reordered_and_masks_ties_zero():
    names = ['Food', *(f'a{i}' for i in range(29))]
    rows = []
    for scheme in (1, 0):
        order = names[::-1] if scheme else names
        rows.extend([[panel.TITLES[scheme]], ['', *order]])
        for d, v in enumerate((['-999', '0', '2', '1', '-1'] if scheme else ['-99.99', '0', '1', '2', '-1']), 1):
            rows.append([f'2025010{d}', *[v if a == 'Food' else str(names.index(a)) for a in order]])
        rows.append([])
    assets, tables = panel.read_sections(rows)
    assert assets == names
    days = sorted(tables[0])
    # Only one scheme observes Food on day one. Both-zero and both-negative are ties.
    tables[0][days[0]]['Food'] = 0
    for world, obj in panel.worlds(days, assets, tables, 0):
        metrics = panel.measures(obj)
        assert metrics[0][0] == (0, 0, 29)
        assert metrics[1]['Food'] == [1, 1, 2]
        assert metrics[1]['a10'] == [0, 0, 5]
        assert panel.judgments(metrics, 'Food', 0) == (False, False, False)
        assert metrics[2]['Food'] == ((None, 0) if world in ('changed', 'definitions') else (0, None))
    for cap, equal, expected in [(0, 0, True), (0, -1, False), (0, 1, False), (-1, -2, True)]:
        tables[0][days[0]]['Food'], tables[1][days[0]]['Food'] = cap, equal
        _, obj = next(panel.worlds(days, assets, tables, 0))
        assert panel.judgments(panel.measures(obj), 'Food', 0)[2] is expected


def test_product_axis_preserves_names_masks_units_and_all_field_values():
    fields = [dict(name='F', kind='matrix', definition='First scheme.', unit='pp', values=[[0, 91]], mask=[[True, False]]),
              dict(name='G', kind='matrix', definition='Second scheme.', unit='pp', values=[[-3, 4]], mask=[[True, True]])]
    obj = dict(dates=['d'], assets=['A/1', 'B,2'], axes=['date', 'industry'], fields=fields)
    expected = {('A/1', 'F'): 0, ('B,2', 'F'): None, ('A/1', 'G'): -3, ('B,2', 'G'): 4}
    blocked, adjacent = [panel.product_columns(obj, adjacent=x) for x in (False, True)]
    for view in (blocked, adjacent):
        labels = [tuple(json.loads(label)) for label in view['assets']]
        assert dict(zip(labels, view['values'][0], strict=True)) == expected
        assert view['dates'] == ['d'] and view['unit'] == 'pp'
        assert 'First scheme.' in view['field'] and 'Second scheme.' in view['field']
    assert blocked['field'] == adjacent['field'] and blocked['assets'] != adjacent['assets']
    with pytest.raises(ValueError, match='same-unit'):
        panel.product_columns(dict(obj, fields=[fields[0], dict(fields[1], unit='USD')]), adjacent=True)


def test_two_layout_releases_have_identical_tasks_and_recoverable_semantic_coordinates():
    directory = RECORDS.parent / 'field-order'
    def inputs(order, kind):
        return [json.loads(s) for s in (directory / order / f'test.{kind}.jsonl').read_text(encoding='utf-8').splitlines()]
    cases = inputs('blocked', 'cases')
    assert cases == inputs('adjacent', 'cases') and len(cases) == len({c['id'] for c in cases}) == 24
    original_dates = {d for r in json.loads((RECORDS / 'design.json').read_bytes())['enrollment'].values() for d in r['dates']}
    for blocked, adjacent in zip(inputs('blocked', 'objects'), inputs('adjacent', 'objects'), strict=True):
        a, b = blocked['obj'], adjacent['obj']
        assert (blocked['scene'], blocked['world']) == (adjacent['scene'], adjacent['world'])
        assert a['dates'] == b['dates'] and original_dates.isdisjoint(a['dates'])
        assert a['field'] == b['field'] and a['unit'] == b['unit'] and len(set(a['assets'])) == 60
        for left, right in zip(a['values'], b['values'], strict=True):
            assert dict(zip(a['assets'], left, strict=True)) == dict(zip(b['assets'], right, strict=True))
        assert a['assets'] != b['assets'] and len(a['dates']) == 5
