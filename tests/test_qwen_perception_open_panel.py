from collections import Counter
from copy import deepcopy
import csv
from datetime import date
from io import TextIOWrapper
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

import pytest

from scripts import qwen_perception_multifield as multi
from scripts import qwen_perception_open_panel as panel
from scripts import qwen_perception_treasury as treasury
from scripts.qwen_market_preflight import digest

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / 'records/qwen-evidence/perception-744'
OUT = RECORDS / 'open-source'
ZIP = ROOT / 'runs/qwen-market-preflight/30_Industry_Portfolios_daily_CSV.zip'
CSV = ROOT / 'records/qwen-bottleneck/treasury/yields.csv'


def design(folder=OUT):
    return json.loads((folder / 'design.json').read_bytes())


def rows(name):
    return [json.loads(line) for line in (OUT / f'test.{name}.jsonl').read_bytes().splitlines()]


def bindings(field):
    # A bag can change member order without changing its observable value.
    if field['kind'] == 'set':
        return [Counter(cell) for row in field['values'] for cell in row]
    return [Counter([cell]) for row in field['values'] for cell in row]


def test_frozen_pairs_and_observable_reassignments():
    release = design()
    objects, cases = rows('objects'), rows('cases')
    assert len(objects) == release['objects'] == len(cases) == release['questions'] == 16
    assert len(release['enrollment']) == release['scenes'] == 8
    assert release['sha256'] == {f'test.{k}.jsonl': digest(OUT / f'test.{k}.jsonl') for k in ('cases', 'objects')}
    assert release['source_sha256'] == dict(industry_zip=design(RECORDS / 'multifield')['source_sha256'], treasury_csv=digest(CSV))
    paired = {(r['scene'], r['world']): r['obj'] for r in objects}
    assert len(paired) == 16 and all(r['facts'] == '' for r in objects)
    assert len({r['id'] for r in cases}) == 16
    assert {(c['scene'], c['world']) for c in cases} == set(paired)
    assert all(c['gold'] is None and c['family'] == 'open_source' and c['question'] == release['question'] == panel.QUESTION for c in cases)
    assert release['object_status'] == {f'{s}/{w}': 'published' if w == 'original' else 'controlled' for s, w in paired}
    for i, (scene, info) in enumerate(release['enrollment'].items()):
        original, changed = (paired[scene, w] for w in ('original', 'changed'))
        assert not {'question', 'gold', 'facts', 'world', 'scene'} & original.keys()
        assert info['scene_index'] == i and info['shuffle_seed'] == 74901 + i
        assert original['dates'] == info['dates']
        assert changed == panel.shuffle_observed_values(original, Random(74901 + i))
        if 'fields' in original:
            assert {k: v for k, v in original.items() if k != 'fields'} == {k: v for k, v in changed.items() if k != 'fields'}
        for before, after in zip(original.get('fields', [original]), changed.get('fields', [changed]), strict=True):
            assert {k: v for k, v in before.items() if k != 'values'} == {k: v for k, v in after.items() if k != 'values'}
            old, new = bindings(before), bindings(after)
            assert old != new
            assert sum(old, Counter()) == sum(new, Counter())
            assert [(c.total(), c[None]) for c in old] == [(c.total(), c[None]) for c in new]


def test_native_mask_and_inactive_values():
    obj = dict(fields=[dict(kind='set', lengths=[[2, 3]], values=[[[0, 91, 92], [1, None, 2, 93]]],
                            mask=[[[True, False, True], [True, True, True, True]]]),
                       dict(kind='matrix', values=[[3, 94, None, 4]], mask=[[True, False, False, True]])])
    original = deepcopy(obj)
    changed = panel.shuffle_observed_values(obj, Random(1))
    assert obj == original
    bag, matrix = changed['fields']
    assert bag['lengths'] == [[2, 3]] and bag['mask'] == obj['fields'][0]['mask']
    left, right = bag['values'][0]
    assert left[1:] == [91, 92] and right[1] is None and right[3:] == [93]
    assert sorted([left[0], right[0], right[2]]) == [0, 1, 2]
    assert matrix['values'][0][1:3] == [94, None]
    assert sorted(matrix['values'][0][::3]) == [3, 4]


def test_source_reservations_and_treasury_quotes():
    enrollment = design()['enrollment']
    previous = set(design(RECORDS / 'treasury')['weeks']) | set(design(RECORDS / 'fresh-treasury')['weeks'])
    assert set(range(26)) - previous == {v['source_week_index'] for v in enrollment.values() if 'source_week_index' in v} == {22, 24}
    prior_dates = {d for path in ('multifield', 'fresh-industry') for v in design(RECORDS / path)['enrollment'].values() for d in v['dates']}
    with CSV.open(newline='', encoding='utf-8-sig') as stream:
        source = list(csv.DictReader(stream))
    for r in rows('objects'):
        if r['world'] != 'original':
            continue
        info, obj = enrollment[r['scene']], r['obj']
        if 'quarter' in info:
            assert prior_dates.isdisjoint(d for week in info.get('source_trading_dates', [info['dates']]) for d in week)
            continue
        start = 5 * info['source_week_index']
        records = source[start:start + 5]
        assert obj['dates'] == [v['observation_date'] for v in records]
        assert obj['assets'] == list(treasury.NAMES)
        assert obj['values'] == [[float(v[k]) if v[k] not in ('', '.') else None for k in treasury.COLUMNS] for v in records]


@pytest.mark.skipif(not ZIP.is_file(), reason='archived French industry source unavailable')
def test_french_observations_and_byte_reproducibility(tmp_path):
    out = tmp_path / 'release'
    panel.generate(ZIP, CSV, out)
    for filename in ('design.json', 'test.objects.jsonl', 'test.cases.jsonl'):
        assert (out / filename).read_bytes() == (OUT / filename).read_bytes()
    with pytest.raises(FileExistsError):
        panel.generate(ZIP, CSV, out)
    with pytest.raises(ValueError, match='source hash mismatch'):
        panel.generate(ZIP, ZIP, tmp_path / 'invalid')
    with ZipFile(ZIP) as z, z.open('30_Industry_Portfolios_Daily.csv') as raw, TextIOWrapper(raw, encoding='utf-8-sig', newline='') as text:
        assets, tables = multi.read_sections(csv.reader(text))
    for r in rows('objects'):
        info = design()['enrollment'][r['scene']]
        if r['world'] != 'original' or 'quarter' not in info:
            continue
        obj = r['obj']
        assert obj['assets'] == assets and len(assets) == 30
        quarter = int(info['quarter'][-1])
        days = sorted(d for d in tables[0] if (d.month - 1) // 3 + 1 == quarter)
        def quote(table, d, a):
            v = table[d][a]
            return float(v) if v is not None else None
        if obj.get('kind') == 'set':
            full = [days[i:i + 5] for i in range(5, len(days) - 4) if days[i].weekday() == 0 and (days[i+4] - days[i]).days == 4][:2]
            assert info['source_trading_dates'] == [[d.isoformat() for d in g] for g in full]
            assert obj['dates'] == [g[-1].isoformat() for g in full]
            assert obj['values'] == [[[quote(tables[0], d, a) for d in g] for a in assets] for g in full]
        else:
            dual = 'fields' in obj
            selected = days[15:20] if dual else days[5:10]
            assert [date.fromisoformat(d) for d in obj['dates']] == selected
            for j, field in enumerate(obj.get('fields', [obj])):
                scheme = j ^ int(dual and quarter == 3)
                expected = [[quote(tables[scheme], d, a) for a in assets] for d in selected]
                assert field['values'] == expected
                if dual:
                    assert field['name'] == ('F', 'G')[j] and field['definition'] == multi.DEFS[scheme]
                    assert field['mask'] == [[v is not None for v in row] for row in expected]
