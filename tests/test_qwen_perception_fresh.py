from collections import Counter, defaultdict
import csv
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import re

import pytest

from scripts import qwen_perception_fresh as fresh
from test_qwen_perception_data import ARCHIVE, DATA, ROOT, answer, records, semantic_cells

BASE = DATA.parent
TREASURY = ROOT / 'records/qwen-bottleneck/treasury/yields.csv'


def treasury_answer(obj, question):
    rows = [dict(zip(obj['assets'], row, strict=True)) for row in obj['values']]
    if 'with both quotes' in question:
        pairs = [(r['2-year'], r['10-year']) for r in rows if None not in (r['2-year'], r['10-year'])]
        assert pairs
        if 'every date' in question:
            return all(a > b for a, b in pairs)
        assert 'at or below' in question
        return any(a <= b for a, b in pairs)
    if '5-year observations' in question:
        assert re.findall(r'\d{4}-\d\d-\d\d', question) == [obj['dates'][0], obj['dates'][-1]]
        quotes = [r['5-year'] for r in rows if r['5-year'] is not None]
        if 'having risen' in question:
            return quotes[-1] > quotes[0]
        assert 'unchanged or lower' in question
        return quotes[-1] <= quotes[0]
    day, = re.findall(r'\d{4}-\d\d-\d\d', question)
    r = rows[obj['dates'].index(day)]
    if 'only reported' in question:
        return None not in (r['2-year'], r['10-year'])
    assert 'unavailable observation' in question
    return None in (r['2-year'], r['10-year'])


@pytest.mark.parametrize('panel,scenes,binary,opened', [('industry', 10, 60, 12), ('treasury', 12, 72, 9)])
def test_frozen_case_identities_and_source_truth(panel, scenes, binary, opened):
    directory = BASE / f'fresh-{panel}'
    objects = records(directory / 'test.objects.jsonl')
    by_key = {(r['scene'], r['world']): r['obj'] for r in objects}
    cases = records(directory / 'test.cases.jsonl')
    prior = DATA if panel == 'industry' else BASE / 'treasury'
    assert len(by_key) == len(objects) == scenes * 3
    assert len({c['id'] for c in cases}) == len(cases) == binary + opened
    assert {c['id'] for c in cases}.isdisjoint(c['id'] for c in records(prior / 'test.cases.jsonl'))
    old_dates = {d for r in records(prior / 'test.objects.jsonl') for d in r['obj']['dates']}
    assert old_dates.isdisjoint(d for obj in by_key.values() for d in obj['dates'])
    assert Counter((c['scene'], c['world']) for c in cases if c['gold'] is not None) == dict.fromkeys(by_key, 2)
    for c in cases:
        obj = by_key[c['scene'], c['world']]
        assert c['id'].split('/')[:2] == [c['scene'], c['world']]
        if c['gold'] is not None:
            expected = answer(obj, c['family'], c['question']) if panel == 'industry' else treasury_answer(obj, c['question'])
            assert c['gold'] is expected
    for (scene, world), obj in by_key.items():
        if world == 'permuted':
            assert semantic_cells(obj) == semantic_cells(by_key[scene, 'original'])
    if panel == 'industry':
        large = by_key['fresh-industry-peak_order-01', 'original']
        assert (len(large['dates']), len(large['assets'])) == (60, 30)


@pytest.mark.skipif(not ARCHIVE.exists(), reason='local industry ZIP unavailable')
def test_published_industry_cells():
    names, rows, _ = fresh.industry.read_industry_rows(ARCHIVE, date(2017, 1, 1), date(2020, 12, 31))
    daily = {d.isoformat(): row for d, row in rows}
    weekly = defaultdict(list)
    for d, row in rows:
        weekly[d.isocalendar()[:2]].append((d.isoformat(), row))
    for r in records(BASE / 'fresh-industry/test.objects.jsonl'):
        if r['world'] != 'original':
            continue
        obj = r['obj']
        for (day, name), value in semantic_cells(obj).items():
            j = names.index(name)
            if obj['kind'] == 'matrix':
                raw = daily[day][j]
                assert value == (None if raw is None else float(raw))
            else:
                group = weekly[date.fromisoformat(day).isocalendar()[:2]]
                assert group[-1][0] == day
                assert Counter(value) == Counter(None if row[j] is None else float(row[j]) for _, row in group)


def test_published_treasury_quotes():
    with TREASURY.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    originals = [r['obj'] for r in records(BASE / 'fresh-treasury/test.objects.jsonl') if r['world'] == 'original']
    old = json.loads((BASE / 'treasury/design.json').read_text())['weeks']
    for week, obj in zip([i for i in range(26) if i not in old][:12], originals, strict=True):
        assert obj['assets'] == ['2-year', '5-year', '10-year']
        for raw, day, values in zip(rows[5*week:5*week+5], obj['dates'], obj['values'], strict=True):
            assert day == raw['observation_date']
            assert [None if v is None else Decimal(str(v)) for v in values] == [
                None if raw[k] in ('', '.') else Decimal(raw[k]) for k in ('DGS2', 'DGS5', 'DGS10')]


@pytest.mark.skipif(not ARCHIVE.exists(), reason='local industry ZIP unavailable')
def test_reproduce_frozen_fifo_order(tmp_path):
    fresh.generate(ARCHIVE, TREASURY, tmp_path)
    for panel in ('fresh-industry', 'fresh-treasury'):
        manifest = json.loads((tmp_path / panel / 'design.json').read_bytes())
        for name, expected in manifest['sha256'].items():
            assert fresh.industry.digest(tmp_path / panel / name) == expected
        for name in (*manifest['sha256'], 'design.json'):
            assert (tmp_path / panel / name).read_bytes() == (BASE / panel / name).read_bytes()
    with pytest.raises(FileExistsError):
        fresh.generate(ARCHIVE, TREASURY, tmp_path)
