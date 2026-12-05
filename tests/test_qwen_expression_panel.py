from collections import Counter
from datetime import date, timedelta
from fractions import Fraction
from hashlib import sha256
from itertools import product
from random import Random
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from scripts import qwen_expression_panel as panel


@pytest.fixture(scope='module')
def source(tmp_path_factory):
    # Local table with both French missing codes, observed zeroes and unused dates on both sides.
    path = tmp_path_factory.mktemp('expression') / 'industry.zip'
    names = [f'Industry{i:02d}' for i in range(30)]
    lines = ['Average Value Weighted Returns -- Daily', ',' + ','.join(names)]
    raw = {}
    rng = Random(970)
    for first, last in [(date(1999, 8, 1), date(1999, 12, 31)), (date(2026, 1, 1), date(2026, 10, 9))]:
        for offset in range((last - first).days + 1):
            day = first + timedelta(days=offset)
            if day.weekday() >= 5:
                continue
            cells = [rng.randrange(-700, 701) for _ in names]
            cells[0] = 0
            cells[-1] = None if offset % 7 in (3, 4) else cells[-1]
            raw[day] = cells
            lines.append(','.join([day.strftime('%Y%m%d'), *[
                ('-99.99' if offset % 2 else '-999') if c is None else f'{c / 100:.2f}' for c in cells]]))
    with ZipFile(path, 'w', compression=ZIP_DEFLATED) as archive:
        archive.writestr('30_Industry_Portfolios_Daily.csv', '\n'.join(lines) + '\n')
    return path, sha256(path.read_bytes()).hexdigest(), raw


@pytest.fixture(scope='module')
def built(source):
    path, checksum, _ = source
    with patch.object(panel, 'SOURCE_SHA256', checksum):
        return panel.build_panel(path)


def test_digest_and_determinism(source, built):
    path, checksum, _ = source
    assert panel.SOURCE_SHA256 == 'e9278f00793c8b6d59f2ef6fd813af97d02ec601bfe8a835b111c6b65c1b24c6'
    with pytest.raises(ValueError, match='checksum'):
        panel.build_panel(path)
    with patch.object(panel, 'SOURCE_SHA256', checksum):
        other = panel.build_panel(path, seed=743)
        changed = panel.build_panel(path, seed=744)
    assert built[1:] == other[1:]
    for key in ('cents', 'observed'):
        np.testing.assert_array_equal(built[0][key], other[0][key])
    assert built[1]['windows'][0]['permutation'] != changed[1]['windows'][0]['permutation']


def test_source_dates_and_every_intervened_cell(source, built):
    _, _, raw = source
    arrays, meta, _, _ = built
    assert set(arrays) == {'cents', 'observed'}
    assert arrays['cents'].shape == (4, 2, 2, 60, 30) and arrays['cents'].dtype == np.int32
    assert arrays['observed'].shape == (4, 60, 30) and arrays['observed'].dtype == np.bool_
    first = sorted(d for d in raw if d.year == 1999)
    late = sorted(d for d in raw if date(2026, 1, 1) <= d <= date(2026, 9, 30))
    middle = (len(late) - 60) // 2
    expected_dates = [first[-60:], late[:60], late[middle:middle + 60], late[-60:]]
    assert len({d for days in expected_dates for d in days}) == 240
    for w, (info, days) in enumerate(zip(meta['windows'], expected_dates, strict=True)):
        assert info['dates'] == [d.isoformat() for d in days] and info['day'] == days[-1].isoformat()
        a, b = [meta['assets'].index(info[key]) for key in ('left_asset', 'right_asset')]
        fact = np.array([[0 if c is None else c for c in raw[d]] for d in days])
        mask = np.array([[c is not None for c in raw[d]] for d in days])
        np.testing.assert_array_equal(arrays['observed'][w], mask)
        assert not mask.all() and mask[:, [a, b]].all()
        start, order = info['start'], info['permutation']
        assert sorted(order) == list(range(30)) and all(i != j for i, j in enumerate(order))
        counts = info['eligibility']
        complete = int(mask.all(axis=0).sum())
        assert counts['denominator'] == 56 * 30 * 29
        assert counts['fully_observed'] == 56 * complete * (complete - 1)
        assert 0 < counts['conditioned'] <= counts['eligible'] <= counts['fully_observed']
        for i, e in product(range(2), repeat=2):
            # Copy each affected source cell by date and name, independently of the vectorized builder.
            expected = fact.copy()
            for day_offset, col in product(range(5), (a, b)):
                src_day, src_col = day_offset, col
                if day_offset in (0, 4) and e:
                    src_day = 4 - day_offset
                if 0 < day_offset < 4 and i:
                    src_col = b if col == a else a
                expected[start + day_offset, col] = fact[start + src_day, src_col]
            np.testing.assert_array_equal(arrays['cents'][w, i, e], expected)
            raw_pp = np.where(mask, expected / 100, np.nan)
            for permuted in (False, True):
                dates, assets, matrix = panel.matrix_view(arrays, meta, w, i, e, permuted)
                cols = order if permuted else range(30)
                assert dates == tuple(days) and assets == tuple(meta['assets'][col] for col in cols)
                assert matrix.dtype == np.float64
                np.testing.assert_equal(matrix, raw_pp[:, cols])


def test_exact_expression_operands_and_crossed_flips(built):
    arrays, meta, requests, golds = built
    assert len(requests) == len(golds) == len({r['id'] for r in requests}) == 90
    assert [r['id'] for r in requests] == [g['id'] for g in golds]
    assert Counter(r['kind'] for r in requests) == {'core': 32, 'permutation': 32, 'point': 8, 'scalar': 18}
    assert all(set(r) == {'id', 'kind', 'window', 'interior', 'endpoints', 'permuted', 'question'} for r in requests)
    qs = {r['id']: r['question'] for r in requests}
    by_id = {g['id']: g for g in golds}
    core = {(g['window'], g['interior'], g['endpoints'], g['op']): g for g in golds if g['kind'] == 'core'}
    for g in golds:
        if g['kind'] not in ('core', 'permutation'):
            continue
        w, i, e, op = (g[key] for key in ('window', 'interior', 'endpoints', 'op'))
        info = meta['windows'][w]
        dates, names, raw_pp = panel.matrix_view(arrays, meta, w, i, e, g['kind'] == 'permutation')
        start = info['start']
        assert dates[start].isoformat() in qs[g['id']] and dates[start + 4].isoformat() in qs[g['id']]
        reference_operands = []
        for side in ('left', 'right'):
            name = info[f'{side}_asset']
            assert name in qs[g['id']]
            xs = [Fraction(str(x)) for x in raw_pp[start:start + 5, names.index(name)]]
            reference_operands.append(sum(xs) / 5 if op == 'mean' else xs[-1] - xs[0])
        left, right = reference_operands
        assert (left, right) == (Fraction(g['left']), Fraction(g['right']))
        assert left != right and g['gold'] is (left > right)
        assert g['gold'] == (core[w, 0, 0, op]['gold'] ^ bool(i if op == 'mean' else e))
        assert g['ast']['op'] == 'sub' and [a['op'] for a in g['ast']['args']] == ['ts_' + op] * 2
        if g['kind'] == 'permutation':
            original = by_id[g['reference_id']]
            assert original is core[w, i, e, op] and qs[g['id']] == qs[original['id']]
            assert (g['left'], g['right'], g['gold']) == (original['left'], original['right'], original['gold'])
        else:
            assert g['reference_id'] is None
    for w in range(4):
        truths = set()
        for i, e in product(range(2), repeat=2):
            mean, delta = (core[w, i, e, op] for op in ('mean', 'delta'))
            truths.add((mean['gold'], delta['gold']))
            assert qs[mean['id']].replace('mean(', 'delta(') == qs[delta['id']]
        assert len(truths) == 4
    assert len({(core[w, 0, 0, 'mean']['gold'], core[w, 0, 0, 'delta']['gold']) for w in range(4)}) == 4


def test_point_and_scalar_controls(built):
    arrays, meta, requests, golds = built
    qs = {r['id']: r['question'] for r in requests}
    for g in (g for g in golds if g['kind'] == 'point'):
        w = g['window']
        assert (g['interior'], g['endpoints'], g['op'], g['predicate']) == (0, 0, 'at', None)
        info, ast = meta['windows'][w], g['ast']
        name, time = ast['asset'], ast['time']
        assert (name, time - info['start']) in [(info['left_asset'], 2), (info['right_asset'], 4)]
        assert name in qs[g['id']] and info['dates'][time] in qs[g['id']]
        col = meta['assets'].index(name)
        assert Fraction(g['gold']) == Fraction(int(arrays['cents'][w, 0, 0, time, col]), 100)
    scalars = {(g['pair'], g['order'], g['predicate']): g for g in golds if g['kind'] == 'scalar'}
    for (pair, order, pred), g in scalars.items():
        left, right = Fraction(g['left']), Fraction(g['right'])
        assert g['gold'] is (left > right if pred == 'gt' else left <= right)
        assert g['gold'] != scalars[pair, order, 'le' if pred == 'gt' else 'gt']['gold']
        assert g['window'] is g['interior'] is g['endpoints'] is None
        assert qs[g['id']] == f"Is {g['left']} {'>' if pred == 'gt' else '<='} {g['right']}?"
        if pair == 'tie':
            assert left == right and order == 0 and g['gold'] == (pred == 'le')
        else:
            reversed_pair = scalars[pair, 1 - order, pred]
            assert left != right and g['gold'] != reversed_pair['gold']
            assert (g['right'], g['left']) == (reversed_pair['left'], reversed_pair['right'])


def test_protocol_receives_full_dimensionless_raw_worlds(source):
    path, checksum, raw = source
    calls = Counter()
    execute = panel.execute

    def check_input(inp, ast):
        field = inp['fields'][0]
        dates, assets = inp['dates'], inp['assets']
        values, mask = np.array(field['values']), np.array(field['mask'])
        assert len(dates) == 60 and len(assets) == 30
        assert field['unit'] == '1' and values.shape == mask.shape == (60, 30)
        # Session 0 or 59 is outside any selected five-session subwindow. Compare an intact row.
        t = 59 if ast.get('start', ast.get('time', ast.get('args', [{}])[0].get('start', 0))) < 5 else 0
        original = raw[date.fromisoformat(dates[t])]
        for col, name in enumerate(assets):
            cents = original[int(name.removeprefix('Industry'))]
            assert mask[t, col] == (cents is not None)
            assert values[t, col] == (None if cents is None else cents / 10000)
        calls[ast['op']] += 1
        return execute(inp, ast)

    with patch.object(panel, 'SOURCE_SHA256', checksum), patch.object(panel, 'execute', check_input):
        panel.build_panel(path)
    assert calls == {'ts_mean': 64, 'ts_delta': 64, 'sub': 64, 'at': 8}
