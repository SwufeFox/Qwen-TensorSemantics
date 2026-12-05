from datetime import date, timedelta
from decimal import Decimal
from itertools import product

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')

from scripts.qwen_axis_data import build_groups
from scripts.qwen_sense_data import HOLDOUT_ASSETS


ASSETS = ('Books', 'Oil', 'Cars', 'Fin', 'Banks', 'Util', 'Ships', 'Chems', 'Food', 'Metal')


def _rows(matrix):
    return [(date(2025, 1, 1) + timedelta(days=i), row) for i, row in enumerate(matrix)]


def _market(n):
    rng = np.random.default_rng(104)
    matrix = rng.integers(-5, 6, size=(n, len(ASSETS))).astype(np.float32)
    for i in range(len(ASSETS)):
        matrix[i::23, i] = np.nan
    return matrix


def _rank_corr(values):
    common = values[np.isfinite(values).all(axis=1)]
    # Independent midrank reference on the joint mask.
    ranks = [np.array([(axis < x).sum() + 0.5 * (axis == x).sum() for x in axis]) for axis in common.T]
    return np.corrcoef(ranks)[0, 1]


def _increases(column):
    first, last = ([Decimal(str(v)) for v in block if np.isfinite(v)] for block in (column[:10], column[-10:]))
    return sum(last) * len(first) > sum(first) * len(last)


def test_balanced_cube_with_visible_ordered_fields_and_raw_marginals():
    raw = _market(70)
    groups = build_groups(_rows(raw), ASSETS, seed=1, draws_per_window=2, split='dev')
    assert len(groups) == len({group[0].group for group in groups}) == 12
    assert len({g[0].assets for g in groups}) > 1
    for idx, group in enumerate(groups):
        base = group[0]
        offset = 5 * (idx // 4)
        assert base.values is groups[idx ^ 1][0].values
        assert base.values.shape == (60, len(ASSETS)) and base.values.dtype == np.float32
        for j, name in enumerate(base.assets):
            original = raw[offset:offset + 60, ASSETS.index(name)]
            np.testing.assert_array_equal(np.isnan(base.values[:, j]), np.isnan(original))
            np.testing.assert_equal(np.sort(base.values[:, j]), np.sort(original))
        assert [(r.option, r.inverse, r.swapped) for r in group] == list(product((0, 1), (False, True), (False, True)))
        alternatives = set(base.fields) ^ set(group[4].fields)
        assert len(alternatives) == 2
        for r in group:
            assert r.group == base.group and r.values is base.values
            assert r.fields == group[4 * r.option].fields
            assert all(name in r.question for name in alternatives | set(r.fields))
            assert list(map(r.question.index, r.fields)) == sorted(map(r.question.index, r.fields))
            diffs = {name for i, name in enumerate(base.assets) if r.assets[i] != name}
            assert diffs == (alternatives if r.swapped else set())
            assert sorted(r.assets) == sorted(base.assets)
            assert r.question == group[4 * r.option + 2 * r.inverse].question
            axes = [r.assets.index(name) for name in r.fields]
            if r.task == 'correlation':
                assert len(axes) == 2
                rho = _rank_corr(r.values[:, axes])
                assert 0.30 - 1e-12 <= abs(rho) <= 0.90 + 1e-12
                direct = rho > 0
                # Permutations leave observations outside the shared dates untouched.
                anchor, = set(base.fields) - alternatives
                axis_name, = set(r.fields) & alternatives
                a, b = r.assets.index(anchor), r.assets.index(axis_name)
                outside = ~np.isfinite(r.values[:, a])
                original = raw[offset:offset + 60, ASSETS.index(base.assets[b])]
                np.testing.assert_equal(r.values[outside, b], original[outside])
            else:
                assert r.task == 'trend' and len(axes) == 1
                direct = _increases(r.values[:, axes[0]])
            assert r.gold == (direct != r.inverse)
            assert r.gold == (base.gold ^ bool(r.option) ^ r.inverse ^ r.swapped)


@pytest.mark.parametrize('split', ['train', 'calibration', 'dev', 'test'])
def test_deterministic_schemas_and_heldout_target_reservation(split):
    rows = _rows(_market(65))
    kwargs = dict(seed=13, draws_per_window=2, split=split)
    groups = build_groups(rows, ASSETS, **kwargs)
    replay = build_groups(rows, ASSETS, **kwargs)
    assert len(groups) == len(replay) == 8
    for i, (g, h) in enumerate(zip(groups, replay)):
        assert [(r.fields, r.question, r.assets, r.gold) for r in g] == [(r.fields, r.question, r.assets, r.gold) for r in h]
        np.testing.assert_equal(g[0].values, h[0].values)
        if split in ('train', 'calibration'):
            assert set(g[0].assets) == set(ASSETS) - set(HOLDOUT_ASSETS)
        else:
            assert set(g[0].assets) == set(ASSETS)
            if (i // 2) % 3 == 0:
                assert any(set(r.fields).intersection(HOLDOUT_ASSETS) for r in g)


def test_reversal_is_confined_to_one_spare_and_checks_the_result():
    raw = _market(60)
    raw[50:] += 20  # Every natural change is positive, even with missing endpoints.
    groups = build_groups(_rows(raw), ASSETS, seed=21, draws_per_window=1, split='train')
    corr, trend = groups
    competitors = set(corr[0].fields) ^ set(corr[4].fields)
    changed = []
    for j, name in enumerate(trend[0].assets):
        if name in competitors:
            continue
        col = raw[:, ASSETS.index(name)]
        observed = np.isfinite(col)
        output = trend[0].values[:, j]
        np.testing.assert_equal(observed, np.isfinite(output))
        if not np.array_equal(output[observed], col[observed]):
            changed.append(name)
            np.testing.assert_equal(output[observed], col[observed][::-1])
            assert not _increases(output)
    assert len(changed) == 1 and changed[0] in trend[0].fields + trend[4].fields


def test_exact_tie_is_nonincreasing_and_needs_no_reversal():
    names = ('Books', 'Ships', 'Food', 'Cars')
    raw = np.tile(np.arange(60, dtype=np.float32)[:, None], (1, 4))
    raw[:10, 0] = [0.1, 0.2] * 5
    raw[-10:, 0] = np.nan
    raw[-10::2, 0] = 0.15
    _, trend = build_groups(_rows(raw), names, seed=7, draws_per_window=1, split='train')
    r, = [r for r in trend if not r.swapped and not r.inverse and r.fields == ('Books',)]
    assert not r.gold
    for name in trend[0].fields + trend[4].fields:
        np.testing.assert_equal(r.values[:, r.assets.index(name)], raw[:, names.index(name)])


def test_constant_and_sparse_windows_are_ineligible():
    constant = np.ones((60, len(ASSETS)), dtype=np.float32)
    sparse = _market(60)
    sparse[::2] = np.nan
    for matrix in (constant, sparse):
        assert build_groups(_rows(matrix), ASSETS, seed=0, draws_per_window=1, split='test') == []
