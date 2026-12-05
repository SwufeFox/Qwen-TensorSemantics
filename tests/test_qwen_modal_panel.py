from datetime import date, timedelta
from decimal import Decimal
import json
import re

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')

from scripts.qwen_market_preflight import market_prompt_parts
from scripts.qwen_market_ranker import _market_blocks
from scripts.qwen_modal_panel import decimal_window, make_panel


ASSETS = tuple(f'Industry{i:02d}' for i in range(30))


@pytest.fixture(scope='module')
def panel():
    rng = np.random.default_rng(119)
    cents = rng.integers(-130, 131, size=(197, 30))
    rows = [(date(2024, 1, 1) + timedelta(days=i),
             [None if (i + j) % 43 == 0 else Decimal(int(v)).scaleb(-2) for j, v in enumerate(row)])
            for i, row in enumerate(cents)]
    return rows, make_panel(ASSETS, rows, count=3, seed=52)


def test_fixed_windows_order_and_reproducibility(panel):
    rows, groups = panel
    starts = (0, 68, 137)
    assert [(g.day, g.task) for g in groups] == [
        (rows[s + 59][0].isoformat(), task) for s in starts for task in ('correlation', 'level', 'missing')]
    for g, s in zip(groups, np.repeat(starts, 3), strict=True):
        assert g.dates == tuple(d for d, _ in rows[s:s + 60])
        assert g.assets == ASSETS
    assert len({d for g in groups for d in g.dates}) == 180
    repeated = make_panel(ASSETS, rows, count=3, seed=52)
    for g, again in zip(groups, repeated, strict=True):
        assert g.questions == again.questions and g.gold == again.gold
        for v, w in zip(g.values, again.values, strict=True):
            np.testing.assert_equal(v, w)
    with pytest.raises(ValueError, match='nonoverlapping'):
        make_panel(ASSETS, rows, count=4, seed=52)


def _ranks(x):
    return np.array([np.sum(x < value) + (np.sum(x == value) + 1) / 2 for value in x])


def test_gold_from_questions_and_actual_matrices(panel):
    rows, groups = panel
    by_day = dict(rows)
    for index, g in enumerate(groups):
        source = np.asarray([by_day[d] for d in g.dates], dtype=np.float64)
        first, second = g.values
        np.testing.assert_equal(np.sort(first, axis=None), np.sort(second, axis=None))
        if g.task == 'correlation':
            names = [re.findall(r'Industry\d+', q) for q in g.questions]
            assert names[0][0] == names[1][0]
            anchor = ASSETS.index(names[0][0])
            competitors = [ASSETS.index(b) for _, b in names]
            assert anchor not in competitors and len(set(competitors)) == 2
            untouched = [i for i in range(30) if i not in competitors]
            np.testing.assert_equal(first[:, untouched], source[:, untouched])
            np.testing.assert_equal(second[:, untouched], source[:, untouched])
            np.testing.assert_equal(np.sort(first, axis=0), np.sort(source, axis=0))
            np.testing.assert_equal(first[:, competitors], second[:, competitors[::-1]])
            labels = []
            for matrix in g.values:
                truths = []
                for b in competitors:
                    pair = matrix[:, [anchor, b]]
                    common = pair[np.isfinite(pair).all(axis=1)]
                    truths.append(np.corrcoef(*map(_ranks, common.T))[0, 1] > 0)
                labels.append(truths)
        else:
            coords = [(g.dates.index(date.fromisoformat(re.search(r'\d{4}-\d\d-\d\d', q).group())),
                       ASSETS.index(re.search(r'Industry\d+', q).group())) for q in g.questions]
            (r, c), (s, t) = coords
            if index // 3 % 2 == 0:
                assert r == s and c != t
            else:
                assert r != s and c == t
            untouched = np.ones(first.shape, dtype=bool)
            for address in coords:
                untouched[address] = False
            np.testing.assert_equal(first[untouched], second[untouched])
            np.testing.assert_equal(first[r, c], second[s, t])
            np.testing.assert_equal(first[s, t], second[r, c])
            if g.task == 'level':
                np.testing.assert_equal(first, source)
                assert all('0.50 percentage points' in q for q in g.questions)
                labels = [[v[a] > 0.50 for a in coords] for v in g.values]
            else:
                assert (first[untouched] == 0).sum() >= 4 and np.isnan(first[untouched]).sum() >= 4
                for v in g.values:
                    assert sum(v[a] == 0 for a in coords) == 1
                labels = [[np.isnan(v[a]) for a in coords] for v in g.values]
        np.testing.assert_equal(g.gold, labels)
        np.testing.assert_equal(np.sum(labels, axis=0), [1, 1])
        np.testing.assert_equal(np.sum(labels, axis=1), [1, 1])


def test_full_text_and_block_round_trip(panel):
    _, groups = panel
    for g in groups:
        for variant, matrix in enumerate(g.values):
            assert matrix.shape == (60, 30) and matrix.dtype == np.float64
            dates, quotes = zip(*decimal_window(g, variant), strict=True)
            assert dates == g.dates
            assert all(x is None or (isinstance(x, Decimal) and x.as_tuple().exponent == -2)
                       for row in quotes for x in row)
            axes, text, _ = market_prompt_parts(dates, g.assets, quotes, 0, 1)
            assert 'Dates: ' + ','.join(d.isoformat() for d in dates) + '\n' in axes
            assert 'Assets: ' + ','.join(ASSETS) + '\n' in axes
            decoded = np.array([json.loads(line) for line in text.splitlines()], dtype=np.float64).T
            np.testing.assert_equal(decoded, matrix)
            blocks = _market_blocks(quotes, 0, 1).numpy().reshape(30, 6, 20)
            values = blocks[:, :, :10].reshape(30, 60).T
            observed = blocks[:, :, 10:].reshape(30, 60).T
            np.testing.assert_equal(observed, np.isfinite(matrix))
            np.testing.assert_equal(values, np.nan_to_num(matrix).astype(np.float32))
