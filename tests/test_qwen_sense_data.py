from collections import Counter
from datetime import date, timedelta
from random import Random

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')

from scripts.qwen_sense_data import (HOLDOUT_ASSETS, TASKS, _sample, make_panels, make_training,
                                    question_for, route_channels)
from scripts.qwen_tensor_perception import correlation_pair, perception_ends


def _fixture():
    assets = ('A', 'Oil', 'B', 'Fin', 'C')
    rng = Random(28)
    rows = []
    for i in range(76):
        row = [rng.randrange(-15, 16) for _ in assets]
        row[i % len(assets)] = None if i % 3 == 0 else row[i % len(assets)]
        rows.append((date(2001, 1, 1) + timedelta(days=i), row))
    return assets, rows


def _reference_rho(values):
    common = values[np.isfinite(values).all(axis=1)]
    ranks = [[sum(x < v for x in axis) + (sum(x == v for x in axis) + 1) / 2 for v in axis]
             for axis in common.T.tolist()]
    return np.corrcoef(ranks)[0, 1]


def _reference(values):
    return bool(_reference_rho(values) > 0), bool(np.nanmean(values[-10:, 0]) > np.nanmean(values[:10, 0]))


def test_named_axis_routing_and_questions():
    assets, rows = _fixture()
    raw = np.asarray([row for _, row in rows[:60]], dtype=np.float32)
    routed = route_channels(raw, assets, ('C', 'A'))
    assert routed.dtype == np.float32 and routed.flags.c_contiguous
    np.testing.assert_equal(routed, raw[:, [4, 0]])
    np.testing.assert_equal(route_channels(raw[:, ::-1], assets[::-1], ('C', 'A')), routed)
    with pytest.raises(ValueError):
        route_channels(raw.T, assets, ('C', 'A'))
    for task in TASKS:
        assert len({question_for(task, ('C', 'A'), wording) for wording in range(3)}) == 3


def test_midrank_zero_and_undefined_targets():
    tensor = np.tile([[1, 1], [1, 2], [2, 1], [2, 2]], (15, 1)).astype(np.float32)
    # Equalize endpoint means while retaining exact zero rank covariance.
    tensor[-10:] = tensor[:10]
    assert _sample('g', 'd', 'original', ('A', 'B'), tensor).labels == (False, False)
    tensor[:10, 0] = np.nan
    assert _sample('g', 'd', 'original', ('A', 'B'), tensor) is None
    tensor[:, 0] = 1
    assert _sample('g', 'd', 'original', ('A', 'B'), tensor) is None


def test_endpoint_means_respect_published_decimal_ties_with_missing_values():
    tensor = np.zeros((60, 2), dtype=np.float32)
    tensor[:, 1] = np.arange(60)
    tensor[:10, 0] = [0.1, 0.2] * 5
    tensor[-10:, 0] = np.nan
    tensor[-10::2, 0] = 0.15
    for data in (tensor, tensor[::-1]):
        assert not _sample('g', 'd', 'tie', ('A', 'B'), data).labels[1]
    tensor[-10, 0] = 0.16
    assert _sample('g', 'd', 'higher', ('A', 'B'), tensor).labels[1]


def test_training_is_balanced_and_uses_only_visible_assets():
    assets, rows = _fixture()
    samples = make_training(rows, assets, seed=7)
    assert samples and any(s.variant == 'original' for s in samples)
    assert len(set(s.group for s in samples)) * 2 == len(samples)
    counts = Counter(s.labels for s in samples)
    assert len(counts) == 4 and len(set(counts.values())) == 1
    for sample in samples:
        assert set(sample.names).isdisjoint(HOLDOUT_ASSETS)
        assert sample.labels == _reference(sample.values)


def test_dev_recreates_pilot_and_preserves_controlled_marginals():
    assets, rows = _fixture()
    seed = 31
    panels = make_panels(rows, assets, seed=seed)
    ends = list(perception_ends(len(rows)))
    assert len(panels['natural']) == len(ends)
    for name in ('counterfactual', 'trend-reversal', 'heldout'):
        assert len(panels[name]) == 2 * len(ends)
    repeated = make_panels(rows, assets, seed=seed)
    for k, end in enumerate(ends):
        day = rows[end][0].isoformat()
        window = rows[end - 59:end + 1]
        legacy = correlation_pair(window, assets, Random(f'{seed}:{day}'))
        natural = panels['natural'][k]
        np.testing.assert_equal(natural.values, route_channels([r for _, r in window], assets, natural.names))
        for name in ('counterfactual', 'trend-reversal', 'heldout'):
            a, b = panels[name][2 * k:2 * k + 2]
            assert a.group == b.group and a.names == b.names
            assert (a.labels, b.labels) == (_reference(a.values), _reference(b.values))
            for offset, s in enumerate((a, b)):
                np.testing.assert_equal(repeated[name][2 * k + offset].values, s.values)
            if name == 'trend-reversal':
                np.testing.assert_equal(a.values[::-1], b.values)
                assert a.labels == (b.labels[0], not b.labels[1])
            else:
                assert a.labels == (True, b.labels[1]) and not b.labels[0]
                np.testing.assert_equal(a.values[:, 0], b.values[:, 0])
                np.testing.assert_equal(np.isnan(a.values), np.isnan(b.values))
                np.testing.assert_equal(np.sort(a.values[:, 1]), np.sort(b.values[:, 1]))
                if name == 'counterfactual':
                    assert a.names == legacy.anchors
                    for sample, dated in ((a, legacy.positive), (b, legacy.negative)):
                        np.testing.assert_equal(sample.values, route_channels([r for _, r in dated], assets, a.names))
                else:
                    assert set(a.names).intersection(HOLDOUT_ASSETS)
                    assert 0.25 <= _reference_rho(a.values) <= 0.7
                    assert -0.7 <= _reference_rho(b.values) <= -0.25
