from datetime import date, timedelta
from decimal import Decimal
from math import fsum, log2
from zipfile import ZipFile

import pytest

from scripts.qwen_market_cpu import (
    BASES, DEV_END, DEV_START, FEATURE_NAMES, directed, fit_ridge, forward_rows,
    portfolio, ranking, ranking_metrics, settle,
)
from scripts.qwen_market_preflight import (
    FORMULAS, LOOKBACK, cached_catalog, cached_scores, decision_ends, exact_catalog, read_industry_rows,
)


def test_development_windows_and_labels_stay_inside_the_split(tmp_path):
    path = tmp_path / "industry.zip"
    dates = [date(2017, 1, 1) + timedelta(days=i) for i in range(71)]
    header = "," + ",".join(f"S{i}" for i in range(30))
    lines = ["Frozen source note", "", "Average Value Weighted Returns -- Daily", header,
             "20161231,skip these cells"]
    lines.extend(day.strftime("%Y%m%d") + ",0" * 30 for day in dates)
    lines.append("20210101,skip these cells too")
    with ZipFile(path, "w") as archive:
        archive.writestr("30_Industry_Portfolios_Daily.csv", "\n".join(lines))
    _, rows, _ = read_industry_rows(path, DEV_START, DEV_END)
    assert [day for day, _ in rows] == dates
    assert list(decision_ends(len(rows))) == [59, 64]
    assert [day for day, _ in forward_rows(rows, 59)] == dates[61:66]
    assert [day for day, _ in forward_rows(rows, 64)] == dates[66:]


def test_subset_and_full_exact_execution_with_missing_and_zero():
    assets = ["first", "second", "third", "fourth"]
    days = [date(2017, 1, 1) + timedelta(days=i) for i in range(LOOKBACK)]
    window = [(day, [Decimal(i % 11 - 5).scaleb(-2), None if i % 3 != 0 else Decimal("1.27"),
                     Decimal(0), None]) for i, day in enumerate(days)]
    reference = exact_catalog(assets, window)
    assert cached_catalog(window) == reference
    assert all(scores[2] is None for scores in reference[-6:])
    indices = (19, 3, 11, 14, 0, 23)
    assert cached_scores(window, tuple(FORMULAS[i] for i in indices)) == [reference[i] for i in indices]


def test_candidate_ties_and_missing_labels_preserve_top_eight_positions():
    labels = [None, *range(9)]
    ideal = list(range(9, 1, -1))
    selected = [0, *ideal[1:]]
    denominator = fsum((labels[i] / 8) / log2(pos + 2) for pos, i in enumerate(ideal))
    metrics = ranking_metrics(selected, labels)
    assert metrics["ndcg_at_8"] == pytest.approx(1 - 1 / denominator)
    assert metrics["precision_at_8"] == 7 / 8
    assert metrics["best_rank_ic_regret"] == 1
    assert metrics["defined_selected"] == 7
    assert ranking_metrics(selected, labels[:8] + [None, None])["ndcg_at_8"] is None
    labels[-2] = labels[-1]
    tied = ranking(labels)[:8]
    assert tied[:2] == [8, 9]
    assert ranking_metrics([9, 8, *tied[2:]], labels)["ndcg_at_8"] == 1


def test_ridge_window_features_can_change_the_relative_candidate_order():
    features = [[0.0] * len(FEATURE_NAMES) for _ in range(3)]
    for x, value in zip(features, (-1.0, 0.0, 1.0), strict=True):
        x[FEATURE_NAMES.index("mean_60d")] = value
    targets = [[x, -x, *([0.0] * (len(BASES) - 2))] for x in (-1.0, 0.0, 1.0)]
    priors, coefficients, intercepts, _ = fit_ridge(features, targets)
    assert list(priors) == [0.0] * len(BASES)
    up = directed((coefficients @ features[2] + intercepts).tolist())
    down = directed((coefficients @ features[0] + intercepts).tolist())
    assert up[:4] == pytest.approx([0.75, -0.75, -0.75, 0.75])
    assert down[:4] == pytest.approx([-0.75, 0.75, 0.75, -0.75])
    assert ranking(up)[:2] == [0, 3]
    assert ranking(down)[:2] == [1, 2]


def test_cash_slots_and_transaction_costs_use_drifted_weights():
    selected = list(range(0, 16, 2))
    factor = {i: [None] * 30 for i in range(8)}
    factor[0] = list(range(30))
    weights, cash = portfolio(selected, factor, 30)
    assert cash == selected[1:]
    assert weights == [-1 / 48] * 6 + [0] * 18 + [1 / 48] * 6
    carried = {0: [0.0] * 30, 10: [0.0] * 30}
    realized = [0.0] * 29 + [0.2]
    first = settle(weights, realized, carried, close=False)
    assert first["costs"]["10"]["turnover"] == pytest.approx(0.25)
    assert first["costs"]["10"]["net_return"] == pytest.approx(0.2 / 48 - 0.00025)
    before = carried[10].copy()
    second = settle(weights, [0.0] * 30, carried, close=True)["costs"]["10"]
    assert second["turnover"] == pytest.approx(fsum(abs(a - b) for a, b in zip(weights, before, strict=True)))
    assert second["closing_turnover"] == pytest.approx(0.25 / (1 - second["turnover"] * 0.001))
    assert settle(weights, [0.0] * 29 + [None], carried, close=False)["gross_return"] is None
    assert settle(weights, realized, carried, close=False)["costs"]["10"]["net_return"] is None
