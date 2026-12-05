"""Run the frozen industry ranking benchmark on training and development data."""
import argparse
from datetime import date
from hashlib import sha256
import json
from math import fsum, log2, prod
from pathlib import Path
import platform
from statistics import fmean, median, stdev
from time import perf_counter

import numpy as np

from scripts.qwen_market_preflight import (
    FORMULAS, HOLD, LAG, LOOKBACK, MIN_ASSETS, TRAIN_END, TRAIN_START, WINDOWS,
    average_ranks, cached_catalog, cached_scores, catalog_text, decision_ends, digest, future_returns,
    rank_ic, read_industry_rows,
)
from tensor_semantics.dataset import compact

DEV_START, DEV_END = date(2017, 1, 1), date(2020, 12, 31)
TOP_K, TAIL = 8, 6
COSTS_BPS = (0, 10, 25)
BLOCK, BOOTSTRAPS, SEED = 13, 2000, 741
RIDGE_ALPHA = 1.0
BASES = tuple(range(len(FORMULAS)))
CANDIDATES = tuple(f"C{i:02d}" for i in range(2 * len(BASES)))
DISCOUNTS = tuple(1 / log2(i + 2) for i in range(TOP_K))
FEATURE_NAMES = tuple(f"{name}_{width}d" for width in WINDOWS for name in ("mean", "volatility", "missing"))
FEATURE_COLUMNS = tuple(
    [3 * WINDOWS.index(width) + offset for width in dict.fromkeys((LOOKBACK, *widths)) for offset in range(3)]
    for _, widths in FORMULAS
)


def forward_rows(rows, end):
    start = end + LAG + 1
    return rows[start:start + HOLD]


def describe_window(window):
    values = np.asarray([row for _, row in window], dtype=np.float64)
    features = []
    for width in WINDOWS:
        cells = values[-width:]
        observed = cells[~np.isnan(cells)]
        features.extend((float(observed.mean()) if observed.size else 0.0,
                         float(observed.std()) if observed.size else 0.0,
                         1.0 - observed.size / cells.size))
    return features


def fit_ridge(features, targets):
    """Fit alpha=1 with train-only standardization and an intercept per base formula."""
    x, y = np.asarray(features), np.asarray(targets, dtype=np.float64)
    counts = (~np.isnan(y)).sum(axis=0)
    if not counts.all():
        raise ValueError("every base expression needs a defined training target")
    priors = np.nanmean(y, axis=0)
    coefficients = np.zeros((len(BASES), x.shape[1]), dtype=np.float64)
    intercepts = priors.copy()
    for base, cols in enumerate(FEATURE_COLUMNS):
        observed = ~np.isnan(y[:, base])
        design = x[np.ix_(observed, cols)]
        center, scale = design.mean(axis=0), design.std(axis=0)
        scale[scale == 0.0] = 1.0
        standardized = (design - center) / scale
        gram = standardized.T @ standardized + RIDGE_ALPHA * np.eye(len(cols))
        coef = np.linalg.solve(gram, standardized.T @ (y[observed, base] - priors[base])) / scale
        coefficients[base, cols] = coef
        intercepts[base] -= center @ coef
    return priors, coefficients, intercepts, counts


def train_baselines(rows):
    features, labels = [], []
    for end in decision_ends(len(rows)):
        visible = rows[end - LOOKBACK + 1:end + 1]
        realized = future_returns(forward_rows(rows, end))
        targets = [rank_ic(scores, realized) for scores in cached_catalog(visible)]
        if 2 * sum(value is not None for value in targets) >= TOP_K:
            features.append(describe_window(visible))
            labels.append(targets)
    if not labels:
        raise ValueError("no eligible training targets")
    return fit_ridge(features, labels)


def directed(values):
    return [score for value in values for score in (value, -value if value is not None else None)]


def ranking(scores):
    return sorted((i for i, score in enumerate(scores) if score is not None), key=lambda i: (-scores[i], i))


def ranking_metrics(selected, labels):
    ideal = ranking(labels)
    selected_labels = [labels[i] for i in selected if labels[i] is not None]
    if len(ideal) < TOP_K:
        return {"ndcg_at_8": None, "precision_at_8": None, "best_rank_ic_regret": None,
                "mean_selected_rank_ic": None, "defined_selected": len(selected_labels)}
    ranks = average_ranks([labels[i] for i in ideal])
    relevance = {i: (rank - 1) / (len(ideal) - 1) for i, rank in zip(ideal, ranks, strict=True)}
    dcg = fsum(relevance.get(i, 0.0) * discount for i, discount in zip(selected, DISCOUNTS, strict=True))
    ceiling = fsum(relevance[i] * discount for i, discount in zip(ideal[:TOP_K], DISCOUNTS, strict=True))
    return {"ndcg_at_8": dcg / ceiling, "precision_at_8": len(set(selected) & set(ideal[:TOP_K])) / TOP_K,
            "best_rank_ic_regret": labels[ideal[0]] - max(selected_labels) if selected_labels else None,
            "mean_selected_rank_ic": fmean(selected_labels) if selected_labels else None,
            "defined_selected": len(selected_labels)}


def portfolio(selected, catalog, asset_count):
    active = {}
    for base, scores in catalog.items():
        visible = [i for i, value in enumerate(scores) if value is not None]
        if len(visible) >= MIN_ASSETS:
            order = sorted(visible, key=lambda i: (scores[i], i))
            if scores[order[0]] < scores[order[-1]]:
                active[base] = (order[:TAIL], order[-TAIL:])
    units = [0] * asset_count
    cash = []
    for candidate in selected:
        base, low = divmod(candidate, 2)
        if base not in active:
            cash.append(candidate)
            continue
        short, long = active[base]
        sign = 1 - 2 * low
        for i in short:
            units[i] -= sign
        for i in long:
            units[i] += sign
    return [unit / (TOP_K * TAIL) for unit in units], cash


def settle(weights, realized, carried, close):
    held = [(weight, ret) for weight, ret in zip(weights, realized, strict=True) if weight]
    gross = fsum(weight * ret for weight, ret in held) if all(ret is not None for _, ret in held) else None
    paths = {}
    for bps, before in carried.items():
        turnover = None if before is None else fsum(abs(a - b) for a, b in zip(weights, before, strict=True))
        if gross is None or turnover is None:
            carried[bps] = None
            paths[str(bps)] = {"net_return": None, "turnover": turnover, "closing_turnover": None}
            continue
        fee = bps / 10_000
        nav = 1 + gross - fee * turnover
        if nav <= 0:
            raise ValueError("portfolio exhausted its NAV before the next rebalance")
        drifted = [weight * (1 + ret) / nav if weight else 0.0
                   for weight, ret in zip(weights, realized, strict=True)]
        closing_turnover = fsum(map(abs, drifted)) if close else 0.0
        carried[bps] = drifted
        paths[str(bps)] = {"net_return": nav * (1 - fee * closing_turnover) - 1,
                          "turnover": turnover, "closing_turnover": closing_turnover}
    return {"gross_return": gross, "costs": paths}


def evaluate(rows, asset_count, scorers, *, limit=None):
    methods = tuple(scorers)
    path_names = ("full", *methods)
    carried = {name: {bps: [0.0] * asset_count for bps in COSTS_BPS} for name in methods}
    ends = decision_ends(len(rows))[:limit]
    audit = []
    for index, end in enumerate(ends):
        began = perf_counter()
        window = rows[end - LOOKBACK + 1:end + 1]
        seconds = {"window": perf_counter() - began}
        results, selected = {}, {}
        for name, scorer in scorers.items():
            began = perf_counter()
            scores = scorer(window)
            selected[name] = ranking(scores)[:TOP_K]
            results[name] = {"scores": scores, "selected": [CANDIDATES[i] for i in selected[name]],
                             "ranking_seconds": perf_counter() - began}
        bases = {name: tuple(sorted({i // 2 for i in selected[name]})) for name in methods}
        bases["full"] = BASES
        executed = {}
        offset = index % len(path_names)
        for name in path_names[offset:] + path_names[:offset]:
            began = perf_counter()
            executed[name] = dict(zip(bases[name], cached_scores(window, tuple(FORMULAS[i] for i in bases[name])), strict=True))
            seconds[name] = perf_counter() - began
        for name in methods:
            if any(scores != executed["full"][base] for base, scores in executed[name].items()):
                raise ValueError(f"{name} subset disagrees with full execution on {rows[end][0]}")
            began = perf_counter()
            weights, cash = portfolio(selected[name], executed[name], asset_count)
            results[name].update(weights=weights, cash_candidates=[CANDIDATES[i] for i in cash],
                                 executed_bases=len(bases[name]), portfolio_seconds=perf_counter() - began)

        began = perf_counter()
        forward = forward_rows(rows, end)
        realized = future_returns(forward)
        returns = [float(ret) if ret is not None else None for ret in realized]
        seconds["forward_returns"] = perf_counter() - began
        for name in methods:
            results[name]["execution_seconds"] = seconds[name]
            began = perf_counter()
            results[name]["settlement"] = settle(results[name]["weights"], returns, carried[name], index == len(ends) - 1)
            results[name]["settlement_seconds"] = perf_counter() - began
        labels = directed(rank_ic(scores, realized) for scores in executed["full"].values())
        for name in methods:
            results[name]["ranking_metrics"] = ranking_metrics(selected[name], labels)
        audit.append({"decision": rows[end][0].isoformat(), "window_start": window[0][0].isoformat(),
                      "entry": rows[end + LAG][0].isoformat(), "first_return": forward[0][0].isoformat(),
                      "exit": forward[-1][0].isoformat(), "forward_returns": returns, "realized_rank_ic": labels,
                      "full_execution_seconds": seconds["full"], "window_seconds": seconds["window"],
                      "forward_return_seconds": seconds["forward_returns"], **results})
    return audit


def moving_block_interval(differences):
    values = np.asarray(differences, dtype=np.float64)
    width = min(BLOCK, len(values))
    if width == 0 or np.isnan(values).all():
        return None
    rng = np.random.default_rng(SEED)
    starts = rng.integers(len(values) - width + 1, size=(BOOTSTRAPS, (len(values) + width - 1) // width))
    indices = (starts[..., None] + np.arange(width)).reshape(BOOTSTRAPS, -1)[:, :len(values)]
    samples = values[indices]
    counts = np.count_nonzero(~np.isnan(samples), axis=1)
    means = np.nansum(samples[counts > 0], axis=1) / counts[counts > 0]
    return {"mean": float(np.nanmean(values)), "ci95": np.quantile(means, [0.025, 0.975]).tolist()}


def mean_defined(values):
    observed = [value for value in values if value is not None]
    return fmean(observed) if observed else None


def summarize(rows, methods):
    coverage = [sum(score is not None for score in row["realized_rank_ic"]) for row in rows]
    summary = {"scorable_dates": sum(count >= TOP_K for count in coverage),
               "scorable_candidate_dates": sum(coverage), "candidate_dates": len(rows) * len(CANDIDATES),
               "full_execution_median_seconds": median(row["full_execution_seconds"] for row in rows)}
    for method in methods:
        models = [row[method] for row in rows]
        metrics = [model["ranking_metrics"] for model in models]
        result = {key: mean_defined(metric[key] for metric in metrics)
                  for key in ("ndcg_at_8", "precision_at_8", "best_rank_ic_regret", "mean_selected_rank_ic")}
        daily_ics = [metric["mean_selected_rank_ic"] for metric in metrics if metric["mean_selected_rank_ic"] is not None]
        ic_sd = stdev(daily_ics) if len(daily_ics) > 1 else 0.0
        result["selected_icir"] = fmean(daily_ics) / ic_sd if ic_sd else None
        result["scorable_selected"] = sum(metric["defined_selected"] for metric in metrics)
        result["cash_slots"] = sum(len(model["cash_candidates"]) for model in models)
        result["costs"] = {}
        for bps in COSTS_BPS:
            paths = [model["settlement"]["costs"][str(bps)] for model in models]
            returns = [path["net_return"] for path in paths if path["net_return"] is not None]
            result["costs"][str(bps)] = {"scorable_dates": len(returns),
                                         "cumulative_return": prod(1 + ret for ret in returns) - 1
                                         if len(returns) == len(rows) else None}
        result["median_executed_bases"] = median(model["executed_bases"] for model in models)
        result["ranking_median_seconds"] = median(model["ranking_seconds"] for model in models)
        result["subset_execution_median_seconds"] = median(model["execution_seconds"] for model in models)
        result["pipeline_median_seconds"] = median(
            row["window_seconds"] + row["forward_return_seconds"] + model["ranking_seconds"] +
            model["execution_seconds"] + model["portfolio_seconds"] + model["settlement_seconds"]
            for row, model in zip(rows, models, strict=True))
        saved = [row["full_execution_seconds"] - model["execution_seconds"] for row, model in zip(rows, models, strict=True)]
        result["execution_seconds_saved"] = moving_block_interval(saved)
        result["execution_seconds_saved"]["median"] = median(saved)
        adjusted = [diff - model["ranking_seconds"] for diff, model in zip(saved, models, strict=True)]
        result["ranking_adjusted_seconds_saved"] = moving_block_interval(adjusted)
        result["ranking_adjusted_seconds_saved"]["median"] = median(adjusted)
        summary[method] = result
    return summary


def split_manifest(rows):
    return {"first_trading_date": rows[0][0].isoformat(), "last_trading_date": rows[-1][0].isoformat(),
            "trading_days": len(rows), "windows": len(decision_ends(len(rows))),
            "parsed_rows_sha256": sha256("\n".join(compact([day.isoformat(), [str(v) if v is not None else None
                                                                             for v in values]])
                                                    for day, values in rows).encode("utf-8")).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--industry-zip", type=Path, required=True)
    parser.add_argument("--industry-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output directory already exists: {args.out}")
    source_sha = digest(args.industry_zip)
    if source_sha != args.industry_sha256:
        parser.error("industry ZIP SHA-256 differs from the frozen snapshot")
    assets, rows, notes = read_industry_rows(args.industry_zip, TRAIN_START, DEV_END)
    train = [row for row in rows if row[0] <= TRAIN_END]
    dev = [row for row in rows if row[0] >= DEV_START]
    print(f"Fitting on {len(decision_ends(len(train)))} training windows", flush=True)
    began = perf_counter()
    priors, coefficients, intercepts, counts = train_baselines(train)
    fit_seconds = perf_counter() - began
    fixed = directed(priors.tolist())
    scorers = {"fixed": lambda window: fixed,
               "ridge": lambda window: directed((coefficients @ describe_window(window) + intercepts).tolist())}
    print(f"Evaluating {len(decision_ends(len(dev)))} development windows", flush=True)
    began = perf_counter()
    dev_rows = evaluate(dev, len(assets), scorers)
    eval_seconds = perf_counter() - began
    if digest(args.industry_zip) != source_sha:
        raise ValueError("industry ZIP changed during the run")
    dev_summary = summarize(dev_rows, scorers)
    quality = [(a - b if a is not None and b is not None else None) for a, b in
               ((row["ridge"]["ranking_metrics"]["ndcg_at_8"], row["fixed"]["ranking_metrics"]["ndcg_at_8"]) for row in dev_rows)]
    dev_summary["ridge_minus_fixed_ndcg_at_8"] = moving_block_interval(quality)
    summary = {"source": {"industry_sha256": source_sha, "snapshot_notes": notes, "assets": assets},
               "splits": {"train": split_manifest(train), "dev": split_manifest(dev)},
               "candidates": catalog_text().splitlines(), "top_k": TOP_K, "costs_bps": COSTS_BPS,
               "ridge": {"alpha": RIDGE_ALPHA, "feature_columns": FEATURE_NAMES, "base_label_counts": counts.tolist(),
                         "fixed_base_priors": priors.tolist(), "coefficients_in_input_units": coefficients.tolist(),
                         "intercepts_in_input_units": intercepts.tolist()},
               "bootstrap": {"method": "paired overlapping moving blocks", "width": BLOCK, "samples": BOOTSTRAPS, "seed": SEED},
               "runtime": {"machine": platform.machine(), "system": platform.system(), "processor": platform.processor(),
                           "python": platform.python_version(), "numpy": np.__version__, "fit_seconds": fit_seconds,
                           "dev_seconds": eval_seconds}, "dev": dev_summary}
    args.out.mkdir(parents=True)
    predictions = args.out / "dev.predictions.jsonl"
    with predictions.open("x", encoding="utf-8", newline="\n") as stream:
        for row in dev_rows:
            stream.write(compact(row) + "\n")
    summary["dev_predictions_sha256"] = digest(predictions)
    with (args.out / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Wrote {len(dev_rows)} development decisions to {args.out}", flush=True)


if __name__ == "__main__":
    main()
