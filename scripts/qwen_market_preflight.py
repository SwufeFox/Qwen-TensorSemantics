"""Check real market windows, exact candidate scores, and full prompt token budgets."""
import argparse
import csv
import io
import json
import math
from datetime import date
from decimal import Decimal
from fractions import Fraction
from hashlib import file_digest
from pathlib import Path
from statistics import correlation, mean, median, pstdev
from time import perf_counter
from zipfile import ZipFile

from tensor_semantics.dataset import matrix
from tensor_semantics.protocol import execute

TRAIN_START = date(2000, 1, 1)
TRAIN_END = date(2016, 12, 31)
FRED_START = date(2002, 1, 1)
FRED_SERIES = ("DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7", "DGS10", "DGS20", "DGS30")
LOOKBACK, HOLD, LAG, PATCH = 60, 5, 1, 10
MIN_ASSETS = 24
WINDOWS = (5, 10, 15, 20, 40, 60)
CONTRASTS = ((5, 20), (5, 60), (10, 40), (10, 60), (20, 40), (20, 60))
FORMULAS = tuple((op, (width,)) for op in ("ts_mean", "ts_delta") for width in WINDOWS) + tuple(
    ("sub", pair) for pair in CONTRASTS
) + tuple(("safe_div", (width,)) for width in WINDOWS)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def daily_value(text):
    value = Decimal(text.strip())
    if value in (Decimal("-99.99"), Decimal("-999")):
        return None
    if not value.is_finite() or value <= -100:
        raise ValueError(f"invalid portfolio return {value}")
    return value


def read_industry_rows(path, start, stop):
    source_notes = []
    with ZipFile(path) as archive, archive.open("30_Industry_Portfolios_Daily.csv") as raw:
        with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            for row in reader:
                if len(row) == 1 and row[0].strip() == "Average Value Weighted Returns -- Daily":
                    break
                note = ",".join(row).strip()
                if note:
                    source_notes.append(note)
            else:
                raise ValueError("daily value-weighted table not found")
            header = next(reader)
            assets = [asset.strip() for asset in header[1:]]
            if header[0].strip() or len(assets) != 30 or len(set(assets)) != 30 or not all(assets):
                raise ValueError("expected 30 named industry portfolios")
            rows = []
            for row in reader:
                if not row or not row[0].strip():
                    break
                day = date.fromisoformat(row[0].strip())
                if day > stop:
                    break
                if day >= start:
                    if len(row) != len(assets) + 1:
                        raise ValueError(f"industry row has the wrong width on {day}")
                    rows.append((day, [daily_value(value) for value in row[1:]]))
    dates = [day for day, _ in rows]
    if not dates or dates != sorted(set(dates)):
        raise ValueError("industry dates must be unique and increasing")
    return assets, rows, source_notes


def industry_training_rows(path):
    assets, rows, _ = read_industry_rows(path, TRAIN_START, TRAIN_END)
    return assets, rows


def decision_ends(row_count):
    return range(LOOKBACK - 1, row_count - LAG - HOLD, HOLD)


def fred_training_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["observation_date", *FRED_SERIES]:
            raise ValueError("unexpected FRED series or column order")
        training = []
        for row in reader:
            day = date.fromisoformat(row["observation_date"])
            if day > TRAIN_END:
                break
            if day >= FRED_START:
                cells = [None if row[key] in {"", "."} else Decimal(row[key]) for key in FRED_SERIES]
                if any(value is not None and not value.is_finite() for value in cells):
                    raise ValueError(f"nonfinite Treasury yield on {day}")
                training.append((day, cells))
    dates = [day for day, _ in training]
    if len(dates) < LOOKBACK or dates != sorted(set(dates)) or any(day.weekday() >= 5 for day in dates):
        raise ValueError("expected ascending FRED workday positions")
    return training


def fred_panel(path):
    training = fred_training_rows(path)
    window = training[-LOOKBACK:]
    missing = sum(value is None for _, row in window for value in row)
    return {"sha256": digest(path), "series": list(FRED_SERIES), "training_rows": len(training),
            "sample_first": window[0][0].isoformat(), "sample_last": window[-1][0].isoformat(),
            "matrix_cells": LOOKBACK * len(FRED_SERIES), "missing_cells": missing}


def formula_text(formula):
    op, widths = formula
    short = widths[0]
    if op == "sub":
        return f"ts_mean(r,{short})-ts_mean(r,{widths[1]})"
    if op == "safe_div":
        return f"safe_div(ts_mean(r,{short}),ts_mean(abs(r),{short}))"
    return f"{op}(r,{short})"


def catalog_text():
    return "\n".join(f"C{2 * i + j:02d} {direction} {formula_text(formula)}"
                     for i, formula in enumerate(FORMULAS) for j, direction in enumerate(("high", "low")))


def market_prompt_parts(days, assets, values, center, scale):
    axes = ("Daily value-weighted industry returns r in percentage points. Missing is null. "
            "Values are asset-major, oldest to newest per asset. Ten sessions per block.\n"
            f"Dates: {','.join(day.isoformat() for day in days)}\nAssets: {','.join(assets)}\n"
            f"Training mean {center:.8f}, training standard deviation {scale:.8f}.\nValues:\n")
    payload = ""
    if values is not None:
        payload = "\n".join("[" + ",".join("null" if value is None else format(value, "f") for value in column) + "]"
                            for column in zip(*values, strict=True))
    request = ("\nRank the eight candidates with highest expected forward rank correlation. "
               "Each row gives the candidate ID, score orientation, and formula using windows ending on the last visible date.\n")
    return axes, payload, request


def prompt_token_counts(tokenizer, frame, window, assets, center, scale):
    days, values = zip(*window, strict=True)
    axes, payload, request = market_prompt_parts(days, assets, values, center, scale)
    before, after = frame
    encode = tokenizer.encode
    prefix = before + axes
    suffix = request + catalog_text() + after
    text = len(encode(prefix + payload + suffix, add_special_tokens=False).ids)
    slots = len(assets) * (len(days) // PATCH)
    blocked = len(encode(prefix, add_special_tokens=False).ids) + slots + len(encode(suffix, add_special_tokens=False).ids)
    return {"text": text, "block": blocked, "injected_slots": slots, "fraction_saved": (text - blocked) / text}


def compile_ast(formula, asset):
    op, widths = formula

    def node(kind, width, field="r"):
        return {"op": kind, "field": field, "asset": asset, "start": LOOKBACK - width, "stop": LOOKBACK}

    short = widths[0]
    if op == "sub":
        return {"op": op, "args": [node("ts_mean", short), node("ts_mean", widths[1])]}
    if op == "safe_div":
        return {"op": op, "args": [node("ts_mean", short), node("ts_mean", short, "abs_r")]}
    return node(op, short)


def exact_catalog(assets, window):
    days, values = zip(*window, strict=True)
    if len(days) != LOOKBACK or list(days) != sorted(set(days)) or any(len(row) != len(assets) for row in values):
        raise ValueError("expected a complete chronological market window with the declared asset axis")
    raw = [[None if value is None else float(value) for value in row] for row in values]
    if any(Decimal(str(encoded)) != value for row, encoded_row in zip(values, raw, strict=True)
           for value, encoded in zip(row, encoded_row, strict=True) if value is not None):
        raise ValueError("decimal market values changed when encoded for the AST executor")
    absolute = [[None if value is None else abs(value) for value in row] for row in raw]
    inp = {"dates": [day.isoformat() for day in days], "assets": assets,
           "fields": [matrix(raw, "r"), matrix(absolute, "abs_r")]}
    return [[execute(inp, compile_ast(formula, asset)).value for asset in assets] for formula in FORMULAS]


def cached_catalog(window):
    return cached_scores(window, FORMULAS)


def cached_scores(window, formulas):
    """Share exact trailing totals across the requested formulas and widths."""
    mean_widths = {width for op, args in formulas if op in ("ts_mean", "sub") for width in args}
    ratio_widths = {args[0] for op, args in formulas if op == "safe_div"}
    widths = sorted(mean_widths | ratio_widths)
    abs_until = max(ratio_widths, default=0)
    columns = [[] for _ in formulas]
    for series in zip(*(row for _, row in window), strict=True):
        previous = len(series)
        total, absolute, count = Fraction(), Fraction(), 0
        averages, scaled = {}, {}
        for width in widths:
            start = max(0, len(series) - width)
            for value in series[start:previous]:
                if value is not None:
                    exact = Fraction(value)
                    total += exact
                    count += 1
                    if width <= abs_until:
                        absolute += abs(exact)
            if width in mean_widths:
                averages[width] = total / count if count else None
            if width in ratio_widths:
                scaled[width] = total / absolute if absolute else None
            previous = start
        for (op, args), scores in zip(formulas, columns, strict=True):
            width = args[0]
            if op == "ts_mean":
                score = averages[width]
            elif op == "ts_delta":
                first, last = series[max(0, len(series) - width)], series[-1]
                score = Fraction(last) - Fraction(first) if first is not None and last is not None else None
            elif op == "sub":
                short, long = averages[width], averages[args[1]]
                score = short - long if short is not None and long is not None else None
            else:
                score = scaled[width]
            scores.append(score)
    return columns


def future_returns(rows):
    return [math.prod(1 + Fraction(value) / 100 for value in column) - 1 if all(v is not None for v in column) else None
            for column in zip(*(row for _, row in rows), strict=True)]


def average_ranks(values):
    indices = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    begin = 0
    while begin < len(indices):
        end = begin + 1
        while end < len(indices) and values[indices[begin]] == values[indices[end]]:
            end += 1
        rank = (begin + 1 + end) / 2
        for i in indices[begin:end]:
            ranks[i] = rank
        begin = end
    return ranks


def rank_ic(scores, realized):
    pairs = [(score, ret) for score, ret in zip(scores, realized, strict=True) if score is not None and ret is not None]
    if len(pairs) < MIN_ASSETS:
        return None
    score, ret = zip(*pairs, strict=True)
    if len(set(score)) < 2 or len(set(ret)) < 2:
        return None
    return correlation(average_ranks(score), average_ranks(ret))


def template_frame(source):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    marker = "__market_input__"
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    template = environment.from_string((source / "chat_template.jinja").read_text(encoding="utf-8"))
    frame = template.render(messages=[{"role": "user", "content": marker}], add_generation_prompt=True, enable_thinking=False).split(marker)
    if len(frame) != 2:
        raise ValueError("the base tokenizer template must preserve the user prompt")
    return frame


def preflight(industry, fred, source):
    from tokenizers import Tokenizer

    assets, rows = industry_training_rows(industry)
    values = [float(value) for _, row in rows for value in row if value is not None]
    center, scale = mean(values), pstdev(values)
    tokenizer_path = source / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    frame = template_frame(source)
    eligible = list(decision_ends(len(rows)))
    if len(eligible) < 12:
        raise ValueError("insufficient training data for twelve preflight windows")
    sampled = [eligible[(len(eligible) - 1) * i // 11] for i in range(12)]
    samples = []
    for end in sampled:
        window = rows[end - LOOKBACK + 1:end + 1]
        forward = rows[end + LAG + 1:end + LAG + HOLD + 1]
        began = perf_counter()
        cached = cached_catalog(window)
        cached_elapsed = perf_counter() - began
        began = perf_counter()
        exact = exact_catalog(assets, window)
        reference_elapsed = perf_counter() - began
        if cached != exact:
            raise ValueError(f"candidate cache disagrees with the AST for {rows[end][0]}")
        realized = future_returns(forward)
        ics = [rank_ic(scores, realized) for scores in exact]
        samples.append({"decision_date": window[-1][0].isoformat(), "first_return": forward[0][0].isoformat(),
                        "final_return": forward[-1][0].isoformat(),
                        **prompt_token_counts(tokenizer, frame, window, assets, center, scale),
                        "defined_candidates": 2 * sum(ic is not None for ic in ics),
                        "cached_catalog_seconds": cached_elapsed, "ast_reference_seconds": reference_elapsed})
    return {"source": {"industry_sha256": digest(industry), "tokenizer_sha256": digest(tokenizer_path),
                       "chat_template_sha256": digest(source / "chat_template.jinja")},
            "training_dates": [rows[0][0].isoformat(), rows[-1][0].isoformat()], "trading_days": len(rows),
            "eligible_training_windows": len(eligible), "assets": assets, "matrix_cells": LOOKBACK * len(assets),
            "formulas": catalog_text().splitlines(), "exact_score_comparisons": len(samples) * len(FORMULAS) * len(assets),
            "median_fraction_saved": median(row["fraction_saved"] for row in samples),
            "median_cached_catalog_seconds": median(row["cached_catalog_seconds"] for row in samples),
            "median_ast_reference_seconds": median(row["ast_reference_seconds"] for row in samples),
            "samples": samples, "fred": fred_panel(fred)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--industry-zip", type=Path, required=True)
    parser.add_argument("--fred-csv", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True, help="pinned Qwen3.5-4B tokenizer directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = preflight(args.industry_zip, args.fred_csv, args.tokenizer)
    with args.out.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
