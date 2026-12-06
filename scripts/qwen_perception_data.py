"""Build a frozen raw-object caption corpus and matched perception evaluations."""
import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import date, timedelta
from itertools import combinations, groupby
import json
from pathlib import Path
from random import Random

from scripts.qwen_market_preflight import digest, read_industry_rows


ZIP_HASH = "e9278f00793c8b6d59f2ef6fd813af97d02ec601bfe8a835b111c6b65c1b24c6"
PERIOD = {"train": (2000, 2014), "dev": (2015, 2016), "test": (2021, 2024)}
SEEDS = {"train": 744001, "dev": 744203, "test": 744907}
SYNTH_SEEDS = {"train": 195733, "dev": 288773, "test": 936281}
NAMES = {
    "train": "Alder Birch Cedar Elm Hazel Maple Oak Pine Willow Yew".split(),
    "dev": "Cairn Dale Fen Glen Knoll Moor Ridge Vale".split(),
    "test": "Arch Brook Cove Dune Falls Inlet Marsh Point".split(),
}
MATRIX_FIELD = "daily value-weighted industry portfolio return"
WEEK_FIELD = "unordered daily value-weighted industry portfolio returns grouped by week and industry; date is the last trading date of the week"
FAMILIES = {
    "peak_order": "Compare the timing of two industries' unique maxima across trading dates.",
    "decline_breadth": "Compare how many industries posted negative returns on two dates.",
    "lead_change": "Determine whether leadership of a named pair changed between the first and last dates.",
    "sample_overlap": "Determine which of two named weekly samples shares an exact published value with a third.",
    "range_containment": "Determine which observed weekly sample's range lies within a named reference range, including endpoints.",
    "batch_state": "Distinguish no members, one unobserved member and a single observed zero in unordered synthetic batches.",
}
CONTROL = {
    "peak_order": "Swap the entire numeric histories of the two named industries, keeping names fixed.",
    "decline_breadth": "Swap the two focal dates' numeric rows, keeping dates fixed.",
    "lead_change": "Exchange the two named industries' returns on the last date only.",
    "sample_overlap": "Exchange the two comparison industries' complete unordered batches on the focal week only.",
    "range_containment": "Exchange the two comparison industries' complete unordered batches on the focal week only.",
    "batch_state": "Exchange the two comparison stations' complete batches on the focal date only.",
}


def weeks(rows):
    grouped = [list(g) for _, g in groupby(rows, key=lambda entry: entry[0].isocalendar()[:2])]
    # The first and last source weeks may cross the boundary of the assigned years.
    return [(g[-1][0], list(map(list, zip(*(r for _, r in g), strict=True)))) for g in grouped[1:-1]]


def panel(kind, days, names, values, field, unit):
    return {"kind": kind, "dates": [d.isoformat() for d in days], "assets": names,
            "values": values, "unit": unit, "field": field}


def source_object(rows, names, rng, *, weekly=False, large_start=None):
    if large_start is None:
        height = rng.randint(2, 3) if weekly else rng.randint(3, 10)
        columns = rng.sample(range(len(names)), rng.randint(3, 5) if weekly else rng.randint(3, 6))
        start = rng.randrange(len(rows) - height + 1)
    else:
        height, columns, start = 60, range(len(names)), large_start
    selected = rows[start:start + height]
    data = [[row[j] for j in columns] for _, row in selected]
    if weekly:
        data = [[rng.sample(cell, len(cell)) for cell in row] for row in data]
    return panel("set" if weekly else "matrix", [d for d, _ in selected], [names[j] for j in columns], data,
                 WEEK_FIELD if weekly else MATRIX_FIELD, "percentage points")


def synthetic_object(split, rng):
    year_lo, year_hi = PERIOD[split]
    start = date(year_lo, 1, 1)
    height = rng.randint(2, 4)
    start += timedelta(days=rng.randrange((date(year_hi, 12, 31) - start).days - height + 2))
    names = rng.sample(NAMES[split], rng.randint(3, 4))
    field, unit = rng.choice([("synthetic temperature deviations from a reference at each station", "degrees Celsius"),
                              ("synthetic timing offsets in station sample batches", "milliseconds"),
                              ("synthetic station measurement errors against a calibration reference", "millivolts")])
    values = [[[rng.randint(-350, 350) / 10 if rng.random() > 0.12 else None
                for _ in range(rng.randrange(6))] for _ in names] for _ in range(height)]
    return panel("set", [start + timedelta(days=i) for i in range(height)], names, values, field, unit)


def observed(cell):
    return [v for v in cell if v is not None]


def number(v):
    return "missing" if v is None else f"{v:g}"


def report_cell(cell):
    numbers = sorted(observed(cell))
    missing = len(cell) - len(numbers)
    if not cell:
        return "empty batch (zero members)"
    members = ", ".join(map(number, numbers)) or "none"
    return f"observed readings [{members}], missing members {missing}"


def train_caption(obj, rng, style):
    days, names, data = (obj[k] for k in ("dates", "assets", "values"))
    i, j = rng.randrange(len(days)), rng.randrange(len(names))
    unit = obj["unit"]
    if obj["kind"] == "matrix":
        column = [row[j] for row in data]
        valid = observed(column)
        if style == 0 and valid:
            return f"The observed returns for {names[j]} range from {number(min(valid))} to {number(max(valid))} {unit}."
        if style == 1:
            return f"{names[j]} has {len(valid)} observed returns over {len(days)} trading dates. The series includes {column.count(0)} observed zeros."
        if style == 2:
            row = ", ".join(f"{n} {number(v)}" for n, v in zip(names, data[i], strict=True))
            return f"The {days[i]} snapshot in {unit} reads {row}."
        k = (i + 1) % len(days)
        return f"Two entries for {names[j]} in {unit} are {number(column[i])} on {days[i]} and {number(column[k])} on {days[k]}."
    cell = data[i][j]
    valid = observed(cell)
    if style == 0 and valid:
        return f"For {names[j]} on {days[i]}, the smallest observed reading is {number(min(valid))} {unit} and the largest is {number(max(valid))} {unit}."
    if style == 1:
        return f"The {names[j]} batch dated {days[i]} contains {len(cell)} members, of which {len(valid)} have observed values."
    if style == 2:
        counts = [len(row[j]) for row in data]
        return f"From {days[0]} to {days[-1]} the batches for {names[j]} contain {', '.join(map(str, counts))} members in date order."
    return f"The record at {days[i]} for {names[j]} has the following contents in {unit}: {report_cell(cell)}."


def train_rows(daily, weekly, names):
    rng, synth = Random(SEEDS["train"]), Random(SYNTH_SEEDS["train"])
    rows = []
    for i in range(576):
        if i % 4 == 3:
            obj = synthetic_object("train", synth)
        else:
            is_week = i % 4 == 2
            obj = source_object(weekly if is_week else daily, names, rng, weekly=is_week)
            if i % 8 == 0:
                values = obj["values"]
                first, second = rng.sample(range(len(values) * len(obj["assets"])), 2)
                for index, value in ((first, None), (second, 0.0)):
                    t, j = divmod(index, len(obj["assets"]))
                    values[t][j] = value
                obj["field"] += " with synthetic missing and zero measurement controls"
        rows.append({"id": f"tr-{i:04}", "obj": obj, "caption": train_caption(obj, rng, (i // 4) % 4)})
    rng.shuffle(rows)
    return rows


def facts(obj):
    """Same projection for every object of a kind, computed without question parameters."""
    days, names, rows = (obj[k] for k in ("dates", "assets", "values"))
    lines = [f"Field: {obj['field']}. Units: {obj['unit']}."]
    if obj["kind"] == "set":
        for day, row in zip(days, rows, strict=True):
            for name, cell in zip(names, row, strict=True):
                vals = observed(cell)
                bounds = f", range [{number(min(vals))}, {number(max(vals))}]" if vals else ""
                lines.append(f"{day} {name}: {report_cell(cell)}{bounds}.")
    else:
        for name, column in zip(names, zip(*rows, strict=True), strict=True):
            vals = observed(column)
            if vals:
                peak = max(vals)
                dates = ", ".join(d for d, v in zip(days, column, strict=True) if v == peak)
                lines.append(f"{name}: maximum {number(peak)} on {dates}.")
            else:
                lines.append(f"{name}: all returns missing.")
        lines.append("Negative-return counts by date: " + ", ".join(
            f"{day} {sum(v < 0 for v in observed(row))}" for day, row in zip(days, rows, strict=True)) + ".")
        for day, row in ((days[0], rows[0]), (days[-1], rows[-1])):
            lines.append(f"{day} returns: " + ", ".join(f"{n} {number(v)}" for n, v in zip(names, row, strict=True)) + ".")
    return "\n".join(lines)


def permuted(obj, rng):
    n = len(obj["assets"])
    offset = rng.randrange(1, n)
    columns = [*range(offset, n), *range(offset)]
    vals = [[row[j] for j in columns] for row in obj["values"]]
    if obj["kind"] == "set":
        def reorder(cell):
            order = rng.sample(cell, len(cell))
            if order == cell and len(set(cell)) > 1:
                order = cell[1:] + cell[:1]
            return order
        vals = [[reorder(cell) for cell in row] for row in vals]
    return {**obj, "assets": [obj["assets"][j] for j in columns], "values": vals}


def shuffle_observed_values(obj, rng):
    """Reassign observed values within a field, preserving axes, masks and each bag's length."""
    if 'fields' in obj:
        return {**obj, 'fields': [shuffle_observed_values(field, rng) for field in obj['fields']]}
    kind = obj['kind']
    if kind not in ('matrix', 'set'):
        raise ValueError(f'unknown field kind {kind!r}')
    values = deepcopy(obj['values'])
    masks, lengths = obj.get('mask'), obj.get('lengths')
    positions = []
    for r, row in enumerate(values):
        for c, cell in enumerate(row):
            if kind == 'matrix':
                if cell is not None and (masks is None or masks[r][c]):
                    positions.append((row, c))
            else:
                active = len(cell) if lengths is None else lengths[r][c]
                for member in range(active):
                    if cell[member] is not None and (masks is None or masks[r][c][member]):
                        positions.append((cell, member))
    observations = [container[index] for container, index in positions]
    rng.shuffle(observations)
    for (container, index), value in zip(positions, observations, strict=True):
        container[index] = value
    return {**obj, 'values': values}


def pick_matrix(obj, family, want, rng):
    rows = obj["values"]
    if family == "decline_breadth":
        counts = [sum(x < 0 for x in observed(row)) for row in rows]
        pairs = [(a, b) for a, b in combinations(range(len(rows)), 2) if counts[a] != counts[b]]
        if pairs:
            a, b = rng.choice(pairs)
            return (a, b) if (counts[a] > counts[b]) == want else (b, a)
        return None
    n = len(obj["assets"])
    if family == "peak_order":
        peaks = []
        for col in zip(*rows, strict=True):
            vals = observed(col)
            peak = max(vals) if vals else None
            peaks.append(col.index(peak) if vals and col.count(peak) == 1 else None)
        pairs = [(a, b) for a, b in combinations(range(n), 2)
                 if peaks[a] is not None and peaks[b] is not None and peaks[a] != peaks[b]]
        if pairs:
            a, b = rng.choice(pairs)
            return (a, b) if (peaks[a] < peaks[b]) == want else (b, a)
        return None
    pairs = []
    for a, b in combinations(range(n), 2):
        x, y, u, v = rows[0][a], rows[0][b], rows[-1][a], rows[-1][b]
        if None not in (x, y, u, v) and x != y and u != v and (((x > y) != (u > v)) == want):
            pairs.append((a, b))
    return rng.choice(pairs) if pairs else None


def pick_week(obj, family, want, rng):
    candidates = []
    for t, row in enumerate(obj["values"]):
        samples = [set(observed(cell)) for cell in row]
        for a, anchor in enumerate(samples):
            if len(anchor) < 2:
                continue
            inside, outside = [], []
            for b, target in enumerate(samples):
                if a == b or len(target) < 2:
                    continue
                if family == "sample_overlap":
                    match = bool(anchor & target)
                else:
                    match = min(anchor) <= min(target) and max(target) <= max(anchor)
                (inside if match else outside).append(b)
            if inside and outside:
                candidates.append((t, a, inside, outside))
    if not candidates:
        return None
    t, a, inside, outside = rng.choice(candidates)
    b, c = rng.choice(inside), rng.choice(outside)
    return (t, a, b, c) if want else (t, a, c, b)


STATES = ([], [None], [0.0])
STATE_NAMES = ("no members at all", "one member whose value is missing", "exactly one observed reading equal to zero")


def scene_worlds(split, family, replica, daily, weekly, names, rng, synth):
    want = replica % 2 == 0
    large_start = None
    if family == "peak_order" and (replica == 0 or (split == "dev" and replica == 1)):
        large_start = 60 * replica
    if family == "batch_state":
        obj = synthetic_object(split, synth)
        t = synth.randrange(len(obj["dates"]))
        b, c, d = synth.sample(range(len(obj["assets"])), 3)
        key = replica % len(STATES)
        alternatives = [(key + 1) % 3, (key + 2) % 3]
        synth.shuffle(alternatives)
        target, other = (b, c) if want else (c, b)
        for j, state in zip((target, other, d), (key, *alternatives), strict=True):
            obj["values"][t][j] = list(STATES[state])
        coord = (t, key, b, c)
        source = "synthetic station measurement batches"
    else:
        is_week = family in ("range_containment", "sample_overlap")
        source = "published daily returns grouped by week" if is_week else "published daily returns"
        for _ in range(2000):
            obj = source_object(weekly if is_week else daily, names, rng, weekly=is_week, large_start=large_start)
            coord = pick_week(obj, family, want, rng) if is_week else pick_matrix(obj, family, want, rng)
            if coord is not None:
                break
            if large_start is not None:
                raise ValueError("fixed large window lacks two distinct unique peak dates")
        else:
            raise ValueError(f"no eligible source window for {split} {family} {replica}")
    changed = deepcopy(obj)
    vals = changed["values"]
    if family == "decline_breadth":
        a, b = coord
        vals[a], vals[b] = vals[b], vals[a]
    elif family == "peak_order":
        a, b = coord
        for row in vals:
            row[a], row[b] = row[b], row[a]
    elif family == "lead_change":
        a, b = coord
        vals[-1][a], vals[-1][b] = vals[-1][b], vals[-1][a]
    else:
        t, _, b, c = coord
        vals[t][b], vals[t][c] = vals[t][c], vals[t][b]
    return {"original": obj, "changed": changed, "permuted": permuted(obj, rng)}, coord, source


def questions(split, family, obj, coord):
    names, days = obj["assets"], obj["dates"]
    dev = split == "dev"
    if family in ("peak_order", "decline_breadth"):
        axis = names if family == "peak_order" else days
        a, b = (axis[i] for i in coord)
        if family == "peak_order":
            template = ("Did {a} peak on an earlier trading date than {b}?" if dev else
                        "Which return peaked first matters here. Was it {a} ahead of {b}?")
        else:
            template = ("Were more industries in negative territory on {a} than on {b}?" if dev else
                        "Was the decline broader on {a} than on {b}, counting industries with returns below zero?")
        return [template.format(a=a, b=b), template.format(a=b, b=a)]
    if family == "lead_change":
        pair = " and ".join(names[j] for j in coord)
        if dev:
            return [f"Between the opening and closing dates, did the higher-return industry change for {pair}?",
                    f"Did the same member of {pair} post the higher return at both ends of the window?"]
        return [f"For {pair}, was the industry that led on the first day overtaken by the final day?",
                f"For {pair}, did the opening day's leader also finish ahead on the closing day?"]
    t, a, b, c = coord
    if family == "batch_state":
        return [(f"Did {n} report a batch with {STATE_NAMES[a]} on {days[t]}?" if dev else
                 f"Look at the {days[t]} batch for {n}. Does it contain {STATE_NAMES[a]}?") for n in (names[b], names[c])]
    if family == "sample_overlap":
        template = ("On the week ending {day}, did {n} and {ref} have a published daily return value in common?" if dev else
                    "For the week marked {day}, is any observed value in the {n} sample also present in the {ref} sample?")
    else:
        template = ("For {day}, did all observed {n} returns fall between the weekly minimum and maximum for {ref}, inclusive?" if dev else
                    "In the week labeled {day}, does the {ref} range cover the entire {n} sample, endpoints included?")
    return [template.format(day=days[t], ref=names[a], n=names[j]) for j in (b, c)]


def open_questions(obj):
    name = obj["assets"][0]
    if obj["kind"] == "matrix":
        return ["Describe this return panel to a reader who cannot see it. Support your description with specific dated observations.",
                f"Looking more closely at {name}, how do its returns on the first and final dates compare? Give the dates and values."]
    return ["Describe what the weekly samples show, using named industries and actual measurements to support your description.",
            f"For a closer look at {name}, describe its last weekly batch and cite two of its observed returns if available."]


def evaluation(split, daily, weekly, names):
    rng, synth = Random(SEEDS[split]), Random(SYNTH_SEEDS[split])
    objects, cases, notes = [], [], {}
    for family in FAMILIES:
        for replica in range(4):
            scene = f"{split}-{family}-{replica + 1:02}"
            worlds, coord, source = scene_worlds(split, family, replica, daily, weekly, names, rng, synth)
            for world, obj in worlds.items():
                objects.append({"scene": scene, "world": world, "obj": obj, "facts": facts(obj)})
            original = worlds["original"]
            prompts = questions(split, family, original, coord)
            opens = open_questions(original) if replica == 1 and family in ("lead_change", "range_containment") else []
            notes[scene] = {"source": source, "full_60x30": len(original["dates"]) == 60,
                            "first_date": original["dates"][0], "last_date": original["dates"][-1],
                            "control": CONTROL[family]}
            for world in worlds:
                first_true = (replica % 2 == 0) != (world == "changed")
                for i, prompt in enumerate(prompts + opens):
                    tag = family if i < 2 else ("open_description", "open_followup")[i - 2]
                    gold = (first_true if i == 0 else not first_true) if i < 2 else None
                    cases.append({"id": f"{scene}/{world}/{i}", "scene": scene, "world": world,
                                  "family": tag, "question": prompt, "gold": gold})
    # Row order exposes neither answer placement nor world triplets to a sequential consumer.
    rng.shuffle(cases)
    rng.shuffle(objects)
    return objects, cases, notes


def jsonl(path, items):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for item in items:
            stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def generate(industry_zip, out):
    if digest(industry_zip) != ZIP_HASH:
        raise ValueError("industry archive does not match the pinned French ZIP")
    names, rows, _ = read_industry_rows(industry_zip, date(2000, 1, 1), date(2024, 12, 31))
    out.mkdir(parents=True, exist_ok=True)
    design = {"version": 1, "source": "Kenneth French Data Library, 30 Industry Portfolios, daily value-weighted returns",
              "source_zip_sha256": ZIP_HASH, "unit": "percentage points as published; no normalization",
              "period_years_inclusive": PERIOD, "source_and_order_seeds": SEEDS, "synthetic_seeds": SYNTH_SEEDS,
              "synthetic_station_names": NAMES, "families": FAMILIES,
              "worlds": {"original": "Published returns or synthetic station batches, as identified for each scene.",
                         "changed": "Controlled counterfactual, not a published estimate. Axes, field and unit match original; scene control describes edited readings.",
                         "permuted": "Same named and dated evidence as original. Rotate columns together with names, also permute within every unordered batch."},
              "sampling": "Four matched scenes per primary family per split. Uniform seeded candidate compact windows/columns; retain eligible contrasting coordinates. Not a prevalence sample. Two dev and one test peak scenes use fixed first complete 60-session blocks with all 30 industries. Dev blocks reproduce the first two original pilot windows.",
              "weekly": "Unordered observed daily returns for each industry in each ISO week, retaining multiplicity and missing members. Label is the last source trading date of that week. Split-edge weeks are omitted. Both the original and permuted representations discard intraweek timing.",
              "masks": "Matrix null is missing; numeric zero is observed. Within a batch, [] means no members, [null] means one member without an observed value, [0] means one observed zero.",
              "training": "288 matrices (72 contain a planted missing value and observed zero), 144 published weekly sample panels and 144 separately seeded synthetic station panels. Captions describe partial direct observations, sample sizes, ranges or snapshots. No held-out question or binary target is used as caption supervision.",
              "scoring": "Six held-out uses, no separate arithmetic-only headline. Each scene has two opposing questions with one true per world. The first question's truth in original alternates across independent scenes. Evaluate matching wording across worlds, keeping scene as the independent unit. IDs and scene/world metadata are scorer-only.",
              "facts": "Computed before question creation by a fixed per-kind projection with no scene, control, selected coordinate or question argument. Matrix: peak value/dates per industry, negative count per date, full endpoint rows. Set: complete sorted observed readings, missing count, and bounds per cell. Facts belong only in the reference arm.",
              "open": "Each split contains free descriptions and self-contained topical follow-ups on one compact matrix and one compact set scene, in every world. Link pairs by (scene,world). For manual verification, check named dates, endpoint readings or last batch values against the raw object. No scalar gold or automated quality score.",
              "splits": {}, "sha256": {}}
    for split, (lo, hi) in PERIOD.items():
        daily = [(d, [None if v is None else float(v) for v in row]) for d, row in rows if lo <= d.year <= hi]
        weekly = weeks(daily)
        if split == "train":
            train = train_rows(daily, weekly, names)
            files = {"train.jsonl": train}
            design["splits"][split] = {"objects": len(train)}
        else:
            objects, cases, scenes = evaluation(split, daily, weekly, names)
            files = {f"{split}.objects.jsonl": objects, f"{split}.cases.jsonl": cases}
            design["splits"][split] = {"objects": len(objects), "cases": len(cases), "boolean": sum(c["gold"] is not None for c in cases),
                                       "open": sum(c["gold"] is None for c in cases), "scenes": scenes}
        for name, items in files.items():
            jsonl(out / name, items)
            design["sha256"][name] = digest(out / name)
    (out / "design.json").write_text(json.dumps(design, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return design


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--industry-zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    design = generate(args.industry_zip, args.out)
    print(json.dumps({name: {k: v for k, v in meta.items() if k != "scenes"} for name, meta in design["splits"].items()}))


if __name__ == "__main__":
    main()
