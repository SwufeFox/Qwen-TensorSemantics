from collections import Counter, defaultdict
from datetime import date
import json
from pathlib import Path
import re

import pytest

from scripts.qwen_market_preflight import read_industry_rows
from scripts.qwen_perception_data import FAMILIES, generate


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "records/qwen-evidence/perception-744/data"
ARCHIVE = ROOT / "runs/qwen-market-preflight/30_Industry_Portfolios_daily_CSV.zip"
PILOT = ROOT / "runs/tensor-modality-object-pilot/objects.jsonl"
KEYS = {"kind", "dates", "assets", "field", "unit", "values"}


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def semantic_cells(obj):
    def canonical(cell):
        if obj["kind"] == "matrix":
            return cell
        return sorted(cell, key=lambda v: (v is None, v or 0))
    return {(day, name): canonical(cell) for day, row in zip(obj["dates"], obj["values"], strict=True)
            for name, cell in zip(obj["assets"], row, strict=True)}


@pytest.mark.parametrize("split,years", [("dev", (2015, 2016)), ("test", (2021, 2024))])
def test_matched_worlds_and_mask_aware_permutations(split, years):
    objects = records(DATA / f"{split}.objects.jsonl")
    grouped = defaultdict(dict)
    by_world = defaultdict(dict)
    for record in objects:
        assert set(record) == {"scene", "world", "facts", "obj"}
        obj = record["obj"]
        assert set(obj) == KEYS and record["facts"]
        assert all(years[0] <= date.fromisoformat(d).year <= years[1] for d in obj["dates"])
        grouped[record["scene"]][record["world"]] = obj
    cases = records(DATA / f"{split}.cases.jsonl")
    assert len({row["id"] for row in cases}) == len(cases)
    for row in cases:
        assert set(row) == {"id", "scene", "world", "family", "question", "gold"}
        by_world[row["scene"], row["world"]][row["family"], row["question"]] = row["gold"]
    for scene, worlds in grouped.items():
        original, changed, permuted = (worlds[w] for w in ("original", "changed", "permuted"))
        assert original["assets"] != permuted["assets"]
        assert semantic_cells(original) == semantic_cells(permuted)
        assert semantic_cells(original) != semantic_cells(changed)
        assert {k: v for k, v in original.items() if k != "values"} == {k: v for k, v in changed.items() if k != "values"}
        if original["kind"] == "set":
            assert any(cell != permuted["values"][i][permuted["assets"].index(name)]
                       for i, row in enumerate(original["values"])
                       for name, cell in zip(original["assets"], row, strict=True))
        expected = by_world[scene, "original"]
        assert expected == by_world[scene, "permuted"]
        assert expected.keys() == by_world[scene, "changed"].keys()
        assert Counter(v for v in expected.values() if v is not None) == {False: 1, True: 1}
        for key, gold in expected.items():
            assert by_world[scene, "changed"][key] is (None if gold is None else not gold)
    assert len(grouped) == 24 and len(objects) == 72
    assert Counter(row["family"] for row in cases) == {**dict.fromkeys(FAMILIES, 24), "open_description": 6, "open_followup": 6}


def named_in(question, names):
    return re.findall(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b", question)


def answer(obj, family, question):
    """Derive gold independently from the actual displayed wording and named raw coordinates."""
    cells = semantic_cells(obj)
    dates = obj["dates"]
    names = named_in(question, obj["assets"])
    if family == "peak_order":
        first, second = [max(dates, key=lambda d: cells[d, n]) for n in names]
        return first < second
    if family == "decline_breadth":
        first, second = named_in(question, dates)
        declines = Counter(day for (day, _), v in cells.items() if v is not None and v < 0)
        return declines[first] > declines[second]
    if family == "lead_change":
        a, b = names
        first = cells[dates[0], a] > cells[dates[0], b]
        last = cells[dates[-1], a] > cells[dates[-1], b]
        return first != last if " change " in question or "overtaken" in question else first == last
    day, = named_in(question, dates)
    if family == "batch_state":
        name, = names
        expected = [] if "no members" in question else [None] if "is missing" in question else [0]
        return cells[day, name] == expected
    a, b = [{v for v in cells[day, n] if v is not None} for n in names]
    if family == "sample_overlap":
        return not a.isdisjoint(b)
    assert family == "range_containment"
    inside, outside = (b, a) if "range cover" in question else (a, b)
    return all(min(outside) <= v <= max(outside) for v in inside)


@pytest.mark.parametrize("split", ["dev", "test"])
def test_question_answers_follow_the_displayed_evidence(split):
    objects = {(r["scene"], r["world"]): r["obj"] for r in records(DATA / f"{split}.objects.jsonl")}
    for row in records(DATA / f"{split}.cases.jsonl"):
        if row["gold"] is None:
            assert row["family"] in ("open_description", "open_followup")
        else:
            assert row["gold"] is answer(objects[row["scene"], row["world"]], row["family"], row["question"])


def test_training_objects_are_distinct_and_separated_from_evaluation():
    train = records(DATA / "train.jsonl")
    assert len({json.dumps(row["obj"], sort_keys=True) for row in train}) == len(train) == 576
    kinds = Counter()
    for row in train:
        assert set(row) == {"id", "obj", "caption"} and row["caption"]
        obj = row["obj"]
        kinds[obj["kind"]] += 1
        assert set(obj) == KEYS
        assert all(2000 <= date.fromisoformat(d).year <= 2014 for d in obj["dates"])
        if "measurement controls" in obj["field"]:
            cells = semantic_cells(obj).values()
            assert None in cells and 0 in cells
    assert kinds == {"matrix": 288, "set": 288}


@pytest.mark.skipif(not ARCHIVE.exists(), reason="pinned French source archive is unavailable")
def test_regeneration_matches_the_frozen_package(tmp_path):
    design = generate(ARCHIVE, tmp_path)
    for name in [*design["sha256"], "design.json"]:
        assert (tmp_path / name).read_bytes() == (DATA / name).read_bytes()


@pytest.mark.skipif(not ARCHIVE.exists(), reason="pinned French source archive is unavailable")
@pytest.mark.parametrize("split,lo,hi", [("dev", 2015, 2016), ("test", 2021, 2024)])
def test_original_published_panels_match_daily_source_and_calendar_week_members(split, lo, hi):
    names, rows, _ = read_industry_rows(ARCHIVE, date(lo, 1, 1), date(hi, 12, 31))
    daily = {day.isoformat(): row for day, row in rows}
    weekly = defaultdict(list)
    for day, row in rows:
        weekly[day.isocalendar()[:2]].append((day.isoformat(), row))
    for rec in records(DATA / f"{split}.objects.jsonl"):
        obj = rec["obj"]
        if rec["world"] != "original" or obj["field"].startswith("synthetic"):
            continue
        for (day, name), cell in semantic_cells(obj).items():
            j = names.index(name)
            if obj["kind"] == "matrix":
                source = daily[day][j]
                assert cell == (None if source is None else float(source))
            else:
                group = weekly[date.fromisoformat(day).isocalendar()[:2]]
                assert day == group[-1][0]
                source = [None if r[j] is None else float(r[j]) for _, r in group]
                assert Counter(cell) == Counter(source)


@pytest.mark.skipif(not PILOT.exists(), reason="previous pilot originals are unavailable")
def test_complete_pilot_panels_preserve_all_names_dates_and_measurements():
    pilot = {r["input"]["dates"][0]: r["input"] for r in records(PILOT) if r["view"] == "original"}
    full = [r["obj"] for r in records(DATA / "dev.objects.jsonl") if r["world"] == "original" and len(r["obj"]["dates"]) == 60]
    assert len(full) == 2
    for obj in full:
        original = pilot[obj["dates"][0]]
        for key in ("assets", "dates", "values", "unit"):
            assert obj[key] == original[key]
