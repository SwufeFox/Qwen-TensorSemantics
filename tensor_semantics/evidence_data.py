"""Frozen train, calibration, and dev data for the Qwen evidence experiment."""
import copy
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

from .dataset import DIRECT, INVERSE, compact, matrix, row, signature, tensor
from .protocol import field, normalization, validate
from .tasks import oracle

PROFILE = "qwen-evidence"
SEED = 20261204
CASES = ("quad_0_identity", "quad_0_inverse", "quad_1_identity", "quad_1_inverse")

_GROUP_COUNTS = {"train": 256, "calibration": 8, "dev": 48}
_FIRST_DATES = {"train": date(2031, 1, 1), "calibration": date(2041, 1, 1), "dev": date(2051, 1, 1)}
_FAMILIES = {"joint": "target", "observed": "observed"}
_CASE_KEYS = {(family, case) for family in _FAMILIES for case in CASES}
_PANELS = {"base": 8, "unseen_wording": 8, "shifted": 8, "missing": 1}
_DEFINITIONS = {"identity": DIRECT, "inverse": INVERSE}
_UNSEEN = {"identity": "The stored reading x is itself the sought quantity q.",
           "inverse": "A stored reading of x represents a target quantity of one over that reading (q = 1/x)."}
_WINDOWS = ((0, 3), (0, 4), (1, 4), (1, 5), (2, 5))


def _quartets(rows, indices):
    cases = {(rows[i]["family"], rows[i]["condition"]): i for i in indices}
    if len(indices) != len(_CASE_KEYS) or cases.keys() != _CASE_KEYS:
        raise ValueError(f"incomplete or duplicate evidence quartet in {rows[indices[0]]['group']}")
    return [[cases[family, case] for case in CASES] for family in _FAMILIES]


def sample_order(rows, seed, sampling) -> list[int]:
    """Return a randomized pass of row indices, optionally in whole quartets."""
    rng = random.Random(seed)
    if sampling == "shuffled":
        order = list(range(len(rows)))
        rng.shuffle(order)
        return order
    if sampling != "grouped":
        raise ValueError(f"unknown evidence sampling mode {sampling!r}")

    scenes = defaultdict(list)
    for i, entry in enumerate(rows):
        scenes[entry["group"]].append(i)
    groups = list(scenes)
    rng.shuffle(groups)
    order = []
    for group in groups:
        indices = scenes[group]
        if len({rows[i].get("panel") for i in indices}) != 1:
            raise ValueError(f"mixed panels in evidence sampling group {group}")
        quartets = _quartets(rows, indices)
        rng.shuffle(quartets)
        for quartet in quartets:
            rng.shuffle(quartet)
            order.extend(quartet)
    return order


def _question(query, dates, panel):
    name, asset = query["field"], query["asset"]
    early, late = dates[query["start"]], dates[query["stop"] - 1]
    if panel == "unseen_wording":
        measure = "the target quantity q" if query["kind"] == "target" else "the stored reading x"
        return f"For asset {asset} in field {name}, was {measure} greater on {late} than on {early}?"
    measure = "target q" if query["kind"] == "target" else "observed x"
    return f"Does {measure} for asset {asset} in field {name} rise from {early} to {late}?"


def _scene(split, index, ids, rng):
    group = f"{PROFILE}-{split}-{index:04d}"
    assets = [f"A-{next(ids):03X}" for _ in range(2)]
    names = [f"F-{next(ids):03X}" for _ in range(2)]
    dates = [(_FIRST_DATES[split] + timedelta(days=8 * index + t)).isoformat() for t in range(5)]
    target_i, asset_i = rng.randrange(2), rng.randrange(2)
    start, stop = rng.choice(_WINDOWS)
    end = stop - 1
    query = {"field": names[target_i], "asset": assets[asset_i], "start": start, "stop": stop}
    draws = iter(rng.sample(range(2, 33), 20))
    measurements = [[[next(draws), next(draws)] for _ in dates] for _ in names]
    values = measurements[target_i]
    values[start][asset_i], values[end][asset_i] = sorted((values[start][asset_i], values[end][asset_i]))
    distractor_mapping = rng.choice(tuple(_DEFINITIONS))
    definition_i = rng.randrange(len(DIRECT))

    def make_input(case, panel, masked_time=None):
        _, reverse, mapping = case.split("_")
        fields = []
        for i, name in enumerate(names):
            source = measurements[i]
            values = [[4 * v + 32 for v in pair] for pair in source] if panel == "shifted" else [p.copy() for p in source]
            field_mapping = distractor_mapping
            if i == target_i:
                field_mapping = mapping
                if reverse == "1":
                    values[start][asset_i], values[end][asset_i] = values[end][asset_i], values[start][asset_i]
                if masked_time is not None:
                    values[masked_time][asset_i] = None
            f = matrix(values, name, field_mapping)
            f["definition"] = (_UNSEEN[field_mapping] if panel == "unseen_wording"
                               else _DEFINITIONS[field_mapping][definition_i])
            fields.append(f)
        inp = tensor(fields, assets, length=len(dates))
        inp["dates"] = dates
        return inp

    def make_row(family, condition, inp, panel):
        q = dict(query, kind=_FAMILIES[family])
        entry = row(group, split, family, condition, inp, q, _question(q, dates, panel))
        entry["id"] += f"/{panel}"
        entry["panel"] = panel
        entry["region"] = "holdout" if panel == "shifted" else "in_region"
        return entry

    panels = ("base", "unseen_wording", "shifted") if split == "dev" else ("base",)
    for panel in panels:
        for case in CASES:
            inp = make_input(case, panel)
            for family in _FAMILIES:
                yield make_row(family, case, inp, panel)
    if split == "dev":
        case = CASES[index % len(CASES)]
        masked_time = (start, end)[index // len(CASES) % 2]
        yield make_row("joint", "masked", make_input(case, "missing", masked_time), "missing")


def _project(entry, keys):
    inp = entry["input"]
    return compact([entry["query"], entry["question"], inp["assets"], inp["dates"], inp["axes"],
                    [[f[k] for k in keys] for f in inp["fields"]]])


def _audit_quartets(rows, split, panel, balancing):
    target, observed = ([rows[i] for i in quartet] for quartet in _quartets(rows, range(len(rows))))
    for t, o in zip(target, observed, strict=True):
        if (t["input"] != o["input"] or dict(t["query"], kind="observed") != o["query"]
                or field(t["input"], t["query"]["field"])["mapping"] != t["condition"].split("_")[-1]):
            raise ValueError(f"unmatched evidence case in {t['id']}")
    query = target[0]["query"]
    for forward, reverse in zip(target[:2], target[2:], strict=True):
        inp = copy.deepcopy(forward["input"])
        values = field(inp, query["field"])["values"]
        a = inp["assets"].index(query["asset"])
        start, end = query["start"], query["stop"] - 1
        values[start][a], values[end][a] = values[end][a], values[start][a]
        if inp != reverse["input"]:
            raise ValueError(f"evidence reversal changes other cells or metadata in {reverse['id']}")
    for direct, inverse in zip(target[::2], target[1::2], strict=True):
        inp = copy.deepcopy(direct["input"])
        left = field(inp, query["field"])
        right = field(inverse["input"], query["field"])
        left.update(mapping="inverse", definition=right["definition"])
        if inp != inverse["input"] or field(direct["input"], query["field"])["definition"] == right["definition"]:
            raise ValueError(f"evidence mapping changes other cells or metadata in {inverse['id']}")
    for quartet in (target, observed):
        first = quartet[0]
        common = _project(first, ("name", "kind", "unit"))
        if (any(_project(r, ("name", "kind", "unit")) != common for r in quartet)
                or Counter(r["target"]["answer"] for r in quartet) != {True: 2, False: 2}):
            raise ValueError(f"unbalanced evidence quartet in {first['id']}")
    for entry in target:
        for keys in (("values", "mask", "norm"), ("name", "kind", "unit", "definition", "mapping")):
            balancing[split, panel, keys, _project(entry, keys)][entry["target"]["answer"]] += 1


def _audit_dev(panels):
    base = {(r["family"], r["condition"]): r for r in panels["base"]}
    for panel in ("unseen_wording", "shifted"):
        for entry in panels[panel]:
            reference = base[entry["family"], entry["condition"]]
            inp = copy.deepcopy(reference["input"])
            for f in inp["fields"]:
                if panel == "unseen_wording":
                    f["definition"] = _UNSEEN[f["mapping"]]
                else:
                    f["values"] = [[4 * v + 32 for v in pair] for pair in f["values"]]
                    f["norm"] = normalization(f)
            if (inp != entry["input"] or reference["query"] != entry["query"]
                    or reference["target"]["answer"] is not entry["target"]["answer"]
                    or (reference["question"] == entry["question"]) != (panel == "shifted")):
                raise ValueError(f"unpaired {panel} intervention in {entry['id']}")

    masked = panels["missing"]
    if len(masked) != 1 or (masked[0]["condition"], masked[0]["target"]["status"]) != ("masked", "insufficient"):
        raise ValueError("invalid masked evidence control")
    entry = masked[0]
    q = entry["query"]
    for case in CASES:
        reference = base["joint", case]
        if reference["query"] != q or reference["question"] != entry["question"]:
            continue
        for t in (q["start"], q["stop"] - 1):
            inp = copy.deepcopy(reference["input"])
            a = inp["assets"].index(q["asset"])
            f = field(inp, q["field"])
            f["values"][t][a], f["mask"][t][a] = None, False
            f["norm"] = normalization(f)
            if inp == entry["input"]:
                return
    raise ValueError(f"unpaired missing intervention in {entry['id']}")


def _audit(splits):
    owners = defaultdict(dict)
    ids = set()
    balancing = defaultdict(Counter)
    quad_groups = 0
    for split, rows in splits.items():
        groups = defaultdict(lambda: defaultdict(list))
        for entry in rows:
            group, panel, inp = entry["group"], entry["panel"], entry["input"]
            if entry["id"] in ids or entry["split"] != split:
                raise ValueError(f"duplicate or misplaced evidence row {entry['id']}")
            ids.add(entry["id"])
            validate(inp)
            if (entry["query"]["kind"] != _FAMILIES.get(entry["family"])
                    or entry["target"] != oracle(inp, entry["query"])):
                raise ValueError(f"incorrect evidence label in {entry['id']}")
            tokens = {"group": [group], "signature": [signature(entry)], "date": inp["dates"],
                      "asset": inp["assets"], "field": [f["name"] for f in inp["fields"]]}
            for kind, values in tokens.items():
                for value in values:
                    if owners[kind].setdefault(value, (split, group)) != (split, group):
                        raise ValueError(f"overlapping evidence {kind} for {group}")
            groups[group][panel].append(entry)

        expected = _PANELS.keys() if split == "dev" else {"base"}
        for group, panels in groups.items():
            if panels.keys() != expected:
                raise ValueError(f"incomplete evidence panels for {group}")
            for panel, entries in panels.items():
                if panel != "missing":
                    _audit_quartets(entries, split, panel, balancing)
                    quad_groups += 1
            if split == "dev":
                _audit_dev(panels)
    if any(counts[True] != counts[False] for counts in balancing.values()):
        raise ValueError("unbalanced numeric or text evidence projection")
    return {"groups": len(owners["group"]), "quad_groups": quad_groups, "balanced_views": len(balancing)}


def _summary(split, rows, digest):
    groups = len({r["group"] for r in rows})
    panels = dict(Counter(r["panel"] for r in rows))
    sizes = _PANELS if split == "dev" else {"base": _PANELS["base"]}
    n = _GROUP_COUNTS[split]
    if groups != n or panels != {panel: n * size for panel, size in sizes.items()}:
        raise ValueError(f"wrong frozen evidence counts for {split}")
    return {"sha256": digest, "rows": len(rows), "groups": groups,
            "families": dict(Counter(r["family"] for r in rows)), "panels": panels}


def prepare_data(out: Path) -> dict:
    """Write the deterministic evidence profile to its own directory."""
    out = Path(out)
    rng = random.Random(SEED)
    ids = iter(rng.sample(range(0x100, 0x1000), 4 * sum(_GROUP_COUNTS.values())))
    splits = {split: [entry for i in range(n) for entry in _scene(split, i, ids, rng)]
              for split, n in _GROUP_COUNTS.items()}
    manifest = {"protocol": 1, "seed": SEED, "profile": PROFILE, "checks": _audit(splits), "splits": {}}
    artifacts = {}
    for split, rows in splits.items():
        blob = "".join(compact(entry) + "\n" for entry in rows).encode("utf-8")
        artifacts[out / f"{split}.jsonl"] = blob
        manifest["splits"][split] = _summary(split, rows, hashlib.sha256(blob).hexdigest())
    manifest_path = out / "manifest.json"
    preflight = (manifest_path, *artifacts)
    artifacts[manifest_path] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    out.mkdir(parents=True, exist_ok=True)
    pending = set()
    for path in preflight:
        if path.exists():
            if path.read_bytes() != artifacts[path]:
                raise ValueError(f"conflicting evidence artifact at {path}")
        else:
            pending.add(path)
    for path, blob in artifacts.items():
        if path in pending:
            with path.open("xb") as stream:
                stream.write(blob)
    return manifest


def verify_data(path: Path) -> dict:
    """Verify the pinned profile, split digests, counts, and evidence checks."""
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_bytes())
    if (manifest.get("protocol"), manifest.get("seed"), manifest.get("profile")) != (1, SEED, PROFILE):
        raise ValueError("invalid evidence data profile")
    splits = {}
    if manifest["splits"].keys() != _GROUP_COUNTS.keys():
        raise ValueError("invalid evidence split list")
    for split in _GROUP_COUNTS:
        blob = (path / f"{split}.jsonl").read_bytes()
        recorded = manifest["splits"][split]
        digest = hashlib.sha256(blob).hexdigest()
        if digest != recorded["sha256"]:
            raise ValueError(f"invalid manifest digest for {split}")
        rows = [json.loads(line) for line in blob.splitlines()]
        if _summary(split, rows, digest) != recorded:
            raise ValueError(f"invalid manifest counts for {split}")
        splits[split] = rows
    if _audit(splits) != manifest["checks"]:
        raise ValueError("invalid evidence audit counts")
    return manifest
