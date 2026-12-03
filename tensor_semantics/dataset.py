import copy
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

from .protocol import normalization, validate
from .tasks import oracle

SEED = 20261202
DIRECT = ("The observed measure x equals q.", "q and x are the same quantity.",
          "Read q directly from x without taking a reciprocal.")
INVERSE = ("The observed measure x equals 1/q.", "q is the reciprocal of x.",
           "Recover q by dividing one by x.")
TRAIN_COUNTS = {"train": 256, "dev": 48, "test": 240}
CORE = {"joint", "observed", "paired", "delta"}


def compact(obj):
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def tensor(fields, assets=("a",), length=3):
    return {"assets": list(assets), "dates": [(date(2024, 1, 4) + timedelta(days=i)).isoformat()
                                             for i in range(length)],
            "axes": ["time (UTC date ascending)", "asset (identifier)",
                     "element (unordered estimates, where applicable)"],
            "fields": fields}


def matrix(values, name="f", mapping="identity", unit="1"):
    f = {"name": name, "kind": "matrix", "unit": unit, "mapping": mapping,
         "definition": (INVERSE if mapping == "inverse" else DIRECT)[0],
         "values": values, "mask": [[v is not None for v in row] for row in values]}
    f["norm"] = normalization(f)
    return f


def row(group, split, family, condition, inp, q, wording):
    validate(inp)
    return {"id": group + "/" + family + "/" + condition,
            "group": group, "split": split, "family": family, "condition": condition,
            "input": copy.deepcopy(inp), "query": copy.deepcopy(q), "question": wording,
            "target": oracle(inp, q)}


def joint(group, split, rng, heldout):
    low = rng.randint(19, 29) if heldout else rng.randint(1, 7)
    gap = rng.randint(2, 8) if heldout else rng.randint(2, 5)
    high = low + gap
    middle = low + rng.randrange(1, gap)
    trajectory = [low, high + rng.randint(1, 4), middle, high] if heldout else [low, rng.randint(1, 12), middle, rng.randint(1, 12), high]
    name = rng.choice(["f", "g", "h"])
    q = {"kind": "target", "field": name, "asset": "a", "start": 0, "stop": len(trajectory)}
    prototypes = []
    for reverse in (False, True):
        for mapping in ("identity", "inverse"):
            seq = trajectory[::-1] if reverse else trajectory
            inp = tensor([matrix([[v] for v in seq], name, mapping)], length=len(seq))
            cond = f"quad_{int(reverse)}_{mapping}"
            r = row(group, split, "joint", cond, inp, q,
                    "Using the definition, does target q rise from first to last?")
            prototypes.append(r)
            yield r
            yield row(group, split, "observed", cond, inp, dict(q, kind="observed"),
                      "Does observed x rise from first to last?")
            if split != "train":
                changed = copy.deepcopy(inp)
                changed["fields"][0]["definition"] = (DIRECT if mapping == "identity" else INVERSE)[1]
                yield row(group, split, "joint", "paraphrase_" + cond, changed, q,
                          "Using the definition, does target q rise from first to last?")
                changed["fields"][0]["definition"] = (DIRECT if mapping == "identity" else INVERSE)[2]
                changed["fields"][0]["name"] = "v" + str(rng.randrange(10000, 99999))
                yield row(group, split, "joint", "anonymous_" + cond, changed,
                          dict(q, field=changed["fields"][0]["name"]), r["question"])
                yield row(group, split, "joint", "wording_" + cond, inp, q,
                          "Is the terminal target quantity larger than its initial value?")
    for remove in (False, True):
        changed = copy.deepcopy(prototypes[0]["input"])
        if remove:
            f = changed["fields"][0]
            f["values"][0][0], f["mask"][0][0] = None, False
            f["norm"] = normalization(f)
            yield row(group, split, "joint", "masked", changed, q, prototypes[0]["question"])
        else:
            changed["fields"][0]["unit"] = ("USD", "cent", "1", "count")[int(group.rsplit("-", 1)[1]) % 4]
            changed["fields"][0]["definition"] = "A stored measurement."
            yield row(group, split, "metadata", "unit", changed, {"kind": "unit", "field": name},
                      "What is the stated unit of the field?")


def paired(group, split, rng, heldout):
    base = rng.randint(18, 27) if heldout else rng.randint(0, 6)
    gap = rng.choice([2, 3, 4])
    x = [base, base + gap, base + gap * 2]
    y = [v + 1 for v in x]
    order = rng.sample(range(3), 3)
    x, y = ([v[i] for i in order] for v in (x, y))
    other = [[rng.randrange(14), rng.randrange(14)] for _ in range(3)]
    a = matrix([[v, other[i][0]] for i, v in enumerate(x)], "f", unit="USD")
    b = matrix([[v, other[i][1]] for i, v in enumerate(y)], "g", unit="USD")
    for f in (a, b):
        f["definition"] = "Observed estimate."
    inp = tensor([a, b], ("a", "b"))
    q = {"kind": "paired", "fields": ["f", "g"], "asset": "a", "start": 0, "stop": 3}
    wording = "At how many aligned dates is the first estimate strictly above the second?"
    # Include both alignments in every split so either marginal alone is uninformative.
    yield row(group, split, "paired", "aligned", inp, q, wording)
    changed = copy.deepcopy(inp)
    cycled = y[1:] + y[:1]
    for i, v in enumerate(cycled):
        changed["fields"][1]["values"][i][0] = v
    yield row(group, split, "paired", "shuffled", changed, q, wording)
    if split != "train":
        for variant, source in (("aligned", inp), ("shuffled", changed)):
            permuted = copy.deepcopy(source)
            permuted["assets"].reverse()
            for f in permuted["fields"]:
                for key in ("values", "mask"):
                    for values in f[key]:
                        values.reverse()
            yield row(group, split, "paired", "assets_" + variant, permuted, q, wording)


def expressions(group, split, rng, heldout):
    low = rng.randint(19, 30) if heldout else rng.randint(0, 7)
    seq = [low, rng.randint(1, 15), low + rng.choice([-3, -2, -1, 0, 1, 2, 3])]
    inp = tensor([matrix([[v] for v in seq], unit="USD")])
    ast = {"op": "ts_delta", "field": "f", "asset": "a", "start": 0, "stop": 3}
    yield row(group, split, "delta", "base", inp, {"kind": "expr", "ast": ast},
              "Compute the named expression over the supplied tensor.")


def extension(group, split, rng, heldout):
    shift = rng.randint(12, 24) if heldout else rng.randint(0, 5)
    seq = [[0, 2 + shift, None], [None, None, None], [4 + shift + rng.randrange(160), None, None]]
    f = {"name": "f", "kind": "set", "unit": "USD", "mapping": "identity",
         "definition": "Unordered institutional estimates.", "values": [[v] for v in seq],
         "lengths": [[3], [0], [1]], "mask": [[[v is not None for v in r]] for r in seq]}
    f["norm"] = normalization(f)
    inp = tensor([f])
    ast = {"op": "vec_mean", "field": "f", "asset": "a", "time": 0}
    q = {"kind": "expr", "ast": ast}
    wording = "Compute the named expression over the supplied tensor."
    yield row(group, split, "vector", "base", inp, q, wording)
    changed = copy.deepcopy(inp)
    changed["fields"][0]["values"][0][0].reverse()
    changed["fields"][0]["mask"][0][0].reverse()
    yield row(group, split, "vector", "elements", changed, q, wording)
    yield row(group, split, "vector", "empty", inp, {"kind": "expr", "ast": dict(ast, time=1)}, wording)
    ordered = copy.deepcopy(inp)
    ordered["fields"][0]["kind"] = "ordered"
    ordered["fields"][0]["definition"] = "Ordered maturity buckets."
    yield row(group, split, "vector", "ordered", ordered, q, wording)
    rhs = dict(ast, time=2)
    # Train with subtraction of means, hold out division of means at test.
    composed = {"op": "safe_div" if split == "test" else "sub", "args": [ast, rhs]}
    yield row(group, split, "depth2", "base", inp, {"kind": "expr", "ast": composed}, wording)
    single = tensor([matrix([[shift], [1], [seq[2][0]]], unit="USD")])
    for op in ("sub", "safe_div"):
        left = {"op": "at", "field": "f", "asset": "a", "time": 0}
        right = dict(left, time=2)
        ast = {"op": op, "args": [left, right]}
        yield row(group, split, "primitive", op, single, {"kind": "expr", "ast": ast}, wording)


def records(profile, counts=None):
    counts = TRAIN_COUNTS if counts is None else counts
    builders = [extension] if profile == "extension" else [joint, paired, expressions]
    seen = set()
    group_index = 0
    for split_index, (split, n) in enumerate(counts.items()):
        for index in range(n):
            group = f"{profile}-{split}-{index:04}"
            rng = random.Random(SEED + split_index * 100000 + index)
            heldout = split == "test" and index % 4 == 0
            for attempt in range(10000):
                candidates = [r for builder in builders for r in builder(group, split, rng, heldout)]
                raw_signatures = {signature(r) for r in candidates}
                if not seen.intersection(raw_signatures):
                    break
            else:
                raise ValueError("trajectory space exhausted")
            seen.update(raw_signatures)
            for r in candidates:
                r["region"] = "holdout" if heldout else "in_region"
                r["input"]["dates"] = [(date(2000, 1, 1) + timedelta(days=group_index * 8 + t)).isoformat()
                                       for t in range(len(r["input"]["dates"]))]
                yield r
            group_index += 1


def signature(r):
    # Same underlying payload in reversed, permuted, masked, or rewritten rows is
    # already assigned together; additionally reject identical numeric payloads
    # anywhere across independently generated groups.
    f = r["input"]["fields"]
    return compact([x["values"] for x in f])


def leakage_check(rows):
    groups = defaultdict(set)
    signatures = defaultdict(set)
    dates = defaultdict(set)
    balancing = defaultdict(Counter)
    quads = defaultdict(list)
    for r in rows:
        groups[r["group"]].add(r["split"])
        signatures[signature(r)].add(r["group"])
        for d in r["input"]["dates"]:
            dates[d].add(r["group"])
        if r["family"] != "joint" or not r["condition"].startswith("quad_"):
            continue
        f = r["input"]["fields"][0]
        answer = r["target"]["answer"]
        quads[r["group"]].append(answer)
        for modality, keys in (("numbers", {"values", "mask", "norm"}),
                               ("metadata", {"name", "kind", "unit", "definition", "mapping"})):
            view = {k: v for k, v in f.items() if k in keys}
            view.update({k: r["input"][k] for k in ("assets", "dates", "axes")})
            view.update(query=r["query"], question=r["question"])
            balancing[r["split"], modality, compact(view)][answer] += 1
    assert all(len(s) == 1 for s in groups.values())
    assert all(len(s) == 1 for s in signatures.values())
    assert all(len(s) == 1 for s in dates.values())
    assert all(Counter(answers) == {True: 2, False: 2} for answers in quads.values())
    assert all(c[True] == c[False] for c in balancing.values())
    return {"groups": len(groups), "quad_groups": len(quads), "balanced_views": len(balancing)}


def generate(out, profile):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(records(profile))
    check = leakage_check(rows)
    manifest = {"protocol": 1, "seed": SEED, "profile": profile, "checks": check, "splits": {}}
    for split in TRAIN_COUNTS:
        subset = [r for r in rows if r["split"] == split]
        blob = "".join(compact(r) + "\n" for r in subset).encode()
        (out / f"{split}.jsonl").write_bytes(blob)
        manifest["splits"][split] = {
            "sha256": hashlib.sha256(blob).hexdigest(), "rows": len(subset),
            "groups": len({r["group"] for r in subset}),
            "families": dict(Counter(r["family"] for r in subset))}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]
