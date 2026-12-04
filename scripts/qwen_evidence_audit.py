"""Replay visible scalar evidence on the frozen Qwen L4 train/dev records."""

import argparse
import json
import math
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path

from tensor_semantics.dataset import CORE, compact, load_rows
from tensor_semantics.protocol import field
from tensor_semantics.scoring import invalid_constant, report, score, unique_keys
from tensor_semantics.tasks import endpoint_refs
from tensor_semantics.tools import tool

ARMS = ("A", "B")
METADATA = ("id", "group", "family", "region", "condition")
SCORES = ("json", "answer", "evidence", "joint")


def check_hash(path, expected):
    with path.open("rb") as handle:
        actual = file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def decode_attempt(decoded):
    try:
        obj = json.loads(decoded, object_pairs_hook=unique_keys, parse_constant=invalid_constant)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(obj, dict) or set(obj) != {"answer", "evidence", "status"}:
        return None
    evidence = obj["evidence"]
    if not isinstance(evidence, list) or any(not isinstance(item, list) or not item for item in evidence):
        return None
    return obj


def scalar_coordinate(item):
    if len(item) == 4 and type(item[0]) is str and type(item[1]) is str and type(item[2]) is int:
        return tuple(item[:3])
    return None


def replay_values(inp, decoded, attempt):
    """Return the replay and zero-based evidence indices with numeric replacements."""
    if attempt is None:
        return decoded, []
    evidence = attempt["evidence"].copy()
    edits = []
    for index, item in enumerate(evidence):
        coordinate = scalar_coordinate(item)
        if coordinate is None or type(item[3]) not in (int, float):
            continue
        name, asset, time = coordinate
        emitted = item[3]
        if type(emitted) is float and not math.isfinite(emitted):
            continue
        try:
            exact = tool(inp, "raw", {"name": name, "asset": asset, "time": time})["value"]
        except ValueError:
            continue
        if type(exact) in (int, float) and emitted != exact:
            evidence[index] = [*coordinate, exact]
            edits.append({"index": index, "before": emitted, "after": exact})
    if not edits:
        return decoded, []
    try:
        return compact({**attempt, "evidence": evidence}), edits
    except (ValueError, RecursionError):
        return decoded, []


def coordinate_coverage(row, attempt):
    items = attempt["evidence"] if attempt is not None else []
    coords = {scalar_coordinate(item) for item in items}
    query = row["query"]
    required = endpoint_refs(query)
    result = {"required": len(required), "emitted": sum(coord in coords for coord in required)}
    if query["kind"] == "target":
        name = query["field"]
        result["correct_mapping"] = ["mapping", name, field(row["input"], name)["mapping"]] in items
    return result


def trace_coverage(train, arms):
    pool = [row for row in train if row["family"] in CORE]
    pool_ids = {row["id"] for row in pool}
    if len(pool_ids) != len(pool):
        raise ValueError("duplicate train IDs in pilot pool")

    traces = {}
    for arm, inputs in arms.items():
        run = inputs["run"]
        cfg = run["config"]
        trace = inputs["steps"]
        if (cfg["phase"] != "pilot" or cfg["group_limit"] is not None or run["initial_step"] != 0
                or run["training_examples"] != len(pool) or len(trace) != run["step"]
                or run["step"] != cfg["steps"] or not trace):
            raise ValueError(f"unexpected pilot pool or step count in arm {arm}")
        steps = []
        for step, item in enumerate(trace, 1):
            ids = item["sample_ids"]
            if item["step"] != step or len(ids) != cfg["batch"] or not pool_ids.issuperset(ids):
                raise ValueError(f"unexpected draw in arm {arm} step {step}")
            steps.append(ids)
        traces[arm] = steps
    if traces["A"] != traces["B"]:
        raise ValueError("A and B drew different sample IDs or order")

    uses = Counter(sample for step in traces["A"] for sample in step)
    family_rows = defaultdict(list)
    scenario_rows = defaultdict(list)
    for row in pool:
        count = uses[row["id"]]
        family_rows[row["family"]].append(count)
        scenario_rows[row["group"]].append(count)

    def coverage(counts):
        return {"items": len(counts), "unique_seen": sum(n > 0 for n in counts), "draws": sum(counts)}

    return {"identical_draws_and_order": True, "steps_per_arm": len(traces["A"]),
            "frozen_train_rows": len(train), **coverage(list(map(uses.__getitem__, pool_ids))),
            "families": {key: coverage(counts) for key, counts in sorted(family_rows.items())},
            "scenarios": len(scenario_rows), "visited_scenarios": sum(any(c) for c in scenario_rows.values()),
            "complete_scenarios": sum(all(c) for c in scenario_rows.values()),
            "unique_seen_per_scenario_histogram": dict(sorted(Counter(
                sum(n > 0 for n in counts) for counts in scenario_rows.values()).items())),
            "draws_per_item_histogram": dict(sorted(Counter(uses[row_id] for row_id in pool_ids).items()))}


def counts(replays):
    result = {"n": len(replays), **{
        stage: {key: sum(r[stage][key] for r in replays) for key in SCORES}
        for stage in ("before", "after")},
        "malformed_attempts": sum(r["malformed_attempt"] for r in replays),
        "edited_attempts": sum(bool(r["edits"]) for r in replays),
        "scalar_value_edits": sum(len(r["edits"]) for r in replays)}
    endpoint_rows = [r for r in replays if "coordinates" in r]
    if endpoint_rows:
        missing = [r for r in endpoint_rows if r["coordinates"]["emitted"] < r["coordinates"]["required"]]
        mapping_rows = [r for r in endpoint_rows if "correct_mapping" in r["coordinates"]]
        result["coordinates"] = {
            "attempts": len(endpoint_rows),
            "required": sum(r["coordinates"]["required"] for r in endpoint_rows),
            "emitted_required": sum(r["coordinates"]["emitted"] for r in endpoint_rows),
            "complete_attempts": len(endpoint_rows) - len(missing),
            "missing_attempts": len(missing),
            "missing_among_before_evidence_failures": sum(not r["before"]["evidence"] for r in missing),
            "missing_and_correct_answer": sum(r["before"]["answer"] for r in missing),
            "target_attempts": len(mapping_rows),
            "correct_mapping_attempts": sum(r["coordinates"]["correct_mapping"] for r in mapping_rows),
        }
    return result


def audit_arm(arm, dev, inputs):
    before, after, replays = [], [], []
    buckets = defaultdict(list)
    for row, archived in zip(dev, inputs["predictions"], strict=True):
        meta = {key: row[key] for key in METADATA}
        if any(archived[key] != value for key, value in meta.items()) or archived["target"] != row["target"]:
            raise ValueError(f"arm {arm} prediction does not match frozen dev row {row['id']}")
        decoded = archived["decoded"]
        attempt = decode_attempt(decoded)
        replayed, edits = replay_values(row["input"], decoded, attempt)
        base_score, replay_score = score(row, decoded), score(row, replayed)
        if base_score != archived["score"]:
            raise ValueError(f"arm {arm} baseline score changed for {row['id']}")
        if any(base_score[k] != replay_score[k] for k in ("json", "answer")) or any(
                base_score[k] and not replay_score[k] for k in ("evidence", "joint")):
            raise ValueError(f"arm {arm} scalar replay changed answer/JSON or regressed on {row['id']}")
        before.append({**meta, "score": base_score})
        after.append({**meta, "score": replay_score})
        replay = {"arm": arm, "id": row["id"], "before": base_score, "after": replay_score,
                  "malformed_attempt": attempt is None, "edits": edits}
        if row["family"] in {"joint", "observed"}:
            replay["coordinates"] = coordinate_coverage(row, attempt)
        replays.append(replay)
        for key in ("overall", row["family"], f"{row['family']}/{row['condition']}"):
            buckets[key].append(replay)
    baseline_report = report(before)
    if any(inputs["metrics"][k] != v for k, v in baseline_report.items()):
        raise ValueError(f"arm {arm} baseline report differs from archive")
    return {"before": baseline_report, "after": report(after),
            "counts": {key: counts(rows) for key, rows in sorted(buckets.items())}}, replays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    historical = json.loads((args.archive / "summary.json").read_text(encoding="utf-8"))
    manifest_path = args.data / "manifest.json"
    manifest_digest = historical["source_data_manifest_sha256"]
    check_hash(manifest_path, manifest_digest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["profile"] != "core":
        raise ValueError("this audit requires the archived core profile")
    data = {}
    for split in ("train", "dev"):
        path = args.data / f"{split}.jsonl"
        check_hash(path, manifest["splits"][split]["sha256"])
        data[split] = load_rows(path)
        if len(data[split]) != manifest["splits"][split]["rows"] or any(r["split"] != split for r in data[split]):
            raise ValueError(f"unexpected rows in frozen {split} split")

    archives = {}
    verified_hashes = {}
    for arm in ARMS:
        inputs = {}
        for key, filename in (("steps", "steps.jsonl"), ("predictions", "dev.predictions.jsonl"),
                              ("metrics", "dev.metrics.json"), ("run", "run.json")):
            relative = f"pilot-{arm}/{filename}"
            path = args.archive / relative
            digest = historical["archive_sha256"][relative]
            check_hash(path, digest)
            verified_hashes[relative] = digest
            inputs[key] = load_rows(path) if path.suffix == ".jsonl" else json.loads(path.read_text(encoding="utf-8"))
        if (inputs["run"]["manifest_sha256"] != manifest_digest or inputs["run"]["variant"] != arm
                or inputs["run"]["eval_split"] != "dev" or inputs["run"]["n_eval"] != len(data["dev"])):
            raise ValueError(f"arm {arm} run metadata does not match the frozen dev replay")
        archives[arm] = inputs
    coverage = trace_coverage(data["train"], archives)
    results, replays = {}, []
    for arm in ARMS:
        results[arm], events = audit_arm(arm, data["dev"], archives[arm])
        replays.extend(events)

    summary = {
        "source": {"manifest_sha256": manifest_digest, "archive_sha256": verified_hashes,
                   "pilot_decision": historical["decision"]["status"],
                   "dev_status": historical["decision"]["dev"]},
        "coverage": coverage,
        "replay": {"scope": "Every frozen dev row in each arm",
                   "intervention": "Replace emitted finite numeric values at valid visible scalar coordinates only",
                   "coordinate_metric": "Required endpoint recall ignoring claimed value, including masked endpoints",
                   "interpretation": "Rescues bound the gain from perfect copying at these emitted coordinates, "
                   "conditional on fixed answers, statuses and evidence structure"},
        "arms": results,
    }
    args.out.mkdir(parents=True)
    (args.out / "summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
    with (args.out / "replays.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for replay in replays:
            handle.write(compact(replay) + "\n")


if __name__ == "__main__":
    main()
