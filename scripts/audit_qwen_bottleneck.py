"""Verify recovered Qwen diagnostics and archive results without checkpoints or test inputs."""
import argparse
import hashlib
import json
import math
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from qwen_bottleneck import panels
from qwen_evidence_audit import ARMS, METADATA, check_hash, decode_attempt, replay_values
from qwen_readout import observed_up, score_trends
from train_rule_curriculum import digest
from tensor_semantics.dataset import compact, load_rows
from tensor_semantics.protocol import cell
from tensor_semantics.rule_curriculum import evaluate_rules, score_rule
from tensor_semantics.scoring import compare, report, score
from tensor_semantics.tasks import endpoint_refs
from tensor_semantics.train import dataset_rows, dump


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ordered(rows, path):
    predictions = load_rows(path)
    assert [r["id"] for r in predictions] == [r["id"] for r in rows], path
    return predictions


def verify_generation(source, splits):
    matrix = load(source / "zero-shot.json")
    tensor_arms = []
    count = 0
    for mode in ("direct", "thinking"):
        for name, rows in splits.items():
            folder = source / mode
            predictions = ordered(rows, folder / f"{name}.predictions.jsonl")
            metrics = load(folder / f"{name}.metrics.json")
            assert metrics == matrix[mode][name]
            statistics = {key: value for key, value in metrics.items() if key != "generation"}
            if name == "tensor_panel":
                assert all(score(row, p["decoded"]) == p["score"] for row, p in zip(rows, predictions, strict=True))
                assert report(predictions) == statistics
                tensor_arms.append(predictions)
            else:
                expected = evaluate_rules(rows, predictions)
                expected.pop("passed")
                assert statistics == expected
            generated = metrics["generation"]
            assert generated["length"] == sum(p["finish"] == "length" for p in predictions)
            assert generated["thinking_unclosed"] == sum(mode == "thinking" and not p["thinking_closed"] for p in predictions)
            assert generated["generated_tokens"] == sum(p["generated_tokens"] for p in predictions)
            assert generated["n"] == len(predictions)
            count += len(predictions)
    assert compare(*tensor_arms) == matrix["tensor_paired"]
    return count


def compare_assistance(source, splits):
    endpoints = splits["visible_endpoints"]
    directions = splits["given_observed_direction"]
    assert [r["id"] for r in endpoints] == [r["id"] for r in directions]
    results = {}
    for mode in ("direct", "thinking"):
        folder = source / mode
        tensor = {p["id"]: p["score"]["answer"] for p in load_rows(folder / "tensor_panel.predictions.jsonl")}
        choices = {"full_tensor": [tensor[r["id"]] for r in endpoints]}
        for name, rows in (("visible_endpoints", endpoints), ("given_observed_direction", directions)):
            predictions = ordered(rows, folder / f"{name}.predictions.jsonl")
            choices[name] = [score_rule(r, p["decoded"])["answer"] for r, p in zip(rows, predictions, strict=True)]
        pairs = list(zip(choices["visible_endpoints"], choices["given_observed_direction"], strict=True))
        results[mode] = {"n": len(endpoints), **{name: sum(correct) for name, correct in choices.items()},
                         "direction_over_endpoints": {"rescued": sum(not a and b for a, b in pairs),
                                                      "regressed": sum(a and not b for a, b in pairs)}}
    return results


def verify_readouts(source, train, dev):
    assert load(source / "readout_manifest.json") == {split: [r["id"] for r in rows]
                                                      for split, rows in (("train", train), ("dev", dev))}
    results = load(source / "readouts.json")
    layers = {"before_adapters", "final", "restricted_boolean"}
    slot_layers = {"numeric_slots_before_adapters", "numeric_slots_final"}
    expected = {"trained_A": layers, "trained_B": layers | slot_layers,
                "B_without_slots": layers, "B_without_lora": layers | slot_layers}
    assert set(results) == set(expected)
    truth = [[float(cell(r["input"], *ref)) for ref in endpoint_refs(r["query"])] for r in dev]
    count = 0
    for variant, types in results.items():
        assert set(types) == expected[variant]
        folder = source / "readouts" / variant
        assert load(folder / "metrics.json") == types
        for name, statistics in types.items():
            values = ordered(dev, folder / f"{name}.jsonl")
            if name.startswith("numeric_slots_"):
                errors = [abs(x - y) for correct, p in zip(truth, values, strict=True)
                          for x, y in zip(correct, p["values"], strict=True)]
                assert len(errors) == statistics["values"]
                assert math.isclose(math.fsum(errors) / len(errors), statistics["mae"], rel_tol=1e-10)
                assert statistics["direction_correct"] == sum(
                    (a < b) == (p["values"][0] < p["values"][1]) for (a, b), p in zip(truth, values, strict=True))
                assert statistics["rows"] == len(dev)
            else:
                scores = score_trends(dev, {p["id"]: p for p in values})
                if name != "restricted_boolean":
                    scores["permuted_observed_up"] = {"correct": sum(p["permuted_observed_up"] == observed_up(r)
                                                                   for r, p in zip(dev, values, strict=True)),
                                                       "n": len(dev)}
                assert scores == statistics
            count += len(values)
    return count


def replay_readout_answers(source, dev, historical, checkpoint_hashes):
    lineage = load(historical / "summary.json")
    results = {}
    for arm in ARMS:
        recorded = lineage["stages"]["pilot/dev"]["arms"][arm]
        assert recorded["checkpoint_sha256"] == checkpoint_hashes[arm]
        relative = f"pilot-{arm}/dev.predictions.jsonl"
        prediction_path = historical / relative
        check_hash(prediction_path, lineage["archive_sha256"][relative])
        native = {p["id"]: p for p in load_rows(prediction_path)}
        folder = source / "readouts" / f"trained_{arm}"
        restricted = ordered(dev, folder / "restricted_boolean.jsonl")
        components = ordered(dev, folder / "final.jsonl")
        scored = {name: [] for name in ("free_generation", "exact_lookup", "restricted_boolean", "composed_answer")}
        for row, choice, heads in zip(dev, restricted, components, strict=True):
            original = native[row["id"]]
            meta = {key: row[key] for key in METADATA}
            assert all(original[key] == value for key, value in meta.items())
            decoded = original["decoded"]
            assert score(row, decoded) == original["score"]
            lookup, _ = replay_values(row["input"], decoded, decode_attempt(decoded))
            attempt = decode_attempt(lookup)
            answers = {"restricted_boolean": choice["answer"],
                       "composed_answer": heads["observed_up"] != heads["apply_inverse"]}
            attempts = {"free_generation": decoded, "exact_lookup": lookup}
            attempts.update({name: compact({**attempt, "answer": answer}) if attempt is not None else lookup
                             for name, answer in answers.items()})
            for name, output in attempts.items():
                scored[name].append({**meta, "score": score(row, output)})
        results[arm] = {name: report(predictions) for name, predictions in scored.items()}
    return results


def extract_result(root, extracted, controller, log, recovery):
    archive = root / "result.tar"
    verification = {"sha256": digest(archive), "worker_sha256_available": recovery is None}
    if recovery is None:
        assert controller["artifact"] == "verified" and controller["worker_status"] == "worker_completed"
        assert verification["sha256"] == (root / "result.sha256").read_text().strip()
    else:
        assert controller["artifact"] == "not_available" and not (root / "result.sha256").exists()
        assert "TSL_FINISHED=True" in log and "TSL_WORKER_EXIT=0" in log
    with tarfile.open(archive) as bundle:
        bundle.extractall(extracted, filter="data")
    assert load(extracted / "worker.json")["status"] == "worker_completed"
    if recovery is not None:
        source = extracted / "runs/colab/diagnostic"
        backup, tensor_prefix = recovery
        for name in ("worker.json", "remote.log"):
            assert (extracted / name).read_bytes() == (root / name).read_bytes()
        with tarfile.open(backup) as bundle:
            members = [entry for entry in bundle.getmembers() if entry.isfile()]
            assert members
            for entry in members:
                path = (source / entry.name).resolve()
                assert path.is_relative_to(source.resolve())
                with bundle.extractfile(entry) as recorded:
                    assert path.read_bytes() == recorded.read()
        independent = tensor_prefix.read_bytes()
        tensor = (source / "thinking/tensor_panel.predictions.jsonl").read_bytes()
        assert independent and independent.endswith(b"\n") and tensor.startswith(independent)
        verification.update(verified_backup_sha256=digest(backup), matched_backup_files=len(members),
                            matched_live_tensor_rows=independent.count(b"\n"),
                            matched_independent_downloads=["worker.json", "remote.log"])
    return verification


def audit(root, data, out, earlier, historical, recovery=None):
    controller = load(root / "controller.json")
    assert controller["allocation"] == controller["released"] == "confirmed"
    log = (root / "controller.log").read_text(encoding="utf-8")
    confirmed = log.rsplit(" stop -s ", 1)[1]
    assert all(x in confirmed for x in ("Session terminated.", "No active sessions found on server.", "Active assignments: 0"))
    with TemporaryDirectory() as staging:
        extracted = Path(staging)
        verification = extract_result(root, extracted, controller, log, recovery)
        audit_predictions(root, extracted, data, out, earlier, historical, controller, verification, recovery)


def audit_predictions(root, extracted, data, out, earlier, historical, controller, verification, recovery):
    packed_checkpoints = {}
    with tarfile.open(root / "input.tar.gz") as bundle:
        assert {n for n in bundle.getnames() if n.startswith("data/core/")} == {
            "data/core/manifest.json", "data/core/train.jsonl", "data/core/dev.jsonl"}
        for arm in ("A", "B"):
            with bundle.extractfile(f"diagnostic/pilot-{arm}/checkpoint.pt") as weights:
                packed_checkpoints[arm] = hashlib.file_digest(weights, "sha256").hexdigest()
    source = extracted / "runs/colab/diagnostic"
    decision = load(source / "decision.json")
    assert decision["test"] == "sealed" and decision["status"] == "diagnostics_complete"
    if recovery is None:
        assert decision["status"] == controller["diagnostic_decision"]
    settings = load(source / "settings.json")
    assert settings["data_manifest_sha256"] == digest(data / "manifest.json")
    assert settings["checkpoint_sha256"] == packed_checkpoints
    text, tensor, train, dev = panels(*(dataset_rows(data, split) for split in ("train", "dev")))
    splits = {**text, "tensor_panel": tensor}
    manifest = load(source / "panel_manifest.json")
    assert set(splits) == set(manifest)
    for split, rows in splits.items():
        path = source / f"{split}.jsonl"
        ordered(rows, path)
        expected = "".join(compact(row) + "\n" for row in rows).encode()
        assert hashlib.sha256(expected).hexdigest() == digest(path) == manifest[split]["sha256"]
        assert manifest[split]["rows"] == len(rows)
        assert manifest[split]["groups"] == len({r["group"] for r in rows})
    rescore = {"zero_shot_predictions": verify_generation(source, splits),
               "readout_predictions": verify_readouts(source, train, dev)}
    contrasts = {"assistance": compare_assistance(source, splits),
                 "readout_answer_replay": replay_readout_answers(source, dev, historical, packed_checkpoints)}
    out.mkdir(parents=True)
    files = {p.relative_to(source).as_posix(): p for p in source.rglob("*") if p.is_file()}
    files.update({name: root / name for name in ("controller.json", "controller.log")})
    files.update({name: extracted / name for name in ("remote.log", "worker.json")})
    if recovery is None:
        files["result.sha256"] = root / "result.sha256"
    else:
        files.update({f"recovery/{path.name}": path for path in recovery})
    attempts = []
    for attempt in earlier:
        state = load(attempt / "controller.json")
        post = (attempt / "controller.log").read_text(encoding="utf-8").rsplit(" new -s ", 1)[1]
        assert "No active sessions found on server." in post
        if state["allocation"] == "confirmed":
            assert state["released"] == "confirmed" and "Session terminated." in post
        else:
            assert state["allocated_seconds"] in (0, None)
        attempts.append({"directory": attempt.name, **state})
        for name in ("controller.json", "controller.log"):
            files[f"earlier/{attempt.name}/{name}"] = attempt / name
    hashes = {}
    for name, path in sorted(files.items()):
        destination = out / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        hashes[name] = digest(destination)
        assert hashes[name] == digest(path)
    dump(out / "contrasts.json", contrasts)
    hashes["contrasts.json"] = digest(out / "contrasts.json")
    result = {"input_bundle_sha256": digest(root / "input.tar.gz"), "result_archive": verification, **rescore,
              "controller": controller, "earlier_attempts": attempts,
              "total_confirmed_allocated_seconds": sum(a["allocated_seconds"] or 0 for a in [*attempts, controller]),
              "archive_sha256": hashes}
    dump(out / "audit.json", result)
    print(json.dumps({**rescore, "files": len(hashes), "released": controller["released"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/core"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--earlier", type=Path, nargs="*", default=[])
    parser.add_argument("--historical", type=Path, default=Path("records/qwen-tensor-ab/l4-bf16"))
    parser.add_argument("--local-recovery", type=Path, nargs=2, metavar=("VERIFIED_BACKUP", "TENSOR_PREFIX"),
                        help="audit a downloaded archive whose worker checksum was lost after runtime release")
    args = parser.parse_args()
    audit(args.run, args.data, args.out, args.earlier, args.historical, args.local_recovery)
