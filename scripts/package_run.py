"""Build a deterministic input bundle after regenerating and validating data."""
import argparse
import gzip
import hashlib
import json
import tarfile
from pathlib import Path

from tensor_semantics.dataset import generate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--diagnostic-checkpoints", type=Path, help="recovered L4 stage directory with the A/B checkpoints")
    modes.add_argument("--evidence-data", type=Path, help="new or frozen study data directory for the evidence experiment")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    if not args.evidence_data:
        data = root / "data" / "core"
        frozen = json.loads((root / "records/core-manifest.json").read_text())
        manifest = json.loads((data / "manifest.json").read_text()) if args.diagnostic_checkpoints else generate(data, "core")
        if manifest != frozen:
            raise ValueError("regeneration differs from frozen manifest")
    files = [root / "pyproject.toml"]
    for name in ("tensor_semantics", "scripts"):
        files.extend((root / name).glob("*.py"))
    if args.diagnostic_checkpoints:
        files.extend(data / name for name in ("manifest.json", "train.jsonl", "dev.jsonl"))
    elif not args.evidence_data:
        files.extend((root / "configs").glob("*.json"))
        files.extend(data.glob("*"))
        files.append(root / "records/base.SHA256SUMS")
    entries = [(file, str(file.relative_to(root))) for file in files]
    if args.evidence_data:
        from qwen_evidence_experiment import CONFIG_PATH, DATA_PATH, load_config
        from tensor_semantics.evidence_data import prepare_data, verify_data

        data = args.evidence_data
        manifest = verify_data(data) if (data / "manifest.json").is_file() else prepare_data(data)
        load_config(root / CONFIG_PATH, manifest)
        entries.append((root / CONFIG_PATH, CONFIG_PATH.as_posix()))
        for name in ("manifest.json", "train.jsonl", "calibration.jsonl", "dev.jsonl"):
            entries.append((data / name, (DATA_PATH / name).as_posix()))
    if args.diagnostic_checkpoints:
        summary = root / "records/qwen-tensor-ab/l4-bf16/summary.json"
        audit = json.loads(summary.read_text())
        entries.append((summary, "diagnostic/source-summary.json"))
        for arm in ("A", "B"):
            name = f"pilot-{arm}/checkpoint.pt"
            file = args.diagnostic_checkpoints / name
            with file.open("rb") as checkpoint:
                if hashlib.file_digest(checkpoint, "sha256").hexdigest() != audit["stages"]["pilot/dev"]["arms"][arm]["checkpoint_sha256"]:
                    raise ValueError(f"{arm} checkpoint differs from the frozen L4 result")
            entries.append((file, "diagnostic/" + name))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def reproducible(info):
        info.uid = info.gid = info.mtime = 0
        info.uname = info.gname = ""
        info.mode = 0o644
        return info

    with args.output.open("wb") as output, gzip.GzipFile(fileobj=output, filename="", mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for file, name in sorted(entries, key=lambda entry: entry[1]):
                tar.add(file, arcname=name, filter=reproducible)
    print(hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output)


if __name__ == "__main__":
    main()
