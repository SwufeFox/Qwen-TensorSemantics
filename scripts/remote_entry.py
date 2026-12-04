"""Remote worker setup and export, shared by CLI and notebook."""
import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import time
import tomllib
from pathlib import Path


def split_result(root, archive, sha256):
    sizes = []
    with archive.open("rb") as source:
        for index, chunk in enumerate(iter(lambda: source.read(4 * 1024**2), b"")):
            (root / f"result.part-{index:03d}").write_bytes(chunk)
            sizes.append(len(chunk))
    (root / "result.parts.json").write_text(json.dumps({"sizes": sizes, "sha256": sha256}) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("bundle_sha256")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--diagnostic", action="store_true")
    modes.add_argument("--evidence-stage")
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    archive = a.root / "input.tar.gz"
    log = a.root / "remote.log"
    state = {"status": "failed", "started_at": time.time()}
    try:
        with archive.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != a.bundle_sha256:
                raise ValueError("input bundle checksum mismatch")
        with tarfile.open(archive) as tar:
            tar.extractall(a.root, filter="data")
        python = str(a.root / ".venv/bin/python")
        pip = [sys.executable, "-m", "pip", "--python", python]
        venv = [sys.executable, "-m", "venv", "--without-pip"]
        install = [*pip, "install", "--disable-pip-version-check", "-e"]
        if a.diagnostic or a.evidence_stage:
            # The Colab image already includes CUDA Torch. Pin the Qwen stack without another CUDA download.
            venv.append("--system-site-packages")
            pins = tomllib.loads((a.root / "pyproject.toml").read_text())["project"]["optional-dependencies"]["qwen"]
            install += [".", *(pin for pin in pins if not pin.startswith(("torch==", "bitsandbytes==")))]
            if a.evidence_stage:
                stage = [python, "scripts/qwen_evidence_experiment.py", "--root", str(a.root), "--stage", a.evidence_stage]
            else:
                stage = [python, "scripts/qwen_bottleneck.py", "--data", "data/core", "--checkpoints", "diagnostic",
                         "--source-record", "diagnostic/source-summary.json", "--out", "runs/colab/diagnostic"]
        else:
            install.append(".[qwen]")
            stage = [python, "scripts/remote_pilot.py", "--root", str(a.root)]
        with log.open("w") as f:
            for cmd in (
                [*venv, str(a.root / ".venv")],
                install,
                [*pip, "freeze", "--exclude-editable"],
                stage,
            ):
                subprocess.run(cmd, cwd=a.root, check=True, stdout=f, stderr=subprocess.STDOUT)
        state["status"] = "worker_completed"
    except (subprocess.SubprocessError, OSError, ValueError, tarfile.TarError) as exc:
        state["error"] = str(exc)
    finally:
        state["ended_at"] = time.time()
        (a.root / "worker.json").write_text(json.dumps(state, indent=2) + "\n")
        tmp = a.root / "result.tmp"
        out = a.root / "result.tar"
        with tarfile.open(tmp, "w") as tar:
            for f in [log, a.root / "worker.json", a.root / "runs" / "colab"]:
                if f.exists():
                    tar.add(f, arcname=str(f.relative_to(a.root)),
                            filter=lambda entry: None if entry.name.endswith(".tmp") else entry)
        tmp.replace(out)
        with out.open("rb") as f:
            sha256 = hashlib.file_digest(f, "sha256").hexdigest()
        (a.root / "result.sha256").write_text(sha256 + "\n")
        if a.evidence_stage:
            split_result(a.root, out, sha256)
        (a.root / "finished").touch()


if __name__ == "__main__":
    main()
