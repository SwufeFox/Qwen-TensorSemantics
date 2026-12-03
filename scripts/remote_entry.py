"""Remote worker setup and export, shared by CLI and notebook."""
import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("work_deadline", type=float)
    p.add_argument("bundle_sha256")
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
        with log.open("w") as f:
            for cmd in (
                [sys.executable, "-m", "venv", "--without-pip", str(a.root / ".venv")],
                [*pip, "install", "--disable-pip-version-check", "-e", ".[train]"],
                [*pip, "freeze", "--exclude-editable"],
                [python, "scripts/remote_pilot.py", "--root", str(a.root),
                 "--deadline", str(a.work_deadline)],
            ):
                remaining = a.work_deadline - time.time()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, 0)
                subprocess.run(cmd, cwd=a.root, check=True, stdout=f, stderr=subprocess.STDOUT,
                               timeout=remaining)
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
            (a.root / "result.sha256").write_text(hashlib.file_digest(f, "sha256").hexdigest() + "\n")
        (a.root / "finished").touch()


if __name__ == "__main__":
    main()
