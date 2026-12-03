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
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = root / "data" / "core"
    manifest = generate(data, "core")
    if manifest != json.loads((root / "records/core-manifest.json").read_text()):
        raise ValueError("regeneration differs from frozen manifest")
    files = [root / "pyproject.toml"]
    for name, glob in (("tensor_semantics", "*.py"), ("configs", "*.json"), ("scripts", "*.py"),
                       ("data/core", "*"), ("records", "base.SHA256SUMS")):
        files.extend((root / name).glob(glob))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def reproducible(info):
        info.uid = info.gid = info.mtime = 0
        info.uname = info.gname = ""
        info.mode = 0o644
        return info

    with args.output.open("wb") as output, gzip.GzipFile(fileobj=output, filename="", mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for f in sorted(files):
                tar.add(f, arcname=str(f.relative_to(root)), filter=reproducible)
    print(hashlib.sha256(args.output.read_bytes()).hexdigest(), args.output)


if __name__ == "__main__":
    main()
