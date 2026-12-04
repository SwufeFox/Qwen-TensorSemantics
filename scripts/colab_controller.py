"""Run one uniquely named Colab GPU session and recover that session."""
import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

from qwen_evidence_experiment import CONFIG_PATH, DATA_PATH, STAGES


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sessions(output):
    return dict(re.findall(r"^\[([^\]]+)\] (\S+) \| Hardware:", output, re.MULTILINE))


def validate_evidence_bundle(path):
    with tarfile.open(path) as archive:
        names = set(archive.getnames())
    expected = {(DATA_PATH / name).as_posix() for name in ("manifest.json", "train.jsonl", "calibration.jsonl", "dev.jsonl")}
    if {name for name in names if name.startswith("data/")} != expected or CONFIG_PATH.as_posix() not in names:
        raise ValueError("expected the prepared evidence study bundle with train, calibration, and dev only")


def join_result(result, checksum, download, staging):
    manifest = staging / "result.parts.json"
    download(manifest)
    parts = json.loads(manifest.read_text(encoding="utf-8"))
    sizes, expected = (parts.get("sizes"), parts.get("sha256")) if isinstance(parts, dict) else (None, None)
    if (not isinstance(sizes, list) or not sizes or any(type(size) is not int or not 0 < size <= 4 * 1024**2 for size in sizes)
            or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)):
        raise ValueError("invalid multipart result manifest")
    temporary = result.with_suffix(".tmp")
    with temporary.open("wb") as output:
        for index, size in enumerate(sizes):
            part = staging / f"result.part-{index:03d}"
            download(part)
            if part.stat().st_size != size:
                raise ValueError(f"unexpected size for {part.name}")
            with part.open("rb") as source:
                shutil.copyfileobj(source, output)
            part.unlink()
    temporary.replace(result)
    checksum.write_text(expected + "\n", encoding="ascii")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cli", default="colab")
    p.add_argument("--auth", choices=["adc", "oauth2"], default="adc")
    p.add_argument("--gpu", choices=["T4", "L4", "G4", "A100", "H100"], default="A100")
    p.add_argument("--high-mem", action="store_true", help="request the CLI high-RAM runtime shape")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--probe-only", action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--diagnostic-checkpoints", type=Path, help="run frozen Qwen diagnostics using the recovered L4 checkpoints")
    modes.add_argument("--evidence-stage", choices=STAGES, help="run one frozen trend-evidence comparison")
    p.add_argument("--input-bundle", type=Path, help="prepared archive required for --evidence-stage")
    a = p.parse_args()
    if bool(a.evidence_stage) != bool(a.input_bundle):
        p.error("--evidence-stage and --input-bundle must be supplied together")
    if a.evidence_stage:
        if a.gpu == "T4" or a.probe_only:
            p.error("the evidence study requires a native BF16 GPU and a launch command")
        try:
            validate_evidence_bundle(a.input_bundle)
        except (OSError, ValueError, tarfile.TarError) as exc:
            p.error(str(exc))
    root = Path(__file__).resolve().parents[1]
    a.out.mkdir(parents=True, exist_ok=False)
    local = a.out.resolve()
    name = "tsl-" + uuid.uuid4().hex[:16]
    remote = f"/content/{name}"
    config = local / "cli-sessions.json"
    phases = local / "controller.log"
    report = {"name": name, "allocated_seconds": 0, "allocation": "not_attempted",
              "released": "not_applicable", "artifact": "not_available"}
    started = None
    known = False
    endpoint = None
    before = {}
    children = [a.cli, "--auth", a.auth, "--config", str(config)]
    env = dict(os.environ, NO_COLOR="1", TERM="dumb", COLUMNS="180")
    env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "360")

    def cli(*args, timeout=25, check=True, code=None):
        with phases.open("a") as log:
            print(f"{time.time():.3f} {' '.join(args)}", file=log)
        try:
            result = subprocess.run([*children, *args], input=code or "", text=True,
                                    stderr=subprocess.STDOUT, stdout=subprocess.PIPE,
                                    timeout=timeout, env=env, cwd=root)
            output = result.stdout
        except subprocess.TimeoutExpired as err:
            output = err.stdout or ""
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            result = subprocess.CompletedProcess([], 124)
        # Exclude first-time OAuth nonce/verification requests from stored logs.
        with phases.open("a") as log:
            for line in output.splitlines():
                if "https://accounts.google.com/o/oauth2" not in line:
                    print(line, file=log)
            print(f"exit={result.returncode}", file=log)
        if check and result.returncode:
            raise RuntimeError(f"Colab {args[0]} exit {result.returncode}; see controller.log")
        return result.returncode, output

    def python(code, timeout=25, check=True):
        return cli("exec", "-s", name, timeout=timeout, check=check, code=code)

    def transfer(*args, timeout, code=None):
        for attempt in range(3):
            status, output = cli(*args, timeout=timeout, check=False, code=code)
            if status == 0:
                return output
            if status != 124 and not re.search(r"Connection was lost|timed out|502|503|504", output, re.IGNORECASE):
                break
            if attempt < 2:
                time.sleep(10)
        raise RuntimeError(f"Colab {args[0]} exit {status}; see controller.log")

    def prepare(remote_code, timeout):
        return transfer("exec", "-s", name, timeout=timeout, code=remote_code)

    def stop_signal(sig, frame):
        raise InterruptedError(f"signal {sig}")

    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    try:
        _, version = cli("version")
        if "0.8.0" not in version:
            raise RuntimeError("controller verified against colab 0.8.0")
        if not a.probe_only:
            bundle = local / "input.tar.gz"
            if a.input_bundle:
                shutil.copyfile(a.input_bundle, bundle)
            else:
                package = [sys.executable, str(root / "scripts/package_run.py"), "--output", str(bundle)]
                if a.diagnostic_checkpoints:
                    package += ["--diagnostic-checkpoints", str(a.diagnostic_checkpoints.resolve())]
                subprocess.run(package, cwd=root, check=True, timeout=150)
        before = sessions(cli("sessions")[1])
        cli("usage")
        if a.probe_only:
            report["probe"] = "sessions_and_balance_reachable"
            return
        started = time.time()
        report["allocation"] = "requested"
        runtime_args = ["new", "-s", name, "--gpu", a.gpu]
        if a.high_mem:
            runtime_args.append("--high-mem")
        code, output = cli(*runtime_args, timeout=420, check=False)
        if code:
            lookup_code, lookup = cli("sessions", check=False)
            known = not lookup_code and name in sessions(lookup)
            endpoint = sessions(lookup).get(name)
            if not known:
                if code == 124 or re.search(r"ReadTimeout|read timed out", output, re.IGNORECASE):
                    report["allocation"] = "unconfirmed_after_timeout"
                    report["allocated_seconds"] = None
                    report["released"] = "unconfirmed"
                    report["new_endpoints_without_verified_ownership"] = sorted(
                        set(sessions(lookup).values()) - set(before.values()))
                else:
                    report["allocation"] = "failed"
                raise RuntimeError("allocation did not yield a verified named session")
        else:
            known = True
            endpoint = sessions(cli("sessions")[1]).get(name)
        report["allocation"] = "confirmed"
        cli("status", "-s", name)
        prepare(f"from pathlib import Path\nPath({remote!r}).mkdir(exist_ok=True)", timeout=60)
        remote_bundle = remote + "/input.tar.gz"
        chunks = []
        if a.diagnostic_checkpoints:
            # A single Contents API PUT expands the archive by 4/3 and timed out on Colab.
            with TemporaryDirectory(dir=local) as staging, bundle.open("rb") as source:
                for index, block in enumerate(iter(lambda: source.read(4 * 1024**2), b"")):
                    part = Path(staging) / f"input.part-{index:03d}"
                    part.write_bytes(block)
                    transfer("upload", "-s", name, str(part), remote + "/" + part.name, timeout=150)
                    chunks.append(part.name)
        else:
            transfer("upload", "-s", name, str(bundle), remote_bundle, timeout=120)
        bundle_sha256 = digest(bundle)
        cmd = ["python", remote + "/scripts/remote_entry.py", remote, bundle_sha256]
        if a.diagnostic_checkpoints:
            cmd.append("--diagnostic")
        elif a.evidence_stage:
            cmd += ["--evidence-stage", a.evidence_stage]
        prepare("import hashlib, shutil, subprocess, tarfile\n"
                "from pathlib import Path\n"
                f"bundle_path = Path({remote_bundle!r})\n"
                f"parts = [bundle_path.with_name(name) for name in {chunks!r}]\n"
                "if parts and not bundle_path.exists():\n"
                "    temporary = bundle_path.with_suffix('.tmp')\n"
                "    with temporary.open('wb') as output:\n"
                "        for part in parts:\n"
                "            with part.open('rb') as source:\n"
                "                shutil.copyfileobj(source, output)\n"
                "    temporary.replace(bundle_path)\n"
                "with bundle_path.open('rb') as source:\n"
                f"    if hashlib.file_digest(source, 'sha256').hexdigest() != {bundle_sha256!r}:\n"
                "        raise ValueError('uploaded bundle checksum mismatch')\n"
                "for part in parts:\n"
                "    part.unlink(missing_ok=True)\n"
                "with tarfile.open(bundle_path) as source:\n"
                "    source.extract('scripts/remote_entry.py', bundle_path.parent, filter='data')\n"
                "if 'worker' not in globals():\n"
                f"    worker = subprocess.Popen({cmd!r}, start_new_session=True, "
                f"stdout=open({remote + '/bootstrap.log'!r}, 'w'), stderr=subprocess.STDOUT)\n"
                "print(worker.pid)", timeout=90)
        while True:
            code, output = python(
                "from pathlib import Path\n"
                f"print('TSL_FINISHED=' + str(Path({remote + '/finished'!r}).exists()))\n"
                "print('TSL_WORKER_EXIT=' + str(worker.poll() if 'worker' in globals() else None))",
                check=False)
            if "TSL_FINISHED=True" in output or re.search(r"^TSL_WORKER_EXIT=-?\d+", output, re.MULTILINE):
                break
            if code:
                query, remaining = cli("sessions", check=False)
                listing = sessions(remaining)
                if query == 0 and name not in listing and endpoint not in listing.values():
                    raise RuntimeError("Colab ended the session before the worker finished")
            time.sleep(20)
    except (RuntimeError, OSError, subprocess.SubprocessError, InterruptedError) as exc:
        report["error"] = str(exc)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if started is not None and not known and report["allocation"] == "requested":
            lookup_code, lookup = cli("sessions", check=False)
            endpoint = sessions(lookup).get(name)
            known = lookup_code == 0 and endpoint is not None
            if known:
                report["allocation"] = "confirmed"
            else:
                report.update(allocation="unconfirmed_after_interrupt", allocated_seconds=None,
                              released="unconfirmed")
        # Never retry an allocation. Stop only a CLI name assigned by this invocation.
        if known:
            report["released"] = "unconfirmed"
            try:
                for f in ("worker.json", "bootstrap.log", "remote.log"):
                    cli("download", "-s", name, remote + "/" + f, str(local / f), timeout=30, check=False)
                result = local / "result.tar"
                checksum = local / "result.sha256"
                if a.evidence_stage:
                    def download(path):
                        transfer("download", "-s", name, remote + "/" + path.name, str(path), timeout=150)

                    with TemporaryDirectory(dir=local) as staging:
                        join_result(result, checksum, download, Path(staging))
                else:
                    transfer("download", "-s", name, remote + "/" + result.name, str(result), timeout=480)
                    remote_checksum = remote + "/" + checksum.name
                    try:
                        transfer("download", "-s", name, remote_checksum, str(checksum), timeout=30)
                    except RuntimeError:
                        output = prepare("from pathlib import Path\n"
                                         f"print('TSL_SHA256=' + Path({remote_checksum!r}).read_text().strip())", timeout=45)
                        match = re.search(r"(?m)^TSL_SHA256=([0-9a-f]{64})\s*$", output)
                        if match is None:
                            raise RuntimeError("Colab worker checksum unavailable; see controller.log")
                        checksum.write_text(match[1] + "\n", encoding="ascii")
                if digest(result) == checksum.read_text(encoding="ascii").strip():
                    with tarfile.open(result) as tar:
                        tar.extractall(local / "recovered", filter="data")
                    report["artifact"] = "verified"
                    worker_data = json.loads((local / "recovered/worker.json").read_text())
                    report["worker_status"] = worker_data["status"]
                    results = local / "recovered/runs/colab"
                    if a.diagnostic_checkpoints:
                        decision = results / "diagnostic/decision.json"
                        if decision.exists():
                            report["diagnostic_decision"] = json.loads(decision.read_text())["status"]
                    elif a.evidence_stage:
                        decision = results / "evidence" / a.evidence_stage / "decision.json"
                        if decision.exists():
                            report["evidence_decision"] = json.loads(decision.read_text())["status"]
                    elif (decision := results / "decision.json").exists():
                        report["pilot_decision"] = json.loads(decision.read_text())["status"]
                else:
                    report["artifact"] = "checksum_mismatch"
            except (RuntimeError, OSError, ValueError, tarfile.TarError, InterruptedError) as exc:
                report["artifact_error"] = str(exc)
            finally:
                for _ in range(2):
                    stop, stop_text = cli("stop", "-s", name, check=False)
                    query, remaining = cli("sessions", check=False)
                    listing = sessions(remaining)
                    if query == 0 and name not in listing and (
                        endpoint is not None and endpoint not in listing.values()
                        or stop == 0 and "Session terminated." in stop_text
                    ):
                        report["released"] = "confirmed"
                        break
                report["allocated_seconds"] = round(time.time() - started, 3)
                cli("usage", check=False)
        (local / "controller.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    if report.get("error") or (known and (
        report["released"] != "confirmed" or report["artifact"] != "verified"
        or report.get("worker_status") != "worker_completed"
        or (a.evidence_stage and report.get("evidence_decision") != "experiment_complete")
    )):
        sys.exit(1)


if __name__ == "__main__":
    main()
