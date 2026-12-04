"""Run one uniquely named Colab GPU session and recover that session."""
import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sessions(output):
    return dict(re.findall(r"^\[([^\]]+)\] (\S+) \| Hardware:", output, re.MULTILINE))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cli", default="colab")
    p.add_argument("--auth", choices=["adc", "oauth2"], default="adc")
    p.add_argument("--gpu", choices=["T4", "L4", "A100", "H100"], default="A100")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--probe-only", action="store_true")
    a = p.parse_args()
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
            subprocess.run([sys.executable, str(root / "scripts/package_run.py"), "--output", str(bundle)],
                           cwd=root, check=True, timeout=150)
        before = sessions(cli("sessions")[1])
        cli("usage")
        if a.probe_only:
            report["probe"] = "sessions_and_balance_reachable"
            return
        started = time.time()
        report["allocation"] = "requested"
        code, output = cli("new", "-s", name, "--gpu", a.gpu, timeout=420, check=False)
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
        python(f"from pathlib import Path\nPath({remote!r}).mkdir(exist_ok=False)")
        cli("upload", "-s", name, str(bundle), remote + "/input.tar.gz", timeout=120)
        bundle_sha256 = digest(bundle)
        cmd = ["python", remote + "/scripts/remote_entry.py", remote, bundle_sha256]
        python("import hashlib, subprocess, tarfile\n"
               "from pathlib import Path\n"
               f"bundle_path = Path({remote + '/input.tar.gz'!r})\n"
               "with bundle_path.open('rb') as source:\n"
               f"    if hashlib.file_digest(source, 'sha256').hexdigest() != {bundle_sha256!r}:\n"
               "        raise ValueError('uploaded bundle checksum mismatch')\n"
               "with tarfile.open(bundle_path) as source:\n"
               "    source.extract('scripts/remote_entry.py', bundle_path.parent, filter='data')\n"
               f"worker = subprocess.Popen({cmd!r}, start_new_session=True, "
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
                for f in ("worker.json", "bootstrap.log", "remote.log", "result.sha256", "result.tar"):
                    cli("download", "-s", name, remote + "/" + f, str(local / f),
                        timeout=480 if f == "result.tar" else 30, check=False)
                if (local / "result.tar").exists() and (local / "result.sha256").exists():
                    actual = digest(local / "result.tar")
                    if actual == (local / "result.sha256").read_text().strip():
                        with tarfile.open(local / "result.tar") as tar:
                            tar.extractall(local / "recovered", filter="data")
                        report["artifact"] = "verified"
                        worker_data = json.loads((local / "recovered/worker.json").read_text())
                        report["worker_status"] = worker_data["status"]
                        decision = local / "recovered/runs/colab/decision.json"
                        if decision.exists():
                            report["pilot_decision"] = json.loads(decision.read_text())["status"]
                    else:
                        report["artifact"] = "checksum_mismatch"
            except (OSError, ValueError, tarfile.TarError, InterruptedError) as exc:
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
    )):
        sys.exit(1)


if __name__ == "__main__":
    main()
