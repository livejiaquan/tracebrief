"""Serial, post-soak experiment controller for the Windows Zenbook."""
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

DEV = Path(os.environ["TB_HOME"])  # the device workspace: repo, hef, envs, _scripts, lab, remedy-1208
ROOT = DEV / "remedy-1208"
REPO = DEV / "repo"
MANIFEST = DEV / "hef" / "hailo-manifest.json"
HELPERS = DEV / "_scripts"
NIGHT = DEV / "lab" / "workflow-soak" / "night_ws.ps1"
CLI = Path(r"C:\Program Files\HailoRT\bin\hailortcli.exe")
KIT = Path(__file__).resolve().parent
PS = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
CLOCK = time.perf_counter


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    for attempt in range(20):
        try:
            temp.replace(path)
            break
        except PermissionError:
            # A Windows status reader can briefly hold result.json open without delete sharing.
            if attempt == 19:
                raise
            time.sleep(0.1)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        lines = (line.lstrip("\ufeff") for line in stream)
        return [json.loads(line) for line in lines if line.strip()]


def append_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    stream.flush()


def environment():
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRACEBRIEF_")}
    env.update(TB_REPO=str(REPO), PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONIOENCODING="utf-8:backslashreplace",
               TRACEBRIEF_DEVICE_GUARD="on", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TRACEBRIEF_FFMPEG=str(DEV / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"),
               TRACEBRIEF_FFPROBE=str(DEV / "tools" / "ffmpeg" / "bin" / "ffprobe.exe"))
    return env


def scan(folder, name, required=True, timeout=15):
    log = folder / f"{name}.scan.log"
    try:
        result = subprocess.run([str(CLI), "scan"], cwd=folder, capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.write_text(repr(exc) + "\n", encoding="utf-8")
        if required:
            raise RuntimeError(f"hailortcli scan failed. See {log}") from exc
        return None
    stdout = result.stdout.decode("utf-8", errors="replace")
    stderr = result.stderr.decode("utf-8", errors="replace")
    log.write_text(f"exit={result.returncode}\n{stdout}\n{stderr}", encoding="utf-8")
    ids = re.findall(r"Device:\s*(\S+)", stdout, re.I)
    if result.returncode == 0 and len(ids) == 1 and ids[0].lower().startswith("usb/"):
        return ids[0]
    if required:
        raise RuntimeError(f"Expected exactly one USB device. See {log}")
    return None


def soak_evidence():
    specified = os.environ.get("TB_SOAK_TAG")
    if specified and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,50}", specified):
        raise ValueError("Invalid TB_SOAK_TAG")
    runs = ROOT / "runs"
    complete = []
    folders = [runs / specified] if specified else runs.iterdir()
    for folder in folders:
        path = folder / "result.json"
        try:
            with path.open("rb") as stream:
                raw = stream.read()
                modified = os.fstat(stream.fileno()).st_mtime_ns
            row = json.loads(raw.decode("utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(row, dict):
            continue
        span, nights = row.get("first_attempt_span_h"), row.get("logical_nights")
        if (row.get("mode") == "soak" and row.get("reason") == "scheduled end"
                and type(span) in (int, float) and 12 <= span < float("inf")
                and type(nights) is int and nights > 0):
            evidence = {"file": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "result": row}
            complete.append((modified, str(path), evidence))
    if not complete:
        raise RuntimeError("No completed 12 h remedy soak result was found. Set TB_SOAK_TAG to the finished soak's tag.")
    return max(complete, key=lambda entry: entry[:2])[2]


def progress_mark(paths, handles=()):
    """Size and write time of each progress file, read through an open handle, plus the child's own log sizes.

    A Windows directory entry, and so a plain stat(), can lag behind a file that another process keeps open and
    appends to (answers.jsonl, device.jsonl). A handle reports the current size. A file that is missing, is being
    replaced or has just been deleted reads as None; nothing here raises.
    """
    marks = []
    for path in paths:
        try:
            with open(path, "rb") as stream:
                info = os.fstat(stream.fileno())
            marks.append((info.st_size, info.st_mtime_ns))
        except OSError:
            marks.append(None)
    for handle in handles:
        try:
            marks.append(os.fstat(handle.fileno()).st_size)
        except (OSError, ValueError):
            marks.append(None)
    return tuple(marks)


def command(args, folder, name, env, timeout, *, progress=None):
    """Wait for an owned child, allowing a long run while its output advances."""
    print(f"{now()} starting {name} in {folder}", flush=True)
    start = CLOCK()
    with (folder / f"{name}.log").open("wb") as log, (folder / f"{name}.err").open("wb") as err:
        proc = subprocess.Popen([str(x) for x in args], cwd=folder, env=env, stdout=log, stderr=err,
                                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            if progress is None:
                code = proc.wait(timeout=timeout)
            else:
                paths = [folder / item for item in progress]
                last_mark, last_progress = progress_mark(paths, (log, err)), start
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=min(5, timeout))
                    except subprocess.TimeoutExpired:
                        pass
                    current = progress_mark(paths, (log, err))
                    if current != last_mark:
                        last_mark, last_progress = current, CLOCK()
                    if proc.poll() is None and CLOCK() - last_progress >= timeout:
                        raise subprocess.TimeoutExpired(args, timeout)
                code = proc.returncode
        except (Exception, KeyboardInterrupt):
            if proc.poll() is None:
                try:
                    killed = subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"],
                                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20)
                    if killed.returncode and proc.poll() is None:
                        raise RuntimeError(f"taskkill could not stop {name} process tree: {killed.stdout!r}")
                    proc.wait(timeout=15)
                except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=15)
                    raise RuntimeError(f"Could not confirm cleanup of {name} process tree") from exc
            raise
    end = CLOCK()
    seconds = round(end - start, 3)
    print(f"{now()} finished {name}: exit={code}, {seconds:.1f}s", flush=True)
    return {"pid": proc.pid, "exit": code, "seconds": seconds, "end_tick": end}


def device_backend():
    sys.path.insert(0, str(REPO / "src"))
    from tracebrief import device_guard, hailo_backend
    return device_guard, hailo_backend


def identity(hb):
    hailo = hb.hailort()
    record = hb.identify(hailo)
    devices = record["devices"]
    if (record["hailort_version"] != "5.3.2" or len(devices) != 1
            or not devices[0]["id"].startswith("usb/") or devices[0].get("architecture") != "HAILO10H"
            or not devices[0].get("firmware", "").startswith("5.3.2")):
        raise RuntimeError(f"Expected one Hailo-10H USB with runtime and firmware 5.3.2. Found {record}")
    manifest = hb.read_manifest(MANIFEST)
    if manifest.get("hailort") and not hb.release_matches(record["hailort_version"], manifest["hailort"]):
        raise RuntimeError("Installed runtime differs from the HEF manifest")
    return hailo, record, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("E5", "E8", "E10", "E12"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    result = {"mode": args.mode, "started_utc": now(), "status": "running",
              "setup": os.environ.get("TB_RUN_SETUP")}
    awake = False
    code = 2
    try:
        write_json(output / "result.json", result)
        result["soak"] = soak_evidence()
        result["kit_files"] = {path.name: digest(path) for path in sorted(KIT.iterdir())
                               if path.is_file() and path.suffix in {".py", ".ps1", ".md"}}
        awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
        if not awake:
            raise RuntimeError("Could not request that Windows stay awake")
        result["scan_before"] = scan(output, "before")
        env = environment()
        if args.mode == "E8":
            from fault_night import run
            run(output, result, env)
        else:
            if args.mode == "E12":
                script, progress = "voice_trials.py", ("device.jsonl", "cpu.jsonl", "edits.jsonl", "cpu-model.json")
            else:
                script, progress = "look_trials.py", ("settings.json", "answers.jsonl")
            child = command([sys.executable, "-B", KIT / script, args.mode, output], output, "experiment", env,
                            1800 if args.mode == "E12" else 900, progress=progress)
            result["worker"] = child
            if child["exit"] != 0:
                raise RuntimeError(f"Experiment worker exited {child['exit']}. See experiment.err and retained rows.")
            result["measurement"] = read_json(output / "measurement.json")
            result["target_met"] = result["measurement"]["target_met"]
        result["status"] = "passed" if result["target_met"] else "target_missed"
        code = int(not result["target_met"])
    except (Exception, KeyboardInterrupt) as exc:
        result.update(error=repr(exc), status="incomplete" if "scan_before" in result else "blocked")
        traceback.print_exc()
    finally:
        try:
            if "scan_before" in result:
                time.sleep(8)
                result["scan_after"] = scan(output, "after", required=False)
        except (OSError, KeyboardInterrupt) as exc:
            result["scan_after_error"] = repr(exc)
        finally:
            if awake:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            result["finished_utc"] = now()
            write_json(output / "result.json", result)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
