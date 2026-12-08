"""E3 phased MEVA capacity and E4 workflow soak using the existing Zenbook harness."""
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

DEV = Path(os.environ["TB_HOME"])  # the device workspace: repo, hef, envs, tools, _scripts and lab
REPO = DEV / "repo"
MANIFEST = DEV / "hef" / "hailo-manifest.json"
PYTHON = DEV / "envs" / "tb" / "python.exe"
HELPERS = DEV / "_scripts"
NIGHT = DEV / "lab" / "workflow-soak" / "night_ws.ps1"
CLI = Path(r"C:\Program Files\HailoRT\bin\hailortcli.exe")
MEVA = DEV / "lab" / "meva" / "site-meva.json"
DET_FP = "b6a10a4db3fa936ce5ae848c86cee1c8c245ede24cba901515e89992854f836d"
DRAFT_FP = "67d33c807089aa213de66ce88599f3ba73ad73d10f7720316b149f1f1edb5017"
WORKLOAD_H = 14 * 12
DEADLINE_H = 10
POWERSHELL = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
CLOCK = time.perf_counter


def make_output(path):
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, ValueError):
        return {}


def read_text(path):
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return ""
    return data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig", errors="replace")


def event(output, **data):
    row = {"utc": datetime.now(timezone.utc).isoformat(), **data}
    with (output / "events.ndjson").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    print(json.dumps(row, default=str), flush=True)


def environment():
    env = {key: val for key, val in os.environ.items() if not key.startswith("TRACEBRIEF_")}
    env.update(TB_REPO=str(REPO), PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               TRACEBRIEF_DEVICE_GUARD="on", TRACEBRIEF_FFMPEG=str(DEV / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"),
               TRACEBRIEF_FFPROBE=str(DEV / "tools" / "ffmpeg" / "bin" / "ffprobe.exe"))
    return env


def scan(output):
    try:
        proc = subprocess.run([str(CLI), "scan"], cwd=output, capture_output=True, encoding="utf-8",
                              errors="replace", timeout=10)
        match = re.findall(r"Device:\s*(usb/\S+)", proc.stdout, flags=re.IGNORECASE)
        event(output, kind="scan", found=match, exit=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        return match[0] if proc.returncode == 0 and len(match) == 1 else None
    except subprocess.TimeoutExpired:
        event(output, kind="scan-timeout")
        return None


def require(paths):
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Missing required files: " + ", ".join(missing))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance(output, env, extra):
    sources = [MANIFEST, REPO / "src" / "tracebrief" / "hailo_backend.py",
               REPO / "src" / "tracebrief" / "scan.py", REPO / "src" / "tracebrief" / "device_pipeline.py",
               REPO / "data" / "evaluation" / "stage2" / "device" / "run_phases.py", HELPERS / "run_phases_lab.py",
               Path(__file__).resolve(), *extra]
    require([PYTHON, CLI, env["TRACEBRIEF_FFMPEG"], env["TRACEBRIEF_FFPROBE"], *sources])
    version = subprocess.check_output([str(PYTHON), "-B", "-c", "import hailo_platform; print(hailo_platform.__version__)"],
                                      encoding="utf-8", cwd=output, env=env, timeout=30).strip()
    if version != "5.3.2":
        raise RuntimeError(f"Expected HailoRT 5.3.2, found {version!r}")
    sys.path.insert(0, str(REPO / "src"))
    from tracebrief import hailo_backend
    models = hailo_backend.verify_manifest(MANIFEST, REPO, version, detector="detector")
    if (not models["detector"]["sha256"].startswith("14296717d80d")
            or not models["vlm"]["sha256"].startswith("7b2a8ee15269")):
        raise RuntimeError("The kit manifest did not resolve to the preregistered detector and VLM")
    hashes = {str(path): sha256(path) for path in sources}
    write_json(output / "provenance.json", {"repo": str(REPO), "hailort": version, "models": models, "files": hashes})
    return hashes


def latest_write(folder):
    # The night removes its runtime folder while it finishes; a folder can vanish mid-walk.
    latest = 0
    try:
        for path in folder.rglob("*"):
            try:
                latest = max(latest, path.stat().st_mtime_ns)
            except (FileNotFoundError, NotADirectoryError):
                continue
    except (FileNotFoundError, NotADirectoryError):
        pass
    return latest


def run_child(command, base, output, env, *, monitor_night=False):
    base.mkdir()
    log_path, err_path = base / "console.log", base / "console.err"
    stages = base / "stages.txt"
    flags = {"hang": False, "killed": False, "load_hang": False}
    with log_path.open("wb") as log, err_path.open("wb") as err:
        with subprocess.Popen([str(arg) for arg in command], cwd=base, env=env, stdout=log, stderr=err,
                              creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) as child:
            start = last_activity = CLOCK()
            previous_write = 0
            event(output, kind="started", folder=base, pid=child.pid)
            while True:
                try:
                    child.wait(timeout=2)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if monitor_night:
                    latest = latest_write(base)
                    if latest > previous_write:
                        previous_write = latest
                        last_activity = CLOCK()
                    if CLOCK() - last_activity >= 600 and not flags["hang"]:
                        flags["hang"] = True
                        event(output, kind="hang", folder=base, pid=child.pid)
                    if CLOCK() - last_activity < 1200 and CLOCK() - start < 1800:
                        continue
                    markers = read_text(stages).splitlines()
                    last = markers[-1] if markers else ""
                    if re.search(r" run_phases$", last) and not (base / "runtime" / "scan").is_dir():
                        if not flags["load_hang"]:
                            flags["load_hang"] = True
                            event(output, kind="load-hang-owner-action", folder=base, pid=child.pid)
                        continue
                elif CLOCK() - start < 900:
                    continue
                if not flags["killed"]:
                    flags["killed"] = True
                    event(output, kind="watchdog-stop", folder=base, pid=child.pid)
                    subprocess.run(["taskkill.exe", "/PID", str(child.pid), "/T", "/F"], timeout=30,
                                   check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elapsed = CLOCK() - start
    return {"exit": child.returncode, "seconds": elapsed, "start_tick": start,
            "end_tick": start + elapsed, "folder": str(base), **flags}


def capacity(output, env):
    site = read_json(MEVA)
    if not site or site.get("drafts") != "on-open" or site.get("sample_fps") != 1:
        raise ValueError(f"Expected the recorded 1 FPS on-open MEVA fixture at {MEVA}")
    recorded = read_json(Path(__file__).resolve().parent / "meva_device_result.json")
    expected = [row["path"] for row in recorded["per_file"]]
    watch = (MEVA.parent / site["watch"]).resolve()
    actual = sorted(path.relative_to(watch).as_posix() for path in watch.rglob("*") if path.is_file()
                    and path.suffix.lower() in (".avi", ".mp4", ".mkv", ".mov"))
    if sorted(expected) != actual or len(actual) != 12:
        raise ValueError("The MEVA folder does not contain exactly the twelve recorded video paths")
    provenance(output, env, [MEVA])
    input_hashes = {name: sha256(watch / name) for name in expected}
    write_json(output / "meva-inputs.json", input_hashes)
    runs = []
    for index in range(1, 4):
        base = output / f"meva-{index}"
        if not scan(output):
            event(output, kind="device-not-listed", replay=index)
            break
        result = run_child([PYTHON, HELPERS / "run_phases_lab.py", "night", "--manifest", MANIFEST,
                            "--runtime", base / "runtime", "--out", base, "--site", MEVA], base, output, env)
        summary = read_json(base / "night-summary.json")
        verdicts = summary.get("verdicts", {})
        good = (result["exit"] == 0 and summary.get("exit_code") == 0 and
                summary.get("phases_never_interleaved") is True and summary.get("files") == summary.get("files_done") == 12
                and summary.get("candidates") == verdicts.get("confirmed", 0) + verdicts.get("check-suggested", 0) == 3
                and not verdicts.get("unavailable", 0) and abs(summary.get("footage_s", 0) - 3600.5) <= 1)
        result.update(valid=good, files=summary.get("files"), verdicts=verdicts)
        if good:
            totals = summary["phase_totals"]
            detection = totals["detection"]["seconds"]
            visual = totals["visual_check"]["seconds"]
            overhead = max(0, result["seconds"] - detection - visual)
            ideal = overhead + max(detection, visual)
            rate = summary["footage_s"] / result["seconds"]
            result.update(camera_hours_per_hour=rate, projected_hours=WORKLOAD_H / rate,
                          detection_s=detection, visual_s=visual, residual_s=overhead, ideal_s=ideal,
                          ideal_camera_hours_per_hour=summary["footage_s"] / ideal,
                          ideal_projected_hours=WORKLOAD_H * ideal / summary["footage_s"],
                          max_overlap_saving_s=min(detection, visual))
        runs.append(result)
        write_json(output / "result.json", {"runs": runs, "outcome": "incomplete"})
        if (output / "STOP").exists():
            break
        time.sleep(8)
    unchanged = all(sha256(watch / name) == digest for name, digest in input_hashes.items())
    valid = len(runs) == 3 and all(r["valid"] for r in runs) and unchanged
    pooled = sum(read_json(Path(r["folder"]) / "night-summary.json")["footage_s"] for r in runs) / sum(
        r["seconds"] for r in runs) if valid else None
    passed = bool(valid and pooled >= WORKLOAD_H / DEADLINE_H)
    write_json(output / "result.json", {"runs": runs, "pooled_camera_hours_per_hour": pooled,
                                       "projected_hours": WORKLOAD_H / pooled if pooled else None,
                                       "inputs_unchanged": unchanged,
                                       "outcome": ("pass" if passed else "miss") if valid else "incomplete"})
    return int(not passed)


def night_attempt(base, output, env, before):
    result = run_child([*POWERSHELL, NIGHT, "-Base", base, "-Repo", REPO, "-Manifest", MANIFEST],
                       base, output, env, monitor_night=True)
    out = base / "out"
    totals = read_json(out / "verify.json").get("totals", {})
    summary = read_json(out / "night-summary.json")
    details = read_json(out / "files-detail.json")
    jobs = details.get("files")
    result.update(device_before=before, totals=totals, analysis_seconds=summary.get("wall_s"),
                  det_fp=details.get("detection_fingerprint"), draft_fp=details.get("draft_fingerprint"),
                  files_done=summary.get("files_done"), candidates=summary.get("candidates"),
                  jobs=len(jobs) if isinstance(jobs, list) else None)
    result["ok"] = (result["exit"] == 0 and not result["hang"] and not result["killed"]
                    and summary.get("exit_code") == 0 and summary.get("phases_never_interleaved") is True
                    and summary.get("files") == 9 and result["files_done"] == result["jobs"] == 8
                    and result["candidates"] == 9 and totals.get("events") == totals.get("records") == totals.get("verified_ok") == 8
                    and totals.get("layer_problems") == 0 and result["det_fp"] == DET_FP and result["draft_fp"] == DRAFT_FP)
    text = "\n".join(read_text(path) for path in [base / "console.err", base / "console.log", out / "hailort.log"])
    reset = any(phrase in text for phrase in ("HAILO_COMMUNICATION_CLOSED", "LIBUSB_ERROR_IO",
                                             "Failed to acquire KV-Cache", "KV-Cache is already in use"))
    result["retry_eligible"] = (result["exit"] == 4 and result["jobs"] == 0 and not result["hang"] and not result["killed"]
                                and "Loading the UGen300 models failed" in text and reset)
    time.sleep(8)
    result["device_after"] = scan(output)
    if not result["device_after"]:
        result["ok"] = False
    write_json(base / "attempt.json", result)
    event(output, kind="attempt", **result)
    return result


def after_reset(output, present):
    deadline = CLOCK() + 60
    while not present and CLOCK() < deadline and not (output / "STOP").exists():
        time.sleep(5)
        present = scan(output)
    if present and not (output / "STOP").exists():
        time.sleep(20)
        confirmed = scan(output)
        if confirmed == present:
            return confirmed
    return None


def soak(output, env, smoke):
    fixture = REPO / "data" / "samples"
    extra = [NIGHT, REPO / "scripts" / "make_demo_site.py", HELPERS / "verify_events_lab.py", HELPERS / "extract_night.py",
             NIGHT.parent / "soak_extra.py", fixture / "manifest.json",
             *(fixture / f"warehouse-{index}.mp4" for index in (1, 2, 3))]
    hashes = provenance(output, env, extra)
    rows, consecutive_failed, reason = [], 0, "scheduled end"
    initial = CLOCK()
    while True:
        if (output / "STOP").exists():
            reason = "operator stop"
            break
        if rows and (smoke or rows[-1]["first"]["end_tick"] - rows[0]["first"]["start_tick"] >= 43200):
            break
        if CLOCK() - initial > 12.75 * 3600:
            reason = "outer time budget exceeded"
            break
        if shutil.disk_usage(DEV).free < 30 * (1 << 30):
            reason = "free space below the historical 30 GiB floor"
            break
        before = scan(output)
        if not before:
            reason = "device absent before a night"
            break
        number = len(rows) + 1
        first = night_attempt(output / f"n{number:03d}-first", output, env, before)
        row = {"night": number, "first": first, "retry": None, "raw_ok": first["ok"],
               "policy_ok": first["ok"], "retry_added_s": None}
        if first["retry_eligible"] and not (output / "STOP").exists() and not smoke:
            retry_before = after_reset(output, first["device_after"])
            if retry_before and not (output / "STOP").exists():
                retry = night_attempt(output / f"n{number:03d}-retry", output, env, retry_before)
                row.update(retry=retry, policy_ok=retry["ok"], retry_added_s=retry["end_tick"] - first["end_tick"])
        rows.append(row)
        event(output, kind="logical-night", **row)
        consecutive_failed = 0 if row["policy_ok"] else consecutive_failed + 1
        final_attempt = row["retry"] or first
        if not final_attempt["device_after"] or first["load_hang"] or final_attempt["load_hang"]:
            reason = "device unavailable or model load hung"
            break
        if consecutive_failed >= 2:
            reason = "two consecutive unsuccessful logical nights"
            break
    span = rows[-1]["first"]["end_tick"] - rows[0]["first"]["start_tick"] if rows else 0
    retries = [row for row in rows if row["retry"] is not None]
    unchanged = all(sha256(Path(name)) == expected for name, expected in hashes.items())
    complete = bool(rows and reason == "scheduled end" and unchanged and (smoke or span >= 43200))
    clean = all(not attempt["hang"] and not attempt["killed"]
                for row in rows for attempt in (row["first"], row["retry"]) if attempt)
    raw_passes = sum(row["raw_ok"] for row in rows)
    policy_passes = sum(row["policy_ok"] for row in rows)
    raw_pass = complete and clean and raw_passes == len(rows)
    policy_pass = complete and clean and policy_passes == len(rows)
    write_json(output / "result.json", {
        "mode": "soak-smoke" if smoke else "soak", "first_attempt_span_h": span / 3600, "logical_nights": len(rows),
        "smoke_pass": raw_pass if smoke else None,
        "raw_successes": raw_passes, "raw_failures": len(rows) - raw_passes, "raw_pass": raw_pass if not smoke else None,
        "policy_successes": policy_passes, "policy_failures": len(rows) - policy_passes,
        "policy_pass": policy_pass if not smoke else None,
        "eligible": sum(row["first"]["retry_eligible"] for row in rows), "retried": len(retries),
        "recovered": sum(row["policy_ok"] for row in retries), "recorded_inputs_unchanged": unchanged, "reason": reason,
        "retry_observed_recovery": any(row["policy_ok"] for row in retries),
        "retry_added_seconds": [row["retry_added_s"] for row in retries],
    })
    return int(not raw_pass)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("capacity", "soak-smoke", "soak"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("The device workflows run on the Windows Zenbook")
    output = make_output(args.output)
    env = environment()
    # Keep this process's system-awake request active without altering the power plan.
    if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
        raise RuntimeError("Could not request that Windows stay awake")
    try:
        if args.experiment == "capacity":
            return capacity(output, env)
        return soak(output, env, smoke=args.experiment == "soak-smoke")
    except Exception as exc:
        event(output, kind="experiment-error", error=repr(exc))
        partial = read_json(output / "result.json")
        write_json(output / "result.json", {**partial, "outcome": "incomplete", "error": repr(exc)})
        return 2
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    sys.exit(main())
