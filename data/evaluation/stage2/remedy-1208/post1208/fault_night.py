"""E8. Supervise the existing soak night and terminate only its owned analysis worker."""
from collections import Counter
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

from run2 import (CLOCK, HELPERS, KIT, MANIFEST, NIGHT, PS, REPO, command, device_backend,
                  digest, identity, now, read_json, scan, write_json)

SEED = 20261208
DETECTION_FP = "b6a10a4db3fa936ce5ae848c86cee1c8c245ede24cba901515e89992854f836d"
DRAFT_FP = "67d33c807089aa213de66ce88599f3ba73ad73d10f7720316b149f1f1edb5017"
WORKER_LINE = r'& $py "$S\run_phases_lab.py" night --manifest $Manifest --runtime $runtime --out $out --site "$demo\site.json"'
CLEANUP_LINE = 'if ($vcode -eq 0 -and $ecode -eq 0 -and $xcode -eq 0) {'
INJECTED_EXIT = 0x48120005


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def stable_candidates(details):
    return sorted((f["file"], c["id"], c["start"], c["end"], c["peak"])
                  for f in details["files"] for c in f["candidates"])


def candidate_delta(expected, observed):
    baseline, replay = Counter(map(tuple, expected)), Counter(map(tuple, observed))
    return {"lost_candidates": sum((baseline - replay).values()),
            "extra_candidates": sum((replay - baseline).values()),
            "duplicated_candidates": sum(max(0, count - max(1, baseline[key])) for key, count in replay.items())}


def read_status(folder):
    detail_path = folder / "out" / "files-detail.json"
    verify_path = folder / "out" / "verify.json"
    summary_path = folder / "out" / "night-summary.json"
    if not all(p.is_file() for p in (detail_path, verify_path, summary_path)):
        return {"complete_artifacts": False}
    detail, verify, summary = map(read_json, (detail_path, verify_path, summary_path))
    files = {f["job"]: f["file"] for f in detail["files"]}
    candidates = stable_candidates(detail)
    events = sorted([(f["file"], f["incidents"]) for f in detail["files"]], key=lambda r: r[0])
    records = sorted([(files[r["job"]], {k: v for k, v in r.items() if k not in {"job", "source"}})
                      for r in verify["records"]
                      if r.get("ok") is True and r.get("video_checked") is True], key=lambda r: r[0])
    totals = verify["totals"]
    return {
        "complete_artifacts": True, "jobs": len(files), "files": summary.get("files"),
        "files_done": summary.get("files_done"), "totals": totals,
        "analysis_wall_s": summary.get("wall_s"), "analysis_exit": summary.get("exit_code"),
        "phases_never_interleaved": summary.get("phases_never_interleaved"),
        "detection_fingerprint": detail["detection_fingerprint"], "draft_fingerprint": detail["draft_fingerprint"],
        "candidate_keys": candidates, "candidate_fingerprint": fingerprint(candidates),
        "event_fingerprint": fingerprint(events), "verified_record_fingerprint": fingerprint(records),
        "verified_record_sources": [r[0] for r in records],
        "summary_candidate_count": summary.get("candidates"),
    }


def completed(row):
    return (row["exit"] == row.get("analysis_exit") == 0
            and row.get("files") == 9 and row.get("files_done") == row.get("jobs") == 8)


def valid(row):
    totals = row.get("totals", {})
    return (completed(row) and row.get("phases_never_interleaved") is True
            and row.get("summary_candidate_count") == totals.get("candidates") == len(row["candidate_keys"]) == 9
            and totals.get("events") == totals.get("records") == totals.get("verified_ok") == 8
            and len(set(row["verified_record_sources"])) == 8 and totals.get("layer_problems") == 0
            and row.get("detection_fingerprint") == DETECTION_FP and row.get("draft_fingerprint") == DRAFT_FP)


def instrument(text, worker_script):
    if text.count(WORKER_LINE) != 1 or text.count(CLEANUP_LINE) != 1:
        raise RuntimeError("The installed soak harness differs at the analysis or cleanup line")
    literal = str(worker_script).replace("'", "''")
    call = (f'& $py -B \'{literal}\' --inject "$Base\\injection.json" '
            f'"$env:TB_E8_DELAY_S" "$runtime" "$S\\run_phases_lab.py" night '
            '--manifest $Manifest --runtime $runtime --out $out --site "$demo\\site.json"')
    return text.replace(WORKER_LINE, call).replace(CLEANUP_LINE, CLEANUP_LINE.replace("if (", "if ($code -eq 0 -and "))


def inject(marker, delay, runtime, args):
    terminate = ctypes.WinDLL("kernel32", use_last_error=True).TerminateProcess
    terminate.argtypes = [wintypes.HANDLE, wintypes.UINT]
    terminate.restype = wintypes.BOOL
    with subprocess.Popen([sys.executable, *args]) as child:
        started = CLOCK()
        row = {"analysis_pid": child.pid, "injector_pid": os.getpid(),
               "started_utc": now(), "planned_worker_elapsed_s": delay, "killed": False}
        write_json(marker, row)
        try:
            child.wait(timeout=max(0, delay - (CLOCK() - started)))
        except subprocess.TimeoutExpired:
            try:
                row["job_files_at_injection"] = sum(1 for _ in (runtime / "jobs").glob("*/job.json"))
            except OSError as exc:
                row["job_files_at_injection_error"] = repr(exc)
            row["attempt_utc"] = now()
            row["injection_tick"] = CLOCK()
            row["actual_worker_elapsed_s"] = round(row["injection_tick"] - started, 3)
            # Use the handle already owned by Popen, so a recycled PID cannot be targeted.
            if terminate(wintypes.HANDLE(int(child._handle)), INJECTED_EXIT):
                try:
                    row["killed"] = child.wait(timeout=15) == INJECTED_EXIT
                except subprocess.TimeoutExpired:
                    # Record it and keep waiting below, so the night never runs on past a live worker.
                    row["termination_error"] = "worker still running 15 s after TerminateProcess"
            else:
                row["termination_error"] = ctypes.get_last_error()
            write_json(marker, row)
        row["worker_exit"] = child.wait()
        row["killed"] = row["killed"] and row["worker_exit"] == INJECTED_EXIT
        try:
            row["job_files_after_exit"] = sum(1 for _ in (runtime / "jobs").glob("*/job.json"))
        except OSError as exc:
            row["job_files_after_exit_error"] = repr(exc)
        write_json(marker, row)
    return 137 if row["killed"] else 72


def attempt(folder, wrapper, env, before=None):
    folder.mkdir()
    before = before or scan(folder, "before", required=False)
    if before is None:
        return {"exit": None, "end_tick": CLOCK(), "device_before": None, "error": "No USB device before night"}
    try:
        execution = command([*PS, wrapper, "-Base", folder, "-Repo", REPO, "-Manifest", MANIFEST],
                            folder, "night", env, 1200, progress=("stages.txt", "night.log", "out/hailort.log"))
    except subprocess.TimeoutExpired as exc:
        execution = {"exit": None, "end_tick": CLOCK(), "error": repr(exc)}
    try:
        artifacts = read_status(folder)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        artifacts = {"complete_artifacts": False, "artifact_error": repr(exc)}
    return {**execution, **artifacts, "device_before": before}


def wait_for_device(folder):
    time.sleep(8)
    deadline = CLOCK() + 60
    counter = 0
    while (remaining := deadline - CLOCK()) > 0:
        counter += 1
        address = scan(folder, f"settle-{counter:02}", required=False, timeout=min(15, remaining))
        if address:
            return address
        time.sleep(max(0, min(5, deadline - CLOCK())))
    return None


def preflight(output):
    _, hb = device_backend()
    _, hardware, _ = identity(hb)
    models = hb.verify_manifest(MANIFEST, REPO, "5.3.2", detector="detector")
    if (not models["detector"]["sha256"].startswith("14296717d80d")
            or not models["vlm"]["sha256"].startswith("7b2a8ee15269")):
        raise RuntimeError("HEFs differ from the soak fixture")
    write_json(output / "preflight.json", {"identity": hardware, "models": models})


def run(output, result, env):
    sources = [NIGHT, MANIFEST, NIGHT.parent / "soak_extra.py", REPO / "scripts" / "make_demo_site.py",
               REPO / "data" / "evaluation" / "stage2" / "device" / "run_phases.py",
               *(HELPERS / file for file in ("run_phases_lab.py", "verify_events_lab.py", "extract_night.py")),
               *(REPO / "src" / "tracebrief" / file for file in ("hailo_backend.py", "device_pipeline.py", "scan.py")),
               *(REPO / "data" / "samples" / file for file in
                 ("manifest.json", "warehouse-1.mp4", "warehouse-2.mp4", "warehouse-3.mp4"))]
    result["harness_files"] = {str(path): digest(path) for path in sources}
    checked = command([sys.executable, "-B", KIT / "fault_night.py", "--preflight", output],
                      output, "preflight", env, 600)
    if checked["exit"] != 0:
        raise RuntimeError("E8 device or HEF preflight failed. See preflight.err.")
    result.update(read_json(output / "preflight.json"))
    copy = output / "night_injected.ps1"
    copy.write_text(instrument(NIGHT.read_text(encoding="utf-8-sig"), KIT / "fault_night.py"), encoding="utf-8-sig")
    clean = result["clean"] = attempt(output / "clean", NIGHT, env)
    if not valid(clean):
        raise RuntimeError("Clean night differs from the historical fingerprints or completion criteria")
    clean["device_after"] = wait_for_device(output / "clean")
    if not clean["device_after"]:
        raise RuntimeError("Device disappeared after the clean night")
    log = (output / "clean" / "night.log").read_bytes()
    decoded = log.decode("utf-16" if log.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig", errors="replace")
    match = re.search(r"run_phases exit 0 in ([0-9]+(?:[.,][0-9]+)?) s", decoded)
    if not match:
        raise RuntimeError("Clean harness did not report the analysis worker elapsed time")
    worker_s = float(match[1].replace(",", "."))
    rng = random.Random(SEED)
    bands = [(0.10, 0.19), (0.25, 0.34), (0.40, 0.49), (0.55, 0.64), (0.70, 0.79)]
    delays = [worker_s * rng.uniform(lo, hi) for lo, hi in bands]
    result.update(seed=SEED, clean_worker_s=worker_s, planned_delay_s=delays, trials=[],
                  successful_kills=0, completed_replays=0, passing_trials=0)
    before = clean["device_after"]
    for number, delay in enumerate(delays, start=1):
        trial = {"number": number, "planned_worker_elapsed_s": delay}
        result["trials"].append(trial)
        interrupted = output / f"trial-{number:02}-interrupted"
        start = CLOCK()
        try:
            trial["interrupted"] = attempt(interrupted, copy, {**env, "TB_E8_DELAY_S": str(delay)}, before)
            try:
                trial["injection"] = read_json(interrupted / "injection.json")
            except (OSError, ValueError) as exc:
                trial.update(injection=None, injection_error=repr(exc))
            injection = trial["injection"]
            killed = (isinstance(injection, dict) and injection.get("killed") is True
                      and injection.get("worker_exit") == INJECTED_EXIT)
            result["successful_kills"] += killed
            trial["after_interruption"] = wait_for_device(interrupted)
            if not trial["after_interruption"]:
                raise RuntimeError(f"Device disappeared after interrupted trial {number}")
            recovered = output / f"trial-{number:02}-replay"
            trial["replay"] = replay = attempt(recovered, NIGHT, env, trial["after_interruption"])
            elapsed = replay["end_tick"] - start
            trial["end_to_end_observed_s"] = round(elapsed, 3)
            replay_completed = completed(replay)
            result["completed_replays"] += replay_completed
            trial["time_to_completed_night_s"] = round(elapsed, 3) if replay_completed else None
            if killed and replay_completed:
                trial["kill_to_completed_night_s"] = round(replay["end_tick"] - injection["injection_tick"], 3)
            for kind in ("candidate", "event", "verified_record"):
                trial[kind + "_matches_clean"] = replay.get(kind + "_fingerprint") == clean[kind + "_fingerprint"]
            if "candidate_keys" in replay:
                trial.update(candidate_delta(clean["candidate_keys"], replay["candidate_keys"]))
            trial["pass"] = (killed and valid(replay) and elapsed <= 900
                             and all(trial[k + "_matches_clean"] for k in ("candidate", "event", "verified_record"))
                             and all(trial[k] == 0 for k in ("lost_candidates", "extra_candidates", "duplicated_candidates")))
            result["passing_trials"] += trial["pass"]
            if number != len(delays):
                before = trial["after_replay"] = wait_for_device(recovered)
                if not before:
                    raise RuntimeError(f"Device disappeared after replay {number}")
        finally:
            trial.setdefault("pass", False)
            trial.setdefault("end_to_end_observed_s", round(CLOCK() - start, 3))
            write_json(output / "result.json", result)
    unchanged = all(digest(Path(path)) == wanted for path, wanted in result["harness_files"].items())
    result["harness_unchanged"] = unchanged
    if not unchanged:
        raise RuntimeError("The installed harness or fixture changed during E8")
    result["target_met"] = result["passing_trials"] == 5


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--preflight":
        preflight(Path(sys.argv[2]))
        raise SystemExit(0)
    if len(sys.argv) < 6 or sys.argv[1] != "--inject":
        raise SystemExit("Use run2.ps1 -Mode E8 for the experiment")
    raise SystemExit(inject(Path(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4]), sys.argv[5:]))
