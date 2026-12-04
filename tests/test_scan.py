"""Overnight scan: the persistent queue, one review job per NVR file, the morning list and drafts on first open.

The queue tests use a stand-in for processing; the job tests stand in for the detection worker the
way the single-clip tests do, and run the visual check and draft steps of the server.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import threading
import time

import pytest

from conftest import make_video, needs_ffmpeg
from tracebrief import sampling, scan, server, site_config, workers
from tracebrief.hailo_backend import DeviceError

ROOT = Path(__file__).resolve().parents[1]
REAL_PROBE = sampling.probe
CAMERAS = {"CAM01": {"name": "Dock 1 east", "zone": "Loading dock"}, "CAM02": {"name": "Aisle 3", "zone": "Racking"}}


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


def make_site(tmp_path, **overrides):
    (tmp_path / "nvr").mkdir(exist_ok=True)
    path = tmp_path / "site.json"
    path.write_text(json.dumps({"id": "test-site", "watch": "nvr", "utc_offset": "+08:00", "cameras": CAMERAS,
                                "window": {"start": "18:00", "end": "07:00"}, "stable_seconds": 30, "poll_seconds": 5,
                                **overrides}), encoding="utf-8"); return site_config.load(path)


def record(path, data=b"recording"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "RUNTIME", tmp_path / "runtime")
    monkeypatch.delenv("TRACEBRIEF_BACKEND", raising=False)
    monkeypatch.delenv("TRACEBRIEF_VLM_MODEL", raising=False)
    monkeypatch.delenv("TRACEBRIEF_LLM_MODEL", raising=False)
    monkeypatch.setattr(sampling, "probe", lambda path: {"duration": 600.0, "creation_time": None, "codec": "h264"})
    return tmp_path / "runtime"


def stand_in(log, fail=None):
    def process(job_id, row, site):
        log.append((row["path"], job_id))
        if fail and fail(row):
            raise fail(row)
        return {"candidates": 2, "footage_s": 600.0, "processing_s": 30.0, "stats": {"sampling": {"mode": "keyframes", "hwaccel": None}}}
    return process


def phase_stand_ins(log, fail=None, drafts=True):
    """Stand-ins for scan.DEVICE_PHASES: each logs (phase, file, job) and names the file's next phase."""
    following = {"detection": "visual_check", "visual_check": "draft" if drafts else "done", "draft": "done"}

    def step(phase):
        def run(job_id, row, site):
            log.append((phase, row["path"], job_id))
            if fail and fail(phase, row):
                raise fail(phase, row)
            if following[phase] != "done":
                return {"phase": following[phase], "candidates": 2}
            return {"phase": "done", "candidates": 2, "footage_s": 600.0, "processing_s": 30.0,
                    "stats": {"phases": {"detection": {"seconds": 4.0, "candidates": 2}, "visual_check": {"seconds": 26.0, "candidates": 2}}}}
        return run
    return {phase: step(phase) for phase in following}


# The queue

def test_overlapping_ignore_saves_keep_the_latest_site_in_memory(tmp_path, runtime, monkeypatch):
    scanner = scan.Scanner(make_site(tmp_path), runtime)
    zone = {"label": "Keep clear", "scope": "forklift", "points": [[0, 0], [10, 0], [10, 10]], "image_size": [64, 48]}
    first_unlocked, second_saved = threading.Event(), threading.Event()
    lock = site_config.WRITE_LOCK

    class PauseAfterFirstSave:
        depth = 0

        def __enter__(self):
            lock.acquire()
            self.depth += 1

        def __exit__(self, *exc):
            self.depth -= 1
            first_release = self.depth == 0 and not first_unlocked.is_set()
            lock.release()
            if first_release:
                first_unlocked.set()
                assert second_saved.wait(5)

    monkeypatch.setattr(site_config, "WRITE_LOCK", PauseAfterFirstSave())
    scanner.static_cache["previous"] = True
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(scanner.set_ignore, "CAM01", [zone])
        try:
            assert first_unlocked.wait(5)
            pool.submit(scanner.set_ignore, "CAM02", [{**zone, "label": "Second camera"}]).result(timeout=5)
        finally:
            second_saved.set()
        first.result(timeout=5)

    saved = site_config.load(scanner.site["file"])
    assert [saved["cameras"][camera]["ignore"][0]["label"] for camera in ("CAM01", "CAM02")] == ["Keep clear", "Second camera"]
    assert scanner.site["cameras"] == saved["cameras"] and scanner.static_cache == {}


def test_a_file_is_queued_once_it_has_stopped_changing(tmp_path, runtime):
    clock, site = Clock(), make_site(tmp_path)
    scanner = scan.Scanner(site, runtime, process=stand_in([]), clock=clock)
    video = record(tmp_path / "nvr" / "CAM01_20261104_221500.mp4")
    assert scanner.poll() == 0 and scanner.rows()[0]["state"] == "waiting"
    clock.now += 20
    with video.open("ab") as handle:
        handle.write(b" still being exported")
    assert scanner.poll() == 0
    clock.now += 25  # 45 s after it appeared but only 25 s after it last changed
    assert scanner.poll() == 0 and scanner.rows()[0]["state"] == "waiting"
    clock.now += 6
    assert scanner.poll() == 1
    row = scanner.rows()[0]
    assert (row["state"], row["camera"], row["camera_name"], row["start"], row["night"]) == (
        "queued", "CAM01", "Dock 1 east", "2026-11-04T22:15:00+08:00", "2026-11-04")


def test_recordings_outside_the_window_are_skipped_and_unreadable_ones_wait(tmp_path, runtime, monkeypatch):
    clock, site = Clock(), make_site(tmp_path)
    record(tmp_path / "nvr" / "CAM01_20261104_123000.mp4")
    record(tmp_path / "nvr" / "CAM02_20261104_230000.mp4")
    record(tmp_path / "nvr" / "notes.txt")  # not a video
    real = sampling.probe

    def probe(path):
        if "CAM02" in str(path):
            raise ValueError("moov atom not found")
        return real(path)
    monkeypatch.setattr(sampling, "probe", probe)
    scanner = scan.Scanner(site, runtime, process=stand_in([]), clock=clock)
    scanner.poll(); clock.now += 31; scanner.poll()
    rows = {r["path"]: r for r in scanner.rows()}
    assert set(rows) == {"CAM01_20261104_123000.mp4", "CAM02_20261104_230000.mp4"}
    assert rows["CAM01_20261104_123000.mp4"]["state"] == "skipped"
    assert rows["CAM02_20261104_230000.mp4"]["state"] == "waiting" and "not readable yet" in rows["CAM02_20261104_230000.mp4"]["note"]
    for _ in range(scan.UNREADABLE_POLLS):
        scanner.poll()
    assert scanner.rows("path = ?", "CAM02_20261104_230000.mp4")[0]["state"] == "failed"


def queue_three(tmp_path, scanner, clock):
    for name in ("CAM02_20261105_020000.mp4", "CAM01_20261104_221500.mp4", "CAM01_20261104_190000.mp4"):
        record(tmp_path / "nvr" / name)
    scanner.poll(); clock.now += 31; scanner.poll()


def test_files_are_scanned_oldest_first_and_the_queue_survives_a_restart(tmp_path, runtime):
    clock, site, log = Clock(), make_site(tmp_path), []
    first = scan.Scanner(site, runtime, process=stand_in(log), clock=clock)
    queue_three(tmp_path, first, clock)
    assert first.run_once()
    restarted = scan.Scanner(site, runtime, process=stand_in(log), clock=clock)  # a new process, the same database
    assert restarted.run_once() and restarted.run_once() and not restarted.run_once()
    assert [path for path, _ in log] == ["CAM01_20261104_190000.mp4", "CAM01_20261104_221500.mp4", "CAM02_20261105_020000.mp4"]
    done = restarted.rows("state = 'done'")
    assert len(done) == 3 and all(re.fullmatch(r"[a-f0-9]{16}", r["job_id"]) and r["backend"] == "cpu" for r in done)


def test_an_interrupted_file_resumes_first_with_its_own_job(tmp_path, runtime):
    clock, site, log = Clock(), make_site(tmp_path), []
    scanner = scan.Scanner(site, runtime, process=stand_in(log), clock=clock)
    queue_three(tmp_path, scanner, clock)
    row = scanner.rows("path = ?", "CAM02_20261105_020000.mp4")[0]
    scanner.update(row["id"], state="processing", job_id="a" * 16, backend="cpu")  # the process died here
    scan.Scanner(site, runtime, process=stand_in(log), clock=clock).run_once()
    assert log == [("CAM02_20261105_020000.mp4", "a" * 16)]


def test_another_backend_never_continues_a_partial_review(tmp_path, runtime):
    clock, site, log = Clock(), make_site(tmp_path), []
    scanner = scan.Scanner(site, runtime, process=stand_in(log), clock=clock)
    queue_three(tmp_path, scanner, clock)
    row = scanner.rows("path = ?", "CAM02_20261105_020000.mp4")[0]
    scanner.update(row["id"], state="processing", job_id="b" * 16, backend="hailo")
    scanner.run_once()
    path, job_id = log[0]
    row = scanner.rows("path = ?", path)[0]
    assert job_id != "b" * 16 and row["backend"] == "cpu" and "partial hailo review bbbbbbbbbbbbbbbb was set aside" in row["note"]


def test_a_device_fault_pauses_the_scan_and_never_moves_it_to_the_cpu(tmp_path, runtime, monkeypatch):
    monkeypatch.setenv("TRACEBRIEF_BACKEND", "hailo")
    clock, site, log = Clock(), make_site(tmp_path), []
    scanner = scan.Scanner(site, runtime, phases=phase_stand_ins(log, fail=lambda phase, row: DeviceError("UGen300 detection failed")),
                           clock=clock)
    queue_three(tmp_path, scanner, clock)
    assert not scanner.run_once()
    status = scanner.status()
    assert status["state"] == "paused" and "UGen300 detection failed" in status["paused"]["reason"]
    assert status["queue"]["queued"] == 3 and status["queue"]["failed"] == 0  # not the file's fault
    clock.now += 60
    assert not scanner.run_once() and len(log) == 1  # still waiting for the device
    clock.now += scan.DEVICE_RETRY_SECONDS
    scanner.run_once()
    assert len(log) == 2 and all(r["backend"] == "hailo" for r in scanner.rows("job_id IS NOT NULL"))


# The UGen300 scan, in phases across the queue

def test_a_device_scan_detects_every_file_before_any_visual_check_and_drafts_last(tmp_path, runtime, monkeypatch):
    monkeypatch.setenv("TRACEBRIEF_BACKEND", "hailo")
    clock, site, log = Clock(), make_site(tmp_path), []
    scanner = scan.Scanner(site, runtime, process=stand_in([], fail=lambda row: AssertionError("per-file path on the device")),
                           phases=phase_stand_ins(log), clock=clock)
    queue_three(tmp_path, scanner, clock)
    seen = []
    real = scanner.phases["visual_check"]
    scanner.phases["visual_check"] = lambda *args: seen.append(scanner.status()) or real(*args)
    while scanner.run_once():
        pass
    files = ["CAM01_20261104_190000.mp4", "CAM01_20261104_221500.mp4", "CAM02_20261105_020000.mp4"]
    assert [(phase, path) for phase, path, _ in log] == [(phase, path) for phase in server.PHASES for path in files]
    assert len({job for _, _, job in log}) == 3  # one review job per file, kept across its phases
    assert all(r["state"] == "done" and r["phase"] is None and r["backend"] == "hailo" for r in scanner.rows())
    during = seen[0]["schedule"]  # while the first visual check runs
    assert during["mode"] == "phased" and during["phase"] == "visual_check" and during["running"]
    assert during["waiting_files"] == {"detection": 0, "visual_check": 3, "draft": 0} and during["session"]["detection"]["files"] == 3
    assert seen[0]["current"]["phase"] == "visual_check"
    schedule = scanner.status()["schedule"]
    assert schedule["phase"] is None and {name: t["files"] for name, t in schedule["session"].items()} == {
        "detection": 3, "visual_check": 3, "draft": 3}
    assert schedule["scanned"]["visual_check"] == {"files": 3, "seconds": 78.0, "candidates": 6}
    monkeypatch.delenv("TRACEBRIEF_BACKEND")
    assert scanner.status()["schedule"] == {"mode": "per-file"}


def test_a_recording_that_arrives_during_the_visual_checks_is_detected_next(tmp_path, runtime, monkeypatch):
    monkeypatch.setenv("TRACEBRIEF_BACKEND", "hailo")
    clock, site, log = Clock(), make_site(tmp_path, drafts="on-open"), []
    scanner = scan.Scanner(site, runtime, phases=phase_stand_ins(log, drafts=False), clock=clock)
    queue_three(tmp_path, scanner, clock)
    for _ in range(4):  # three detections, then the first visual check
        scanner.run_once()
    record(tmp_path / "nvr" / "CAM02_20261105_030000.mp4")
    scanner.poll(); clock.now += 31
    while scanner.run_once():
        pass
    assert [phase for phase, _, _ in log] == ["detection"] * 3 + ["visual_check", "detection"] + ["visual_check"] * 3
    assert log[4][1] == "CAM02_20261105_030000.mp4"


def test_a_restart_resumes_a_device_scan_at_its_phase_boundary(tmp_path, runtime, monkeypatch):
    monkeypatch.setenv("TRACEBRIEF_BACKEND", "hailo")
    clock, site, log = Clock(), make_site(tmp_path), []
    first = scan.Scanner(site, runtime, phases=phase_stand_ins(log), clock=clock)
    queue_three(tmp_path, first, clock)
    for _ in range(4):  # every file detected, the first one checked; then the process stops
        first.run_once()
    states = {r["path"]: (r["state"], r["phase"]) for r in first.rows()}
    assert states == {"CAM01_20261104_190000.mp4": ("processing", "draft"), "CAM01_20261104_221500.mp4": ("processing", "visual_check"),
                      "CAM02_20261105_020000.mp4": ("processing", "visual_check")}
    jobs = {r["path"]: r["job_id"] for r in first.rows()}
    restarted = scan.Scanner(site, runtime, phases=phase_stand_ins(log), clock=clock)  # a new process, the same queue
    assert restarted.status()["schedule"]["phase"] == "visual_check" and not restarted.status()["schedule"]["running"]
    while restarted.run_once():
        pass
    resumed = [(phase, path) for phase, path, _ in log[4:]]
    assert resumed == [("visual_check", "CAM01_20261104_221500.mp4"), ("visual_check", "CAM02_20261105_020000.mp4"),
                       ("draft", "CAM01_20261104_190000.mp4"), ("draft", "CAM01_20261104_221500.mp4"), ("draft", "CAM02_20261105_020000.mp4")]
    assert all(job == jobs[path] for _, path, job in log)  # each file kept its review job


def test_a_device_fault_in_a_later_phase_keeps_the_file_in_that_phase(tmp_path, runtime, monkeypatch):
    monkeypatch.setenv("TRACEBRIEF_BACKEND", "hailo")
    clock, site, log = Clock(), make_site(tmp_path), []
    fault = lambda phase, row: DeviceError("UGen300 visual check failed") if phase == "visual_check" and len(log) == 4 else None
    scanner = scan.Scanner(site, runtime, phases=phase_stand_ins(log, fail=fault), clock=clock)
    queue_three(tmp_path, scanner, clock)
    for _ in range(4):
        scanner.run_once()
    assert scanner.status()["state"] == "paused"
    row = scanner.rows("path = ?", "CAM01_20261104_190000.mp4")[0]
    assert (row["state"], row["phase"]) == ("processing", "visual_check") and "visual check failed" in row["error"]
    clock.now += scan.DEVICE_RETRY_SECONDS
    scanner.run_once()
    assert log[-1][:2] == ("visual_check", "CAM01_20261104_190000.mp4")


def test_with_several_decode_workers_files_are_detected_side_by_side_before_any_visual_check(tmp_path, runtime, monkeypatch):
    import threading
    monkeypatch.setenv("TRACEBRIEF_BACKEND", "hailo")
    clock, site, log = Clock(), make_site(tmp_path, decode_workers=2), []
    phases = phase_stand_ins(log)
    together, overlap, lock, active = threading.Barrier(2, timeout=10), [], threading.Lock(), set()
    detect = phases["detection"]

    def side_by_side(job_id, row, site):
        with lock:
            active.add(row["path"]); overlap.append(len(active))
        if row["path"] != "CAM02_20261105_020000.mp4":  # the first two meet; the third runs alone once one of them is done
            together.wait()
        try:
            return detect(job_id, row, site)
        finally:
            with lock:
                active.discard(row["path"])
    phases["detection"] = side_by_side
    scanner = scan.Scanner(site, runtime, phases=phases, clock=clock)
    queue_three(tmp_path, scanner, clock)
    assert scanner.run_once()  # the whole detection phase, two files at a time
    assert max(overlap) == 2 and sorted(path for phase, path, _ in log) == sorted(r["path"] for r in scanner.rows())
    assert all((r["state"], r["phase"]) == ("processing", "visual_check") for r in scanner.rows())
    assert scanner.status()["schedule"]["session"]["detection"]["files"] == 3 and scanner.current is None
    while scanner.run_once():
        pass
    files = ["CAM01_20261104_190000.mp4", "CAM01_20261104_221500.mp4", "CAM02_20261105_020000.mp4"]
    assert [(phase, path) for phase, path, _ in log[3:]] == [(phase, path) for phase in server.PHASES[1:] for path in files]
    assert len({job for _, _, job in log}) == 3 and all(r["state"] == "done" for r in scanner.rows())


def test_throughput_uses_the_elapsed_time_when_files_are_scanned_side_by_side(tmp_path, runtime, monkeypatch):
    monkeypatch.setenv("TRACEBRIEF_BACKEND", "hailo")
    clock, site = Clock(), make_site(tmp_path, decode_workers=2)
    together = threading.Barrier(2, timeout=10)

    def detect_without_candidates(job_id, row, site):
        together.wait()
        started = time.perf_counter()
        time.sleep(0.4)
        return {"phase": "done", "candidates": 0, "footage_s": 60.0, "processing_s": time.perf_counter() - started, "stats": {}}
    scanner = scan.Scanner(site, runtime, phases={**phase_stand_ins([]), "detection": detect_without_candidates}, clock=clock)
    for name in ("CAM01_20261104_190000.mp4", "CAM02_20261104_190000.mp4"):
        record(tmp_path / "nvr" / name)
    scanner.poll(); clock.now += 31; scanner.poll()
    assert scanner.run_once()
    session = scanner.status()["session"]
    assert session["files"] == 2 and session["footage_s"] == 120.0 and session["processing_s"] >= 0.8  # summed per file
    assert 0.4 <= session["elapsed_s"] < 0.75  # the two files ran at the same time
    assert session["elapsed_realtime_factor"] == round(120.0 / session["elapsed_s"], 2)
    assert session["realtime_factor"] == round(120.0 / session["processing_s"], 2)


def test_a_device_fault_with_several_decode_workers_pauses_and_starts_no_further_file(tmp_path, runtime, monkeypatch):
    monkeypatch.setenv("TRACEBRIEF_BACKEND", "hailo")
    clock, site, log = Clock(), make_site(tmp_path, decode_workers=2), []
    fault = lambda phase, row: DeviceError("UGen300 detection failed") if row["path"] == "CAM01_20261104_190000.mp4" else None
    scanner = scan.Scanner(site, runtime, phases=phase_stand_ins(log, fail=fault), clock=clock)
    queue_three(tmp_path, scanner, clock)
    scanner.run_once()
    status = scanner.status()
    assert status["state"] == "paused" and "detection failed" in status["paused"]["reason"]
    assert [path for _, path, _ in log] == ["CAM01_20261104_190000.mp4", "CAM01_20261104_221500.mp4"]  # the third waits
    states = {r["path"]: (r["state"], r["phase"]) for r in scanner.rows()}
    assert states == {"CAM01_20261104_190000.mp4": ("queued", "detection"), "CAM01_20261104_221500.mp4": ("processing", "visual_check"),
                      "CAM02_20261105_020000.mp4": ("queued", None)}
    clock.now += scan.DEVICE_RETRY_SECONDS
    log.clear()
    scanner.run_once()
    assert {path for _, path, _ in log} == {"CAM01_20261104_190000.mp4", "CAM02_20261105_020000.mp4"}


def test_a_queue_from_before_the_phased_scan_gains_its_phase_column(tmp_path, runtime):
    site = make_site(tmp_path)
    database = runtime / "scan" / site["id"] / "queue.sqlite3"
    database.parent.mkdir(parents=True)
    with sqlite3.connect(database) as db:
        db.executescript(scan.SCHEMA.replace(", phase TEXT", ""))
        db.execute("INSERT INTO files (path, state) VALUES ('CAM01_20261104_190000.mp4', 'done')")
    scanner = scan.Scanner(site, runtime, process=stand_in([]), clock=Clock())
    assert scanner.rows()[0]["phase"] is None


def test_a_file_that_fails_is_reported_and_the_scan_goes_on(tmp_path, runtime):
    clock, site, log = Clock(), make_site(tmp_path), []
    fail = lambda row: ValueError("corrupt stream") if row["path"].endswith("190000.mp4") else None
    scanner = scan.Scanner(site, runtime, process=stand_in(log, fail=fail), clock=clock)
    queue_three(tmp_path, scanner, clock)
    assert scanner.run_once() and scanner.run_once()
    failed = scanner.rows("state = 'failed'")
    assert failed[0]["error"] == "ValueError: corrupt stream" and failed[0]["attempts"] == 1
    assert scanner.status()["failed"][0]["path"] == "CAM01_20261104_190000.mp4" and len(log) == 2


def test_a_recording_rewritten_after_its_scan_is_scanned_again(tmp_path, runtime):
    clock, site, log = Clock(), make_site(tmp_path), []
    scanner = scan.Scanner(site, runtime, process=stand_in(log), clock=clock)
    video = record(tmp_path / "nvr" / "CAM01_20261104_221500.mp4")
    scanner.poll(); clock.now += 31; scanner.run_once()
    old = scanner.rows()[0]["job_id"]
    video.write_bytes(b"re-exported with more footage")
    scanner.poll()
    row = scanner.rows()[0]
    assert row["state"] == "waiting" and row["job_id"] is None and old in row["note"]
    clock.now += 31; scanner.run_once()
    assert scanner.rows()[0]["state"] == "done" and len(log) == 2


def test_two_scanners_cannot_share_a_site(tmp_path, runtime):
    clock, site = Clock(), make_site(tmp_path)
    scanner = scan.Scanner(site, runtime, process=stand_in([]), clock=clock)
    with scanner.db() as db:
        db.execute("INSERT OR REPLACE INTO owner (id, pid, host, heartbeat) VALUES (1, 1, 'another-box', ?)", (clock.now - 5,))
    with pytest.raises(scan.ScannerBusy, match="already scanning"):
        scanner.poll()
    clock.now += 3 * site["poll_seconds"] + 1  # that process stopped sending heartbeats
    scanner.poll()


def test_simultaneous_claims_allow_only_one_scanner(tmp_path, runtime, monkeypatch):
    site = make_site(tmp_path)
    scanners = [scan.Scanner(site, runtime, clock=Clock()) for _ in range(2)]
    reads = threading.Barrier(2)
    connect = sqlite3.connect

    class ClaimConnection(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            cursor = super().execute(sql, parameters)
            if sql.startswith("SELECT") and not self.in_transaction:
                # Let both scanners read the owner before either can write.
                reads.wait(timeout=5)
            return cursor

    monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: connect(*args, **kwargs, factory=ClaimConnection))
    monkeypatch.setattr(scan.socket, "gethostname", lambda: threading.current_thread().name)

    def claim(scanner):
        try:
            scanner.claim()
        except scan.ScannerBusy:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(claim, scanners)) == [False, True]


def test_status_reports_queue_current_file_throughput_backend_and_device(tmp_path, runtime):
    clock, site, seen = Clock(), make_site(tmp_path), {}
    scanner = scan.Scanner(site, runtime, clock=clock, device_state=lambda: {"backend": "cpu", "workers": {}})

    def process(job_id, row, site):
        seen.update(scanner.status())
        return {"candidates": 1, "footage_s": 600.0, "processing_s": 40.0, "stats": {"sampling": {"mode": "all"}}}
    scanner.process = process
    queue_three(tmp_path, scanner, clock)
    scanner.run_once()
    assert seen["state"] == "scanning" and seen["current"]["file"] == "CAM01_20261104_190000.mp4"
    status = scanner.status()
    assert status["queue"] == {"waiting": 0, "queued": 2, "processing": 0, "done": 1, "failed": 0, "skipped": 0, "missing": 0}
    assert status["session"]["realtime_factor"] == 15.0 and status["backend"] == "cpu" and status["device"]["backend"] == "cpu"
    assert status["scanned"] == {"files": 1, "footage_s": 600.0, "processing_s": 40.0, "candidates": 1, "realtime_factor": 15.0}
    restarted = scan.Scanner(site, runtime, clock=clock)  # a new session: the totals of every scanned file remain
    assert restarted.status()["session"]["files"] == 0 and restarted.status()["scanned"]["files"] == 1
    assert status["nights"][0]["night"] == "2026-11-04" and status["last"]["candidates"] == 1
    json.dumps(status)


def test_scan_status_includes_cameras_discovered_from_filenames(tmp_path, runtime):
    clock, site = Clock(), make_site(tmp_path)
    scanner = scan.Scanner(site, runtime, clock=clock)
    record(tmp_path / "nvr" / "CAM09_20261104_221500.mp4")
    assert scanner.poll() == 0
    clock.now += site["stable_seconds"]
    assert scanner.poll() == 1

    cameras = scanner.status()["site"]["cameras"]
    assert cameras["CAM01"]["name"] == "Dock 1 east"
    assert cameras["CAM09"] == {"id": "CAM09", "name": "CAM09", "zone": None, "calibrated": False,
                               "ignore": [], "ignore_objects": []}
    assert "CAM09" not in site_config.load(site["file"])["cameras"]


def test_until_idle_waits_for_settling_files_then_returns(tmp_path, runtime, monkeypatch):
    clock, site, log = Clock(), make_site(tmp_path, stable_seconds=0), []
    scanner = scan.Scanner(site, runtime, process=stand_in(log), clock=clock)
    for name in ("CAM01_20261104_190000.mp4", "CAM01_20261104_221500.mp4"):
        record(tmp_path / "nvr" / name)
    monkeypatch.setattr(scan.time, "sleep", lambda seconds: setattr(clock, "now", clock.now + 1))
    assert scanner.until_idle() == 0 and len(log) == 2



def test_a_file_deleted_before_it_settles_does_not_hold_up_until_idle(tmp_path, runtime, monkeypatch):
    clock, site, log = Clock(), make_site(tmp_path), []
    scanner = scan.Scanner(site, runtime, process=stand_in(log), clock=clock)
    video = record(tmp_path / "nvr" / "CAM01_20261104_221500.mp4")
    scanner.poll()
    video.unlink()  # removed from the export folder while it was still settling
    monkeypatch.setattr(scan.time, "sleep", lambda seconds: setattr(clock, "now", clock.now + 1))
    assert scanner.until_idle() == 0 and log == []
    row = scanner.rows()[0]
    assert row["state"] == "missing" and "no longer in the watch folder" in row["note"]
    assert scanner.status()["queue"]["missing"] == 1
    record(video)  # put back: it settles and is scanned like any other file
    scanner.poll()
    assert scanner.rows()[0]["state"] == "waiting" and scanner.rows()[0]["note"] is None
    clock.now += 31
    scanner.run_once()
    assert scanner.rows()[0]["state"] == "done" and len(log) == 1


def test_the_claim_on_the_site_is_renewed_while_a_long_file_is_processed(tmp_path, runtime):
    clock, site = Clock(), make_site(tmp_path)
    scanner = scan.Scanner(site, runtime, clock=clock)
    scanner.renew_seconds = 0.02
    lease = 3 * max(5, site["poll_seconds"])  # how long a claim lasts without a heartbeat (Scanner.claim)
    fresh = []

    def process(job_id, row, site):
        clock.now += 10 * lease  # a file that takes far longer than the claim lasts
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not fresh:
            with scanner.db() as db:
                heartbeat = db.execute("SELECT heartbeat FROM owner WHERE id = 1").fetchone()[0]
            if clock.now - heartbeat < lease:  # what another process would see: the site is still taken
                fresh.append(heartbeat)
            time.sleep(0.01)
        return {"candidates": 0, "footage_s": 600.0, "processing_s": 1.0, "stats": {}}
    scanner.process = process
    queue_three(tmp_path, scanner, clock)
    scanner.run_once()
    assert fresh == [clock.now]


# One NVR file as a review job

def jpeg(path, size=(64, 48), shade=90):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (shade, shade, shade)).save(path)
    return path


def scan_record(vision: Path, video: Path):
    """What scan_worker.py writes for a file with one candidate at 2-5 s: kept frames and the decoded crop."""
    pair = {"person_bbox": [10.0, 10.0, 20.0, 40.0], "forklift_bbox": [22.0, 10.0, 50.0, 40.0], "gap_px": 2.0,
            "gap_person_height_ratio": 0.0667, "confidence": 0.8}
    evidence = []
    for t in (2.0, 3.0, 4.0, 5.0):
        entry = {"frame_index": int(t), "time_s": t, "image_path": "", "pairs": [pair], "fact": "Predicted person and forklift boxes are close in image space."}
        if t in (2.0, 3.0, 5.0):
            entry.update(image_path=str(jpeg(vision / f"frame_{int(t):06d}.jpg", shade=200)), source_image=str(jpeg(vision / f"source_{int(t):06d}.jpg", (960, 720), int(t) * 10)))
        if t == 3.0:
            entry["look_crop"] = {"path": str(jpeg(vision / "look_000003.jpg", (40, 30), 123)), "region": [0, 0, 64, 48], "time_s": 3.0}
        evidence.append(entry)
    return {"schema_version": "1.0", "video": {"path": str(video), "sha256": hashlib.sha256(video.read_bytes()).hexdigest(), "duration_s": 600.0, "fps": 30.0, "width": 64, "height": 48},
            "model": {"id": "YOLOX-tiny-warehouse-person-forklift", "backend": "YOLOX ONNXRuntime CPU"}, "settings": {"sample_fps": 1.0},
            "events": [{"id": "candidate-001", "kind": "person_forklift_proximity_candidate", "start_s": 1.0, "end_s": 6.0, "peak_s": 3.0,
                        "evidence": evidence, "limitations": ["Image-space proximity does not establish physical distance, collision, near miss, or unsafe conduct."]}],
            "timing": {"wall_s": 4.2, "sampled_frames": 600, "decode_wait_s": 1.1, "inference_s": 2.0}, "sampling": {"mode": "keyframes", "hwaccel": None},
            "warnings": ["Sampling may miss short events."]}


@pytest.fixture
def scanned(tmp_path, runtime, monkeypatch):
    """A queued night recording and a stand-in scan worker; returns (site, row, worker requests)."""
    site = make_site(tmp_path)
    video = record(tmp_path / "nvr" / "CAM01_20261104_221500.mp4")
    clock = Clock()
    scanner = scan.Scanner(site, runtime, process=stand_in([]), clock=clock)
    scanner.poll(); clock.now += 31; scanner.poll()
    monkeypatch.setattr(sampling, "keyframes", lambda path: [0.0, 1.0, 2.0])
    monkeypatch.setattr(sampling, "probe", lambda path: {"duration": 600.0, "codec": "h264", "fps": 30.0, "width": 64, "height": 48, "start_time": 0.0})
    monkeypatch.setattr(sampling, "choose_hwaccel", lambda path, requested, codec=None: (None, "software decoding; test"))
    requests = []

    class Worker:
        pid, returncode = 1, 0

        def __init__(self, command, **kwargs):
            request = json.loads(Path(command[2]).read_text(encoding="utf-8"))
            requests.append((Path(command[1]).name, request))
            server.write_json(Path(command[3]), scan_record(Path(request["settings"]["output_dir"]), video))

        def poll(self):
            return 0
    monkeypatch.setattr(server.subprocess, "Popen", Worker)
    return site, scanner.rows()[0], requests


def test_a_scanned_file_becomes_a_review_with_camera_wall_clock_and_decoded_evidence(scanned, monkeypatch):
    site, row, requests = scanned
    crops = []

    def visual_check(event, video, size, frames_dir, url, root, output_dir, make_crop=None):
        crop = make_crop(video, 3.0, [0, 0, 64, 48], frames_dir / f"{event['id']}-look.jpg")
        crops.append(crop.read_bytes())
        return {"status": "confirmed", "forklift": "yes", "person": "yes", "description": "A worker walks beside a forklift.",
                "time": 3.0, "crop_url": f"{url}/{crop.name}", "seconds": 1.0}
    monkeypatch.setattr(server, "visual_check", visual_check)
    summary = scan.process_file("abcdefabcdefabcd", row, site)
    job = server.read_job("abcdefabcdefabcd")
    result = job["result"]
    assert job["status"] == "completed" and summary["candidates"] == 1 and summary["stats"]["verdicts"]["confirmed"] == 1
    script, request = requests[0]
    assert script == "scan_worker.py" and request["plan"]["mode"] == "keyframes" and request["settings"]["backend"] == "compact-onnx"
    assert request["plan"]["hwaccel"] is None and request["settings"]["sample_fps"] == 1.0
    assert result["scan"]["camera_name"] == "Dock 1 east" and result["scan"]["start"] == "2026-11-04T22:15:00+08:00"
    assert result["source"]["video_url"] == "/media/scan/abcdefabcdefabcd" and result["search_profile"]["id"] == "fast"
    event = result["events"][0]
    assert event["wall_clock"] == {"start": "2026-11-04T22:15:01+08:00", "end": "2026-11-04T22:15:06+08:00", "peak": "2026-11-04T22:15:03+08:00"}
    # The evidence frames and the crop are the ones the worker kept from decoding, not a new seek into the video.
    directory = server.job_path("abcdefabcdefabcd").parent
    assert [o["time"] for o in event["observations"]] == [2.0, 3.0, 5.0]
    assert (directory / "frames" / "event-001-2.jpg").read_bytes() == (directory / "vision" / "source_000003.jpg").read_bytes()
    assert event["observations"][1]["frame_url"].endswith("event-001-2-predicted.jpg")
    assert crops == [(directory / "vision" / "look_000003.jpg").read_bytes()]
    assert result["drafts_pending"] is True and "generation_method" not in event  # the site drafts on first open
    assert result["scan"]["timing"]["decode_wait_s"] == 1.1 and result["scan"]["timing"]["visual_check_s"] >= 0
    page = server.export_html(result)
    assert "Camera: Dock 1 east · Loading dock · recording started 2026-11-04T22:15:00+08:00 (from the filename)" in page
    assert "Observed incident time · 2026-11-04 22:15:02 (UTC+08:00)" in page
    assert "Playback window · 00:01–00:06" in page


def test_overnight_drafts_are_written_during_the_scan(scanned, tmp_path):
    site, row, _ = scanned
    site = {**site, "drafts": "overnight"}
    scan.process_file("abcdefabcdefabcd", row, site)
    result = server.read_job("abcdefabcdefabcd")["result"]
    event = result["events"][0]
    assert result["drafts_pending"] is False and event["generation_method"] == "fixed-template"  # no language model configured
    assert event["visual_check"]["status"] == "unavailable" and result["scan"]["timing"]["draft_s"] >= 0


def two_candidates(job_id, path, directory, settings, site, label, device, ignore=None):
    """detect() for a file with two candidates, at 1-6 s and 101-106 s."""
    raw = scan_record(directory / "vision", path)
    later = json.loads(json.dumps(raw["events"][0]))
    later.update(id="candidate-002", start_s=101.0, end_s=106.0, peak_s=103.0)
    for evidence in later["evidence"]:
        evidence["time_s"] += 100
        if "look_crop" in evidence:
            evidence["look_crop"]["time_s"] += 100
    raw["events"].append(later)
    return raw


def test_a_restart_between_candidates_keeps_the_ones_already_checked(scanned, monkeypatch):
    site, row, _ = scanned
    monkeypatch.setattr(scan, "detect", two_candidates)
    checked = []

    def visual_check(event, *args, make_crop=None):
        checked.append(event["id"])
        if checked == ["event-001", "event-002"]:
            raise SystemExit("the box lost power")  # not an Exception: the job is cut off, as by a restart
        return {"status": "unavailable", "reason": "test"}
    monkeypatch.setattr(server, "visual_check", visual_check)
    with pytest.raises(SystemExit):
        scan.process_file("abcdefabcdefabcd", row, site)
    saved = server.load_json(server.job_path("abcdefabcdefabcd").parent / "scan-events.json")
    assert ["visual_check" in event for event in saved["events"]] == [True, False]
    scan.process_file("abcdefabcdefabcd", row, site)
    assert checked == ["event-001", "event-002", "event-002"]
    assert server.read_job("abcdefabcdefabcd")["status"] == "completed"


def test_a_failed_scan_job_is_recorded_and_raised(scanned, tmp_path):
    site, row, _ = scanned
    (Path(site["watch"]) / row["path"]).unlink()
    with pytest.raises(FileNotFoundError):
        scan.process_file("abcdefabcdefabcd", row, site)
    job = server.read_job("abcdefabcdefabcd")
    assert job["status"] == "failed" and "no longer in the watch folder" in job["error"]



def test_a_saved_detection_is_reused_only_for_the_same_file_settings_and_detector(scanned, monkeypatch):
    site, row, requests = scanned
    job = scan.file_job("abcdefabcdefabcd", row, site)
    args = ("abcdefabcdefabcd", job["path"], job["directory"])

    def run(settings, site=site):
        return scan.detect(*args, settings, site, "test", None)
    first = run(job["settings"])
    assert len(requests) == 1 and first["cache_key"]["model_sha256"] and first["cache_key"]["file"]["size"] == job["path"].stat().st_size
    run(job["settings"])
    assert len(requests) == 1  # nothing changed: the saved detection is used
    run({**job["settings"], "confidence": 0.9})
    assert len(requests) == 2  # another confidence threshold
    run({**job["settings"], "confidence": 0.9}, {**site, "decode": "all"})
    assert len(requests) == 3  # another decoding mode
    monkeypatch.setattr(scan, "model_sha256", lambda settings, device: "f" * 64)
    run({**job["settings"], "confidence": 0.9}, {**site, "decode": "all"})
    assert len(requests) == 4  # another detector file


def test_saved_candidates_of_another_detection_are_discarded(scanned):
    site, row, _ = scanned
    job = scan.file_job("abcdefabcdefabcd", row, site)
    raw = scan_record(job["directory"] / "vision", job["path"])
    events, timings, save = scan.candidate_events("abcdefabcdefabcd", raw, job)
    events[0]["visual_check"] = {"status": "confirmed"}
    timings.append({"id": events[0]["id"], "visual_check_s": 1.0})
    save(events)
    again, _, _ = scan.candidate_events("abcdefabcdefabcd", raw, job)
    assert again[0]["visual_check"] == {"status": "confirmed"}  # the same detection: resumed
    replaced = json.loads(json.dumps(raw))
    replaced["events"][0].update(start_s=11.0, end_s=16.0)  # the file was replaced and detected again
    fresh, _, _ = scan.candidate_events("abcdefabcdefabcd", replaced, job)
    assert "visual_check" not in fresh[0] and fresh[0]["start"] == 11.0


@pytest.mark.parametrize("cached_ids", [["event-001"], ["event-001", "event-003"], ["event-001", "event-001"]])
def test_saved_candidates_must_match_the_detection_candidates(scanned, cached_ids):
    site, row, _ = scanned
    job_id = "abcdefabcdefabcd"
    job = scan.file_job(job_id, row, site)
    raw = scan_record(job["directory"] / "vision", job["path"])
    raw["events"].append({**raw["events"][0], "id": "candidate-002"})
    events, timings, save = scan.candidate_events(job_id, raw, job)
    timings.append({"id": "event-001", "visual_check_s": 1.0})
    save([{**events[0], "id": candidate_id, "visual_check": {"status": "confirmed"}} for candidate_id in cached_ids])

    fresh, timings, _ = scan.candidate_events(job_id, raw, job)
    assert [event["id"] for event in fresh] == ["event-001", "event-002"]
    assert all("visual_check" not in event for event in fresh) and not timings


def test_a_recording_replaced_after_its_detection_is_not_completed(scanned, monkeypatch):
    site, row, _ = scanned
    video = Path(site["watch"]) / row["path"]

    def detected_before_the_swap(job_id, path, directory, settings, site, label, device, ignore=None):
        raw = scan_record(directory / "vision", path)
        server.write_json(directory / "vision-output.json", raw)
        path.write_bytes(b"another recording under the same name")
        return raw
    monkeypatch.setattr(scan, "detect", detected_before_the_swap)
    with pytest.raises(ValueError, match="changed while it was scanned"):
        scan.process_file("abcdefabcdefabcd", row, site)
    job = server.read_job("abcdefabcdefabcd")
    directory = server.job_path("abcdefabcdefabcd").parent
    assert job["status"] == "failed" and "result" not in job
    assert not (directory / "vision-output.json").exists() and not (directory / "scan-events.json").exists()
    assert video.read_bytes() == b"another recording under the same name"


def quiet_worker(video, replace_with=None):
    """A stand-in scan worker for a file without candidates; with replace_with the file is replaced as it finishes."""
    class Worker:
        pid, returncode = 1, 0

        def __init__(self, command, **kwargs):
            request = json.loads(Path(command[2]).read_text(encoding="utf-8"))
            server.write_json(Path(command[3]), {**scan_record(Path(request["settings"]["output_dir"]), video), "events": []})
            if replace_with is not None:
                video.write_bytes(replace_with)

        def poll(self):
            return 0
    return Worker


def test_a_file_without_candidates_is_not_hashed_again_right_after_the_detection_that_hashed_it(scanned, monkeypatch):
    site, row, _ = scanned
    video = Path(site["watch"]) / row["path"]
    monkeypatch.setattr(server.subprocess, "Popen", quiet_worker(video))
    hashed, real = [], workers.sha256
    monkeypatch.setattr(workers, "sha256", lambda path: hashed.append(Path(path)) or real(path))
    summary = scan.process_file("abcdefabcdefabcd", row, site)
    assert summary["candidates"] == 0 and video not in hashed and not scan.JUST_DETECTED
    result = server.read_job("abcdefabcdefabcd")["result"]
    assert server.read_job("abcdefabcdefabcd")["status"] == "completed"
    assert result["scan"]["sampling"]["mode"] == "keyframes"


def test_a_file_replaced_right_after_a_detection_without_candidates_is_still_caught(scanned, monkeypatch):
    site, row, _ = scanned
    video = Path(site["watch"]) / row["path"]
    monkeypatch.setattr(server.subprocess, "Popen", quiet_worker(video, b"another recording under the same name"))
    with pytest.raises(ValueError, match="changed while it was scanned"):
        scan.process_file("abcdefabcdefabcd", row, site)
    assert server.read_job("abcdefabcdefabcd")["status"] == "failed"


def test_a_file_replaced_by_one_of_the_same_size_and_time_is_still_caught(scanned, monkeypatch):
    site, row, _ = scanned
    video = Path(site["watch"]) / row["path"]
    before = video.stat()
    other = bytes(255 - b for b in video.read_bytes())

    class Swap(quiet_worker(video)):
        def __init__(self, command, **kwargs):
            super().__init__(command, **kwargs)
            spare = video.with_suffix(".new")
            spare.write_bytes(other)
            os.utime(spare, ns=(before.st_atime_ns, before.st_mtime_ns))
            os.replace(spare, video)  # same name, size and modification time; another file
    monkeypatch.setattr(server.subprocess, "Popen", Swap)
    with pytest.raises(ValueError, match="changed while it was scanned"):
        scan.process_file("abcdefabcdefabcd", row, site)


def test_a_saved_detection_is_hashed_again_before_it_completes(scanned, monkeypatch):
    site, row, _ = scanned
    video = Path(site["watch"]) / row["path"]
    monkeypatch.setattr(server.subprocess, "Popen", quiet_worker(video))
    job = scan.file_job("abcdefabcdefabcd", row, site)
    scan.detect("abcdefabcdefabcd", job["path"], job["directory"], job["settings"], site, "t", None)
    scan.JUST_DETECTED.clear()  # as after a restart: the saved detection is reused, not made (and hashed) now
    hashed, real = [], workers.sha256
    monkeypatch.setattr(workers, "sha256", lambda path: hashed.append(Path(path)) or real(path))
    scan.process_file("abcdefabcdefabcd", row, site)
    assert video in hashed and server.read_job("abcdefabcdefabcd")["status"] == "completed"


# The morning list and the API

def finished(scanner, clock, tmp_path, jobs):
    """Run the queue with a stand-in that writes each job's result: events with wall-clock times and verdicts."""
    def process(job_id, row, site):
        events = []
        for index, (offset, status) in enumerate(jobs[row["path"]]):
            check = {"status": status, "description": f"Description {index}", "crop_url": f"/media/jobs/{job_id}/frames/event-{index+1:03d}-look.jpg"} \
                if status != "unavailable" else {"status": "unavailable", "reason": "Visual check model is not configured."}
            events.append({"id": f"event-{index+1:03d}", "start": offset, "end": offset + 5, "status": "draft", "title": "Interaction awaiting review",
                           "summary": "", "visual_check": check, "observations": [{"frame_url": f"/media/jobs/{job_id}/frames/event-{index+1:03d}-1.jpg"}],
                           "wall_clock": {"start": scan.at(row["start"], offset)}})
        recorded = {"path": str(Path(site["watch"]) / row["path"]), "file": row["path"]}  # as scan_record writes it
        server.write_json(server.job_path(job_id), {"id": job_id, "status": "completed", "result": {"events": events, "scan": recorded},
                                                     "scan": recorded})
        return {"candidates": len(events), "footage_s": 600.0, "processing_s": 50.0, "stats": {}}
    scanner.process = process
    for name in jobs:
        record(tmp_path / "nvr" / name)
    scanner.poll(); clock.now += 31
    while scanner.run_once():
        pass


@pytest.fixture
def night(tmp_path, runtime):
    clock, site = Clock(), make_site(tmp_path)
    scanner = scan.Scanner(site, runtime, clock=clock)
    finished(scanner, clock, tmp_path, {
        "CAM01_20261104_221500.mp4": [(30, "confirmed"), (400, "check-suggested")],
        "CAM02_20261105_020000.mp4": [(5, "confirmed")],
        "CAM02_20261103_230000.mp4": [(10, "unavailable")],  # the night before
    })
    return scanner


def test_the_morning_list_gathers_every_camera_of_the_latest_night(night):
    data = night.candidates()
    assert data["night"] == "2026-11-04" and data["nights"] == ["2026-11-04", "2026-11-03"]
    assert [(c["camera"], c["time"], c["verdict"]) for c in data["candidates"]] == [
        ("CAM01", "2026-11-04T22:15:30+08:00", "confirmed"), ("CAM01", "2026-11-04T22:21:40+08:00", "check-suggested"),
        ("CAM02", "2026-11-05T02:00:05+08:00", "confirmed")]
    first = data["candidates"][0]
    assert first["url"] == f"/?review={first['job']}&candidate=event-001" and first["thumbnail"].endswith("event-001-look.jpg")
    assert (first["camera_name"], first["zone"], first["description"]) == ("Dock 1 east", "Loading dock", "Description 0")
    summary = data["summary"]
    assert summary["counts"] == {"confirmed": 2, "check-suggested": 1, "unavailable": 0, "total": 3}
    assert summary["cameras_scanned"] == ["CAM01", "CAM02"] and summary["footage_hours"] == pytest.approx(1 / 3, abs=0.001)
    assert summary["processing_seconds"] == 100.0 and summary["files_done"] == 2
    grid = {row["camera"]: row for row in data["grid"]["rows"]}
    hours = data["grid"]["hours"]
    assert hours[0] == 18 and hours[-1] == 6
    assert grid["CAM01"]["counts"][hours.index(22)] == 2 and grid["CAM01"]["confirmed"][hours.index(22)] == 1
    assert grid["CAM02"]["counts"][hours.index(2)] == 1 and sum(grid["CAM02"]["counts"]) == 1


def test_the_morning_list_uses_the_first_observation_time(night):
    row = night.rows("path = ?", "CAM01_20261104_221500.mp4")[0]
    path = server.job_path(row["job_id"])
    job = server.read_job(row["job_id"])
    event = job["result"]["events"][0]
    event["observations"] = [{"time": 34.0}, {"time": 32.0}]
    server.write_json(path, job)
    stored = path.read_bytes()

    data = night.candidates()
    assert data["candidates"][0]["time"] == data["events"][0]["time"] == "2026-11-04T22:15:32+08:00"
    assert data["candidates"][0]["offset_s"] == 32.0
    assert night.job(row["job_id"])["result"]["events"][0]["start"] == 30
    assert path.read_bytes() == stored


def test_the_morning_list_counts_why_candidates_were_dismissed(night):
    assert night.candidates()["summary"]["dismissed"] == {"total": 0, "reasons": []}
    for row, reason in zip(night.rows("night = '2026-11-04'"), ("shelf-rack", None)):
        job = server.read_job(row["job_id"])
        job["result"]["events"][0].update(status="dismissed", **({"dismiss_reason": {"code": reason}} if reason else {}))
        server.write_json(server.job_path(row["job_id"]), job)
    data = night.candidates()
    assert data["summary"]["dismissed"] == {"total": 2, "reasons": [
        {"code": "not-recorded", "label": "Reason not recorded", "count": 1},  # dismissed before reason codes
        {"code": "shelf-rack", "label": "Shelf or rack, not a forklift", "count": 1}]}
    assert sorted(str(c["dismiss_reason"]) for c in data["candidates"]) == ["None", "None", "shelf-rack"]


def test_a_replaced_job_file_with_the_same_modification_time_is_read_again(night):
    """An atomic save on a coarse clock can keep the old modification time; the cached record must not survive it."""
    import os
    row = night.rows("night = '2026-11-04'")[0]
    path = server.job_path(row["job_id"])
    assert night.job(row["job_id"])["result"]["events"][0].get("status") != "dismissed"
    before = path.stat().st_mtime_ns
    job = server.read_job(row["job_id"])
    job["result"]["events"][0]["status"] = "dismissed"
    server.write_json(path, job)
    os.utime(path, ns=(before, before))
    assert path.stat().st_mtime_ns == before
    assert night.job(row["job_id"])["result"]["events"][0]["status"] == "dismissed"


def test_the_morning_list_filters_by_night_camera_and_verdict_and_sorts(night):
    assert [c["camera"] for c in night.candidates(camera="CAM02")["candidates"]] == ["CAM02"]
    assert [c["verdict"] for c in night.candidates(verdict_filter="check-suggested")["candidates"]] == ["check-suggested"]
    assert [c["time"] for c in night.candidates(sort="-time")["candidates"]][0] == "2026-11-05T02:00:05+08:00"
    earlier = night.candidates(night="2026-11-03")
    assert [c["verdict"] for c in earlier["candidates"]] == ["unavailable"] and earlier["candidates"][0]["description"].startswith("Visual check model")
    with pytest.raises(ValueError):
        night.candidates(verdict_filter="maybe")


def test_the_morning_list_is_ordered_by_detector_confidence_and_keeps_every_candidate(night, monkeypatch):
    """Detector confidence orders candidates by P(person) x P(forklift), with time order also available."""
    scores = iter((0.41, 0.93, None))  # a record from before the score was stored has none
    for row in night.rows("night = '2026-11-04'"):
        job = server.read_job(row["job_id"])
        for event in job["result"]["events"]:
            score = next(scores)
            event["detector_confidence"] = None if score is None else {"score": score, "person": 1.0, "forklift": score, "time": 0.0}
        server.write_json(server.job_path(row["job_id"]), job)
    ranked = night.candidates()["candidates"]
    assert [c["detector_confidence"] for c in ranked] == [0.93, 0.41, None]
    assert [c["time"] for c in night.candidates(sort="time")["candidates"]] == [
        "2026-11-04T22:15:30+08:00", "2026-11-04T22:21:40+08:00", "2026-11-05T02:00:05+08:00"]
    assert len(ranked) == night.candidates()["summary"]["counts"]["total"] == 3  # ordered, never filtered
    monkeypatch.setattr(server, "SCAN", {"scanner": night})
    request = handler("/api/scan/candidates?night=2026-11-04"); request.do_GET()  # the API's default order too
    assert [c["detector_confidence"] for c in request.responses[0][1]["candidates"]] == [0.93, 0.41, None]


def test_both_lists_offer_detector_confidence_and_time_order():
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    review = page[page.index('id="event-sort"'):page.index("</select>", page.index('id="event-sort"'))]
    overnight = page[page.index('id="filter-sort"'):page.index("</select>", page.index('id="filter-sort"'))]
    assert '<option value="confidence">Detector confidence</option>' in review and '<option value="time">' in review
    assert overnight.index('value="confidence"') < overnight.index('value="time"')  # the default comes first
    assert page.count("every candidate stays in the list") == 2 and "every candidate stays in the list" in script
    assert "P(person) × P(forklift)" in page and "detector_confidence" in script


def handler(path, command="GET", body=None):
    value = object.__new__(server.Handler)
    value.path, value.command, value.headers = path, command, {}
    value.responses, value.sent = [], []
    value.json_response = lambda body, status=200: value.responses.append((status, body))
    value.send_response = lambda status: value.sent.append(("status", status))
    value.send_header = lambda name, content: value.sent.append((name, content))
    value.end_headers = lambda: None
    value.wfile = io.BytesIO()
    value.read_json = lambda: body or {}
    return value


def test_scan_endpoints(night, monkeypatch):
    request = handler("/api/scan/status")
    monkeypatch.setattr(server, "SCAN", {"scanner": None})
    request.do_GET()
    assert request.responses[0] == (200, {"enabled": False, "candidates": [], "nights": []})
    monkeypatch.setattr(server, "SCAN", {"scanner": night})
    request = handler("/api/scan/status"); request.do_GET()
    assert request.responses[0][1]["queue"]["done"] == 3
    request = handler("/api/scan/candidates?night=2026-11-04&camera=CAM01&verdict=confirmed&sort=-time"); request.do_GET()
    assert [c["time"] for c in request.responses[0][1]["candidates"]] == ["2026-11-04T22:15:30+08:00"]
    request = handler("/api/scan/candidates?sort=sideways"); request.do_GET()
    assert request.responses[0][0] == 400
    job_id = night.rows("state = 'done'")[0]["job_id"]
    request = handler(f"/media/scan/{job_id}"); request.do_GET()
    assert ("Content-Type", "video/mp4") in request.sent and request.wfile.getvalue() == b"recording"


def link(target, name):
    try:
        os.symlink(target, name)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links cannot be made here")


def test_a_link_in_the_watch_folder_that_leads_outside_it_is_not_scanned(tmp_path, runtime):
    clock, site = Clock(), make_site(tmp_path)
    outside = record(tmp_path / "elsewhere" / "private.mp4", b"not footage")
    (tmp_path / "nvr" / "CAM02").mkdir()
    link(outside, tmp_path / "nvr" / "CAM01_20261104_190000.mp4")
    link(tmp_path / "elsewhere", tmp_path / "nvr" / "CAM02" / "20261104")  # a linked folder
    record(tmp_path / "nvr" / "CAM01_20261104_200000.mp4")
    link(tmp_path / "nvr" / "CAM01_20261104_200000.mp4", tmp_path / "nvr" / "CAM01_20261104_210000.mp4")  # stays inside
    scanner = scan.Scanner(site, runtime, clock=clock)
    scanner.poll()
    assert sorted(row["path"] for row in scanner.rows()) == ["CAM01_20261104_200000.mp4", "CAM01_20261104_210000.mp4"]


def test_a_recorded_scan_file_that_now_leads_outside_the_watch_folder_is_not_served(night, monkeypatch, tmp_path):
    monkeypatch.setattr(server, "SCAN", {"scanner": night})
    job_id = night.rows("state = 'done'")[0]["job_id"]
    video = Path(server.read_job(job_id)["scan"]["path"])
    video.unlink()
    link(record(tmp_path / "elsewhere" / "private.mp4", b"not footage"), video)
    request = handler(f"/media/scan/{job_id}"); request.do_GET()
    assert request.responses[0][0] == 404 and request.wfile.getvalue() == b""
    monkeypatch.setattr(server, "frame_image", lambda *args, **kwargs: pytest.fail("a still was taken from outside the watch folder"))
    assert night.still(job_id, 1.0) is None


def test_only_a_recorded_scan_file_is_served(night, monkeypatch, tmp_path):
    server.write_json(server.job_path("dddddddddddddddd"), {"id": "dddddddddddddddd", "status": "completed", "result": {}})
    request = handler("/media/scan/dddddddddddddddd"); request.do_GET()
    assert request.responses[0][0] == 404
    request = handler("/media/scan/../../etc/passwd"); request.do_GET()
    assert request.responses[0][0] == 404


def test_scan_playback_serves_ranges_and_head_from_the_recorded_path(night):
    job_id = night.rows("state = 'done'")[0]["job_id"]
    job = server.read_job(job_id)
    video = Path(job["scan"]["path"])
    job["result"]["source_sha256"] = hashlib.sha256(video.read_bytes()).hexdigest()
    server.write_json(server.job_path(job_id), job)
    video.write_bytes(b"different")

    path = f"/media/scan/{job_id}"
    request = handler(path, "HEAD")
    request.do_HEAD()
    assert ("status", 200) in request.sent and not request.wfile.getvalue()
    request = handler(path)
    request.headers["Range"] = "bytes=3-5"
    request.do_GET()
    assert ("status", 206) in request.sent and request.wfile.getvalue() == b"fer"


def pending_job(job_id="eeeeeeeeeeeeeeee", edited=False):
    events = []
    for index in (1, 2):
        events.append({"id": f"event-{index:03d}", "title": "Interaction awaiting review", "summary": "", "status": "draft", "notes": "",
                       "observations": [{"id": f"event-{index:03d}-obs-1", "time": 3.0, "text": "At 3s: Predicted person and forklift boxes are close but do not overlap in the image."}],
                       "uncertainties": [], "review_questions": [], "history": [{"action": "reviewer-edit"}] if edited and index == 2 else [],
                       "visual_check": {"status": "confirmed", "time": 3.0, "description": "A worker walks beside a forklift.", "forklift": "yes", "person": "yes"}})
    server.write_json(server.job_path(job_id), {"id": job_id, "status": "completed", "result": {"events": events, "drafts_pending": True}})
    return job_id


def test_drafts_are_written_when_a_review_is_first_opened(runtime, monkeypatch):
    job_id = pending_job(edited=True)
    queued = []
    monkeypatch.setattr(server, "POOL", type("Pool", (), {"submit": lambda self, *args: queued.append(args)})())
    request = handler(f"/api/jobs/{job_id}/drafts", "POST", {"candidate": "event-002"}); request.do_POST()
    assert request.responses[0][0] == 202 and server.read_job(job_id)["drafting"]["status"] == "queued"
    request = handler(f"/api/jobs/{job_id}/drafts", "POST", {"candidate": "event-002"}); request.do_POST()
    assert request.responses[0][0] == 202 and len(queued) == 1  # already queued: not twice
    function, *args = queued[0]
    order = []
    real = server.generate
    monkeypatch.setattr(server, "generate", lambda event, root, directory: order.append(event["id"]) or real(event, root, directory))
    function(*args)
    job = server.read_job(job_id)
    first, second = job["result"]["events"]
    assert job["result"]["drafts_pending"] is False and job["drafting"]["status"] == "completed"
    assert order == ["event-001"]  # event-002 was edited by the reviewer before its draft: the reviewer's text stays
    assert first["generation_method"] == "fixed-template" and first["title"] == "Person–forklift interaction for review"
    assert "generation_method" not in second and second["title"] == "Interaction awaiting review"
    request = handler(f"/api/jobs/{job_id}/drafts", "POST"); request.do_POST()
    assert request.responses[0][0] == 200  # nothing left to draft


def test_the_requested_candidate_is_drafted_first(runtime, monkeypatch):
    job_id = pending_job()
    order = []
    real = server.generate
    monkeypatch.setattr(server, "generate", lambda event, root, directory: order.append(event["id"]) or real(event, root, directory))
    server.draft_pending(job_id, "event-002")
    assert order == ["event-002", "event-001"] and [t["id"] for t in server.read_job(job_id)["drafting"]["timings"]] == order


@pytest.mark.parametrize("body, status", [({"candidate": "event-1; rm"}, 400), ({"candidate": 3}, 400)])
def test_draft_requests_are_checked(runtime, body, status):
    job_id = pending_job()
    request = handler(f"/api/jobs/{job_id}/drafts", "POST", body); request.do_POST()
    assert request.responses[0][0] == status


def test_a_restart_marks_unfinished_analyses_failed_and_unfinished_drafting_interrupted(runtime, monkeypatch):
    server.write_json(server.job_path("1111111111111111"), {"id": "1111111111111111", "status": "running"})
    job_id = pending_job("2222222222222222")
    server.update_job(job_id, drafting={"status": "running", "done": 0, "total": 2})
    server.recover_interrupted()
    assert server.read_job("1111111111111111")["status"] == "failed"
    job = server.read_job(job_id)
    assert job["status"] == "completed" and job["drafting"]["status"] == "interrupted"
    queued = []
    monkeypatch.setattr(server, "POOL", type("Pool", (), {"submit": lambda self, *args: queued.append(args)})())
    request = handler(f"/api/jobs/{job_id}/drafts", "POST"); request.do_POST()
    assert request.responses[0][0] == 202 and queued  # the next open drafts again


def test_drafts_wait_for_a_completed_analysis(runtime):
    server.write_json(server.job_path("ffffffffffffffff"), {"id": "ffffffffffffffff", "status": "running"})
    request = handler("/api/jobs/ffffffffffffffff/drafts", "POST"); request.do_POST()
    assert request.responses[0][0] == 409


def test_a_single_clip_export_uses_recording_offsets_without_scan_fields():
    result = {"title": "Fixture", "source_label": "Fixture", "generated_at": "fixture", "source_sha256": "fixture", "hardware_label": "test",
              "events": [{"status": "draft", "start": 0, "end": 1, "title": "T", "summary": "S", "observations": [], "uncertainties": [],
                          "review_questions": [], "history": []}]}
    page = server.export_html(result)
    assert "Camera:" not in page and "00:00–00:01 into the recording" in page


def test_every_element_the_page_script_uses_exists():
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    used = set(re.findall(r"\$\('([A-Za-z0-9-]+)'\)", script))
    missing = sorted(name for name in used if f'id="{name}"' not in page)
    assert used and not missing
    assert {"overnight-view", "night-list", "hour-grid", "scan-status", "night"} <= used


# The UGen300 path of a scan, on the fake hailo_platform

def hailo_scan(tmp_path, runtime, fake_hailo, manifest, monkeypatch, files=("CAM01_20261104_221500.mkv",)):
    """A scanner in hailo mode on the fake device, with one candidate in each recording; no CPU model may start."""
    pytest.importorskip("numpy"); pytest.importorskip("cv2"); pytest.importorskip("PIL")
    monkeypatch.setattr(sampling, "probe", REAL_PROBE)
    from test_hailo_backend import FORKLIFT, PERSON, normalized
    fake = fake_hailo()
    fake.boxes = lambda frame: [[normalized(PERSON, .9)], [normalized(FORKLIFT, .8)]]
    monkeypatch.setenv("TRACEBRIEF_BACKEND", "hailo")
    monkeypatch.setenv("TRACEBRIEF_HAILO_MANIFEST", str(manifest))
    monkeypatch.setattr(server, "DEVICE", {"runtime": None, "error": None})

    def forbidden(*args, **kwargs):
        raise AssertionError("a CPU model was started in hailo mode")
    for name in ("run_vision_process", "visual_check", "generate"):
        monkeypatch.setattr(server, name, forbidden)
    clock, site = Clock(), make_site(tmp_path, drafts="overnight", stable_seconds=0, hwaccel="off")
    for name in files:
        make_video(tmp_path / "nvr" / name, [90] * 50, size=(320, 240))
    scanner = scan.Scanner(site, runtime, clock=clock)
    scanner.poll()
    return fake, site, clock, scanner


@needs_ffmpeg
@pytest.mark.parametrize("fault_after_detection", [False, True])
def test_a_hailo_scan_runs_detection_check_and_draft_on_the_device(
    tmp_path, runtime, fake_hailo, manifest, monkeypatch, fault_after_detection,
):
    fake, site, clock, scanner = hailo_scan(tmp_path, runtime, fake_hailo, manifest, monkeypatch)
    server.note_fault(RuntimeError("Previous device fault"))
    assert scanner.run_once()  # detection and its handoff
    assert server.device_health()["last_job_at"] is None
    if fault_after_detection:
        server.note_fault(RuntimeError("New device fault"))
    while scanner.run_once():
        pass
    row = scanner.rows()[0]
    assert row["state"] == "done", row["error"]
    job = server.read_job(row["job_id"])
    result = job["result"]
    health = server.device_health()
    assert health["last_job_at"]
    if fault_after_detection:
        assert health["last_fault"]["message"] == "New device fault"
    else:
        assert health["last_fault"] is None
    assert result["backend"] == "hailo" and result["vision_model"]["backend"] == "YOLOX HEF on Hailo-10H (HailoRT 5.3.0)"
    event = result["events"][0]
    assert event["visual_check"]["status"] == "confirmed" and event["visual_check"]["runtime"] == "hailo"
    assert event["generation_method"] == "ugen300-qwen2-vl-draft" and result["scan"]["sampling"]["mode"] in ("keyframes", "all")
    assert job["phase"] == "done" and list(job["phases"]) == ["detection", "visual_check", "draft"]
    assert result["schedule"]["order"] == ["detection", "visual_check", "draft"] and result["scan"]["timing"]["phases"] == job["phases"]
    assert result["scan"]["timing"]["total_s"] == pytest.approx(result["schedule"]["total_s"], abs=0.5)
    assert len(fake.vdevices) == 1
    # Reuse a fully saved handoff. Merely loading the runtime and sealing it runs no device job.
    calls = list(fake.timeline)
    assert scan.draft_phase(job["id"], row, site)["phase"] == "done"
    assert fake.timeline == calls
    assert server.device_health()["last_job_at"] == health["last_job_at"]
    server.close_device()


@needs_ffmpeg
def test_a_failed_phase_retries_the_same_job_and_clears_its_fault_after_inference(
    tmp_path, runtime, fake_hailo, manifest, monkeypatch,
):
    fake, _, clock, scanner = hailo_scan(tmp_path, runtime, fake_hailo, manifest, monkeypatch)
    assert scanner.run_once()  # detection
    job_id = scanner.rows()[0]["job_id"]
    review = server.review_candidates
    attempts = 0

    def fail_once(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise server.DeviceError("Visual check lost its device")
        return review(*args, **kwargs)

    monkeypatch.setattr(server, "review_candidates", fail_once)
    assert not scanner.run_once()
    fault = server.device_health()["last_fault"]
    assert fault["message"] == "Visual check lost its device"
    clock.now += scan.DEVICE_RETRY_SECONDS
    assert scanner.run_once()  # retry the visual check
    assert server.device_health()["last_fault"] == fault
    assert [entry[0] for entry in fake.timeline].count("look") == 1
    assert scanner.run_once()  # draft and persist
    row = scanner.rows()[0]
    assert row["job_id"] == job_id and row["state"] == "done"
    assert server.read_job(job_id)["status"] == "completed"
    health = server.device_health()
    assert health["last_fault"] is None and health["last_job_at"]
    server.close_device()


@needs_ffmpeg
def test_a_hailo_scan_runs_the_detector_and_the_vlm_in_phases_across_files(tmp_path, runtime, fake_hailo, manifest, monkeypatch):
    files = ("CAM01_20261104_221500.mkv", "CAM02_20261104_230000.mkv", "CAM01_20261105_010000.mkv")
    fake, site, clock, scanner = hailo_scan(tmp_path, runtime, fake_hailo, manifest, monkeypatch, files)
    while scanner.run_once():
        pass
    assert all(r["state"] == "done" for r in scanner.rows()), [r["error"] for r in scanner.rows()]
    kinds = [entry[0] for entry in fake.timeline]
    detections, looks = kinds.count("detect"), kinds.count("look")
    assert looks == 3 and kinds == ["detect"] * detections + ["look"] * 3 + ["describe", "draft"] * 3  # never interleaved
    assert fake.overlaps == []
    phases = [server.read_job(r["job_id"])["phases"] for r in scanner.rows()]
    assert all(p["visual_check"]["candidates"] == p["draft"]["candidates"] == 1 for p in phases)
    # The device changed model once in the night: to the VLM for the first visual check.
    assert sum(entry.get("model_switches", 0) for p in phases for entry in p.values()) == 1
    server.close_device()


@needs_ffmpeg
def test_with_the_opt_in_follow_up_a_hailo_scan_describes_each_verdict_at_once(tmp_path, runtime, fake_hailo, manifest, monkeypatch):
    monkeypatch.setenv("TRACEBRIEF_DESCRIBE_FOLLOW_UP", "1")  # tried, not adopted (server.describe_follow_up)
    files = ("CAM01_20261104_221500.mkv", "CAM02_20261104_230000.mkv")
    fake, site, clock, scanner = hailo_scan(tmp_path, runtime, fake_hailo, manifest, monkeypatch, files)
    while scanner.run_once():
        pass
    kinds = [entry[0] for entry in fake.timeline]
    assert kinds == ["detect"] * kinds.count("detect") + ["look", "describe"] * 2 + ["draft"] * 2 and fake.follow_ups == 2
    check = server.read_job(scanner.rows()[0]["job_id"])["result"]["events"][0]["visual_check"]
    assert check["description_context"] == "follow-up" and fake.overlaps == []
    server.close_device()


@needs_ffmpeg
def test_a_hailo_scan_restarted_after_detection_does_not_detect_again(tmp_path, runtime, fake_hailo, manifest, monkeypatch):
    files = ("CAM01_20261104_221500.mkv", "CAM02_20261104_230000.mkv")
    fake, site, clock, scanner = hailo_scan(tmp_path, runtime, fake_hailo, manifest, monkeypatch, files)
    scanner.run_once(); scanner.run_once()
    assert [(r["state"], r["phase"]) for r in scanner.rows()] == [("processing", "visual_check")] * 2
    job = server.read_job(scanner.rows()[0]["job_id"])
    assert job["status"] == "queued" and job["phase"] == "visual_check" and "visual checks start" in job["message"]
    server.close_device()  # the process ends here
    detected = len(fake.timeline)
    restarted = scan.Scanner(site, runtime, clock=clock)
    while restarted.run_once():
        pass
    assert [entry[0] for entry in fake.timeline[detected:]] == ["look", "look", "describe", "draft", "describe", "draft"]
    rows = restarted.rows()
    assert all(r["state"] == "done" for r in rows)
    result = server.read_job(rows[0]["job_id"])["result"]
    assert result["events"][0]["generation_method"] == "ugen300-qwen2-vl-draft" and result["scan"]["timing"]["detection_s"] > 0
    server.close_device()


@needs_ffmpeg
@pytest.mark.parametrize("damage", ["candidates", "digest", "evidence", "visual check", "timings", "invalid JSON"])
def test_a_draft_with_an_invalid_handoff_redoes_the_visual_check(tmp_path, runtime, fake_hailo, manifest, monkeypatch, damage):
    fake, site, _, scanner = hailo_scan(tmp_path, runtime, fake_hailo, manifest, monkeypatch)
    site["hwaccel"] = "off"
    assert scanner.run_once() and scanner.run_once()
    row = scanner.rows()[0]
    assert row["phase"] == "draft"
    handoff = server.job_path(row["job_id"]).with_name("scan-events.json")
    saved = server.load_json(handoff)
    if damage == "invalid JSON":
        handoff.write_text("{")
    else:
        if damage == "candidates":
            saved["events"].clear()
        elif damage == "digest":
            saved["events"][0]["visual_check"]["status"] = "contradicted"
        elif damage == "evidence":
            saved["events"][0]["observations"].clear()
        elif damage == "visual check":
            saved["events"][0]["visual_check"] = None
        else:
            del saved["timings"]
        if damage != "digest":
            saved.pop("handoff_sha256", None)
            saved["handoff_sha256"] = scan.raw_sha256(saved)
        server.write_json(handoff, saved)

    previous_calls = len(fake.timeline)
    while scanner.run_once():
        pass

    assert scanner.rows()[0]["state"] == "done"
    assert [entry[0] for entry in fake.timeline[previous_calls:]] == ["look", "describe", "draft"]
    assert scanner.status()["schedule"]["session"]["draft"]["files"] == 1
    event, = server.read_job(row["job_id"])["result"]["events"]
    assert event["visual_check"]["status"] == "confirmed"
    server.close_device()


@needs_ffmpeg
def test_a_hailo_scan_restarted_with_v5_redoes_v4_detection_and_visual_checks(
    tmp_path, runtime, fake_hailo, manifest, monkeypatch,
):
    from conftest import V5_ONNX
    from test_hailo_backend import v4_manifest

    v4_hef = v4_manifest(manifest, tmp_path)
    monkeypatch.setenv("TRACEBRIEF_HAILO_DETECTOR", "detector_v4")
    fake, site, clock, scanner = hailo_scan(tmp_path, runtime, fake_hailo, manifest, monkeypatch)
    site["search_profile"] = "fast-v4"
    assert scanner.run_once() and scanner.run_once()
    row = scanner.rows()[0]
    assert row["phase"] == "draft"
    job_id = row["job_id"]
    output = server.job_path(job_id).parent / "vision-output.json"
    assert server.load_json(output)["model"]["sha256"] == hashlib.sha256(v4_hef.read_bytes()).hexdigest()

    server.close_device()
    monkeypatch.delenv("TRACEBRIEF_HAILO_DETECTOR")
    restarted = scan.Scanner({**site, "search_profile": "fast"}, runtime, clock=clock)
    previous_calls = len(fake.timeline)
    while restarted.run_once():
        pass

    row = restarted.rows()[0]
    assert row["state"] == "done" and row["job_id"] == job_id
    steps = [entry[0] for entry in fake.timeline[previous_calls:]]
    assert steps[0] == "detect" and steps.count("look") == 1
    job = server.read_job(job_id)
    result = job["result"]
    model = result["vision_model"]
    assert job["search_profile"]["id"] == result["search_profile"]["id"] == "fast"
    assert model["onnx_sha256"] == V5_ONNX
    assert model["sha256"] == result["device"]["hefs"]["detector"]["sha256"]
    assert result["events"][0]["visual_check"]["status"] == "confirmed"
    server.close_device()


def test_missing_detector_onnx_hash_leaves_scan_recordings_unclaimed(tmp_path, runtime, manifest, monkeypatch):
    value = json.loads(manifest.read_text(encoding="utf-8"))
    del value["models"]["detector"]["onnx_sha256"]
    manifest.write_text(json.dumps(value), encoding="utf-8")
    monkeypatch.setenv("TRACEBRIEF_BACKEND", "hailo")
    monkeypatch.setenv("TRACEBRIEF_HAILO_MANIFEST", str(manifest))
    monkeypatch.delenv("TRACEBRIEF_HAILO_DETECTOR", raising=False)
    site = make_site(tmp_path, stable_seconds=0, decode_workers=2)
    record(Path(site["watch"]) / "CAM01_20261104_221500.mp4")
    scanner = scan.Scanner(site, runtime, clock=Clock())
    scanner.poll()

    assert not scanner.run_once()
    row = scanner.rows()[0]
    assert (row["state"], row["job_id"], row["attempts"]) == ("queued", None, 0)
    assert "onnx_sha256" in scanner.status()["paused"]["reason"]


@needs_ffmpeg
def test_a_hailo_scan_with_several_decode_workers_finds_the_same_candidates_on_one_device(tmp_path, runtime, fake_hailo, manifest,
                                                                                            monkeypatch):
    files = ("CAM01_20261104_221500.mkv", "CAM02_20261104_230000.mkv", "CAM01_20261105_010000.mkv")
    fake, site, clock, scanner = hailo_scan(tmp_path, runtime, fake_hailo, manifest, monkeypatch, files)

    def detections(scanner):
        while scanner.run_once():
            pass
        assert all(r["state"] == "done" for r in scanner.rows()), [r["error"] for r in scanner.rows()]
        found = {}
        for row in scanner.rows():
            raw = server.load_json(server.job_path(row["job_id"]).parent / "vision-output.json")
            found[row["path"]] = [{"start_s": e["start_s"], "end_s": e["end_s"], "peak_s": e["peak_s"], "pairs": [x["pairs"] for x in e["evidence"]]}
                                  for e in raw["events"]]
        return found
    one = detections(scanner)
    monkeypatch.setattr(server, "RUNTIME", tmp_path / "runtime-3")
    parallel = scan.Scanner({**site, "decode_workers": 3}, tmp_path / "runtime-3", clock=clock)
    parallel.poll()
    assert detections(parallel) == one and all(one.values())
    assert len(fake.vdevices) == 1 and fake.overlaps == []  # one VDevice for the process; the detector never beside the VLM
    server.close_device()
