"""Overnight site scan: watch the NVR export folder, review every camera's footage, list last night's candidates.

The scanner polls the watch folder of a site file (site_config.py); there is no file-system event
dependency, so it behaves the same on Windows, Ubuntu and network shares. A file joins the queue
once its size and modification time have not changed for stable_seconds and ffprobe can read it.
The queue is a SQLite database in the runtime folder, so it survives a restart: a file that was
being processed resumes (detection from its last checkpoint, then the candidates not yet checked).

Each file becomes one ordinary review job, opened in the evidence-linked workspace, made by the
same steps as an upload: the compact detector (Fast search) on frames from the scan sampler
(sampling.py, scan_detect.py), grouping, the visual check and, overnight or on first open, the
draft, all on the backend TRACEBRIEF_BACKEND names. A device fault pauses the scan and leaves the
file queued; nothing moves to the CPU. When a file's review is complete, its candidates are ranked and
grouped into events (incidents.py: repeated candidates of one forklift become one event), the record's
event layer. Scanner.candidates() gathers one night's events and their candidates.

On the host CPU the files are taken one at a time through every step (process_file). On the UGen300
the scan runs in phases across the queue, because the detector and the VLM take turns on the device
(server.Phases): every queued file is detected first, its candidates and evidence frames saved as
on the CPU; then the visual check of every candidate waiting for one; then, when the site drafts
overnight, every draft. A phase starts only when no earlier phase has work left, so a recording that
arrives during the visual checks is detected next. Each file's phase is kept in the queue, so a
restart resumes at the phase boundary it reached (detection itself from its checkpoint).

    python -m tracebrief.scan --site config/site.json --until-idle   # process what is there, then exit
"""
from __future__ import annotations

import argparse
from concurrent.futures import CancelledError
from contextlib import closing, contextmanager, nullcontext
from datetime import datetime, timedelta
from functools import partial
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
import uuid

from . import device_guard, ground, ignore_zones, incidents, near_miss, record_chain, sampling, scan_detect, server, site_config, workers
from .hailo_backend import DeviceError

# About twice the measured detection time per one-hour file (2387 s / 16), and ample for a candidate draft.
DEVICE_STALL_SECONDS = 300
DEVICE_RETRY_SECONDS = 300  # after a device fault, try the device again this much later
UNREADABLE_POLLS = 20  # a stable file ffprobe still cannot read after this many polls fails
STATES = ("waiting", "queued", "processing", "done", "failed", "skipped", "missing")
VERDICTS = ("confirmed", "check-suggested", "unavailable")
# Orders of the morning list; the first is the default: severity (incidents.rank_key: the ranking tier, then the
# detector's confidence; without a floor calibration a moving forklift before a parked one), highest first.
SORTS = ("severity", "confidence", "time", "-time", "camera")
# Job id -> the file identity (scan_detect.file_identity) a detection made by this process started and ended with; the
# file's SHA-256 was read alongside that detection (scan_detect.StreamedHash). finish() takes it out again.
JUST_DETECTED: dict = {}
# Job start and inference observed in this process, retained across scan phases.
DEVICE_WORK: dict = {}
GROUND_FIELDS = ("distance_m", "distance_uncertain", "closing_mps", "ttc_s", "forklift_speed_mps")
SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, size INTEGER, mtime REAL, seen_at REAL, stable_since REAL,
    state TEXT NOT NULL, camera TEXT, camera_name TEXT, camera_zone TEXT, start TEXT, start_source TEXT, rule TEXT,
    night TEXT, duration REAL, job_id TEXT, backend TEXT, attempts INTEGER DEFAULT 0, unreadable INTEGER DEFAULT 0,
    error TEXT, note TEXT, queued_at REAL, started_at REAL, finished_at REAL, processing_s REAL, candidates INTEGER,
    stats TEXT, phase TEXT);
CREATE TABLE IF NOT EXISTS owner (id INTEGER PRIMARY KEY CHECK (id = 1), pid INTEGER, host TEXT, heartbeat REAL);
"""


class ScannerBusy(RuntimeError):
    """Another process is scanning this site with the same runtime folder."""


def scan_profile(site: dict) -> tuple[dict, dict]:
    """The site's search approach (Fast search by default) and its frozen settings at the site's sampling rate."""
    profiles = server.search_profiles()
    if profiles.get("reason"):
        raise DeviceError(profiles["reason"])
    profile = next((p for p in profiles["profiles"] if p["id"] == site["search_profile"]), None)
    if profile is None:
        raise ValueError(f"Search approach {site['search_profile']!r} is not available on this backend")
    settings = server.load_json(server.safe_file(server.ROOT / "config", profile["settings_file"]))
    if not isinstance(settings, dict) or settings.get("backend") != "compact-onnx":
        raise ValueError("The overnight scan runs the compact detector only; choose the Fast search (\"fast\")")
    return server.public_profile(profile), {**settings, "sample_fps": site["sample_fps"]}


def clock_label(iso: str) -> str:
    return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M")


def scan_source(row: dict, site: dict, job_id: str) -> dict:
    """The job's source record: camera, wall-clock start and where the file is."""
    where = " · ".join(x for x in (row.get("camera_zone"), "NVR export") if x)
    return {"name": f"{row['camera_name']} · {clock_label(row['start'])}", "source_label": f"{where} · {row['path']}",
            "video_url": f"/media/scan/{job_id}", "duration": row.get("duration"), "file": row["path"],
            "camera": row["camera"]}


def scan_record(row: dict, site: dict) -> dict:
    """result["scan"]: the camera, the recording's wall-clock start and how it was read, and the night."""
    return {"site": site["id"], "site_name": site["name"], "path": str(Path(site["watch"]) / row["path"]),
            "file": row["path"], "camera": row["camera"], "camera_name": row["camera_name"], "zone": row.get("camera_zone"),
            "start": row["start"], "start_source": row["start_source"], "rule": row.get("rule"), "night": row["night"],
            "drafts": site["drafts"]}


def at(start: str, seconds) -> str:
    return (datetime.fromisoformat(start) + timedelta(seconds=float(seconds or 0))).isoformat(timespec="seconds")


def decoded_frame(raw: dict):
    """normalize_vision's frame writer for scan records: the 960-pixel frames kept from decoding."""
    kept = {float(e["time_s"]): e["source_image"] for event in raw.get("events", []) for e in event.get("evidence", [])
            if e.get("source_image")}

    def frame(video, output, seconds):
        source = kept.get(float(seconds))
        if not source:
            raise FileNotFoundError(f"No decoded frame was kept at {seconds:g}s")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, output)
    return frame


def decoded_crop(raw: dict):
    """The visual check's crop maker for scan records: the crop cut from the decoded peak frame."""
    kept = {float(e["look_crop"]["time_s"]): e["look_crop"] for event in raw.get("events", [])
            for e in event.get("evidence", []) if e.get("look_crop")}

    def crop(video, seconds, region, output):
        entry = kept.get(float(seconds))
        if not entry or list(entry["region"]) != list(region):
            raise FileNotFoundError(f"No decoded crop was kept for {seconds:g}s")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(entry["path"], output)
        return output
    return crop


ACCEPT_MODES = ("object", "area")  # "ignore this object" (default) or "ignore this area"
STABLE_BOXES = 12  # per camera, the most stable "forklift" boxes the zone editor offers as objects


def model_sha256(settings: dict, device) -> str | None:
    """The SHA-256 of the detector that would run: the UGen300's detector HEF, or the ONNX file on the host CPU."""
    if device is not None:
        record = device.record() if callable(getattr(device, "record", None)) else {}
        return ((record.get("hefs") or {}).get("detector") or {}).get("sha256")
    model = settings.get("model_path") or os.environ.get("TRACEBRIEF_COMPACT_MODEL")
    if not model:
        return None
    model = Path(model).expanduser()
    model = model if model.is_absolute() else server.ROOT / model
    return workers.sha256(model) if model.is_file() else None


def detection_settings_key(settings: dict, site: dict, device, ignore: dict | None = None) -> dict:
    """The detector, search settings, decoding and ignore rules that produced the saved detection."""
    kept = {"settings": {k: v for k, v in settings.items() if k != "output_dir"},
            "decode": site.get("decode"), "hwaccel": site.get("hwaccel"), "sample_fps": site.get("sample_fps")}
    if ignore and ignore.get("zones"):  # without zones the key is the one made before ignore zones existed
        kept["ignore"] = ignore_zones.digest(ignore["zones"])
    if ignore and ignore.get("objects"):  # likewise without ignore objects
        kept["ignore_objects"] = ignore_zones.digest(ignore["objects"])
    return {"settings_sha256": hashlib.sha256(json.dumps(kept, sort_keys=True, default=str).encode("utf-8")).hexdigest(),
            "model_sha256": model_sha256(settings, device)}


def detection_key(path: Path, settings: dict, site: dict, device, ignore: dict | None = None) -> dict:
    """A saved detection also belongs to one recording."""
    return {"file": scan_detect.file_identity(path), **detection_settings_key(settings, site, device, ignore)}


class DetectionIntegrityError(ValueError):
    """A readable detection whose candidate list could not be verified."""


def load_detection(output: Path) -> dict:
    try:
        raw = server.load_json(output)
    except (FileNotFoundError, ValueError):  # missing or interrupted write
        return {}
    if not isinstance(raw, dict):
        return {}
    if scan_detect.verified_candidates(raw, "events"):
        return raw
    if "candidate_integrity" not in raw:
        # Older output is reusable if the independently saved handoff pins its full contents.
        try:
            handoff = server.load_json(output.with_name("scan-events.json"))
        except (OSError, ValueError):
            handoff = None
        if isinstance(handoff, dict) and handoff.get("raw_sha256") == raw_sha256(raw):
            return raw
    # Force fresh detection rather than regenerating the output from its terminal checkpoint.
    (output.parent / "vision" / scan_detect.STATE).unlink(missing_ok=True)
    output.unlink(missing_ok=True)
    raise DetectionIntegrityError("Saved detection failed its candidate integrity check.")


def raw_sha256(raw: dict) -> str:
    """A digest of a detection record, so candidates saved from it are not reused with another one."""
    return hashlib.sha256(json.dumps(raw, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def detect(job_id: str, path: Path, directory: Path, settings: dict, site: dict, label: str, device, ignore: dict | None = None, *, progress=None) -> dict:
    """The detection stage of one file: a finished record made for this file, settings, zones and detector, else the scan detector.

    ignore: the camera's ignore zones and objects ({"camera", "zones", "objects"}, camera_ignore), applied before the pair rule.
    """
    output = directory / "vision-output.json"
    identity = scan_detect.file_identity(path)
    key = detection_key(path, settings, site, device, ignore)
    JUST_DETECTED.pop(job_id, None)  # set again below only when the file is detected (and hashed) now
    stamp = file_stamp(path, identity)  # as the detection starts: a replacement during it changes the file ID or ctime
    try:
        raw = load_detection(output)
    except DetectionIntegrityError:
        raw = {}
    if raw.get("cache_key") == key:
        return raw
    info = sampling.probe(path)
    decode_plan = {**sampling.plan(info, sampling.keyframes(path), site["sample_fps"], site["decode"]),
                   "info": info, "threads": site["decode_threads"]}
    decode_plan["hwaccel"], decode_plan["hwaccel_reason"] = sampling.choose_decoder(path, info, decode_plan, site["hwaccel"])
    settings = {**settings, "output_dir": str(directory / "vision")}
    request = directory / "vision-input.json"
    server.write_json(request, {"path": str(path), "settings": settings, "plan": decode_plan,
                                **({"ignore": ignore} if ignore and (ignore.get("zones") or ignore.get("objects")) else {})})
    expected = server.vision_estimate(settings, info.get("duration"))
    path_name = sampling.decode_path(decode_plan["mode"], decode_plan["hwaccel"])  # shown in the scan status while it runs
    if device is not None:
        from . import hailo_backend
        with server.ticking(job_id, 10, 69, expected, f"Scanning {label} on the UGen300 · decode: {path_name}"):
            raw = scan_detect.analyze_file(path, settings, decode_plan, scan_detect.DeviceDetector(device, settings), ignore,
                                           progress=progress)
        raw["implementation"] = implementation(hailo_backend)
    else:
        raw = server.run_vision_process(job_id, directory, "scan_worker.py", request, output, expected,
                                        lambda elapsed: f"Scanning {label} · decode: {path_name} · {int(elapsed)}s elapsed")
    JUST_DETECTED[job_id] = stamp
    raw["file"], raw["cache_key"] = identity, key
    if device is None:
        raw["candidate_integrity"] = scan_detect.candidate_integrity(raw.get("events", []))
    server.write_json(output, raw)
    return raw


def implementation(*extra) -> dict:
    """SHA-256 of the code that made a scan record, as vision_worker.py records vision_sha256."""
    modules = [("scan_sha256", scan_detect), ("sampling_sha256", sampling)] + [("backend_sha256", m) for m in extra]
    return {name: workers.sha256(module.__file__) for name, module in modules}


def camera_ignore(site: dict, camera_id: str) -> dict | None:
    """The camera's ignore zones and ignore objects from the site file (a site decision; see ignore_zones.py), or None.

    {"camera", "zones"} plus "objects" only when the camera has some, so a camera with zones only is keyed as before."""
    entry = site["cameras"].get(camera_id) or {}
    zones, objects = entry.get("ignore") or [], entry.get("ignore_objects") or []
    if not zones and not objects:
        return None
    return {"camera": camera_id, "zones": zones, **({"objects": objects} if objects else {})}


def file_job(job_id: str, row: dict, site: dict) -> dict:
    """What every step of one file's review uses: the file, the job folder, the search approach and settings, the
    job's source and scan records and a label; the queued job record is written the first time."""
    profile, settings = scan_profile(site)
    source, meta = scan_source(row, site, job_id), scan_record(row, site)
    if not server.job_path(job_id).is_file():
        server.write_json(server.job_path(job_id), {
            "id": job_id, "status": "queued", "progress": 0, "message": "Queued for the overnight scan", "created_at": server.now(),
            "source": source, "requested_vision_settings": settings, "search_profile": profile, "scan": meta})
    return {"path": Path(site["watch"]) / row["path"], "directory": server.job_path(job_id).parent, "profile": profile,
            "settings": settings, "source": source, "meta": meta, "ignore": camera_ignore(site, row["camera"]),
            "label": f"{row['camera_name']} {datetime.fromisoformat(row['start']).strftime('%H:%M')}"}


class ScanStalled(DeviceError):
    """The watchdog has already recorded this device fault."""


@contextmanager
def recorded_failure(job_id: str, started: float):
    """Record the job as failed and raise again; a DeviceError (UGen300 fault) also releases the device."""
    token = None
    if server.backend() == "hailo":
        from .device_pipeline import on_inference_completed
        work = DEVICE_WORK.setdefault(job_id, {"started": started, "inferred": False})

        def completed_inference():
            work["inferred"] = True

        token = on_inference_completed.set(completed_inference)
    try:
        yield
    except Exception as exc:
        DEVICE_WORK.pop(job_id, None)
        if isinstance(exc, DeviceError):
            if not isinstance(exc, ScanStalled):
                server.note_fault(exc)
            server.close_device()  # the next attempt reloads the device
        server.update_job(job_id, status="failed", progress=0, message=str(exc), error=str(exc))
        raise
    finally:
        if token is not None:
            on_inference_completed.reset(token)


def valid_handoff(saved, digest: str, count: int, checked: bool) -> bool:
    if not isinstance(saved, dict) or saved.get("raw_sha256") != digest:
        return False
    if saved.get("handoff_sha256") != raw_sha256({key: value for key, value in saved.items() if key != "handoff_sha256"}):
        return False
    events, timings = saved.get("events"), saved.get("timings")
    if not isinstance(events, list) or len(events) != count or not isinstance(timings, list):
        return False
    if any(not isinstance(entry, dict) or not isinstance(entry.get("id"), str)
           or any(type(entry[key]) not in (int, float) for key in ("visual_check_s", "draft_s") if key in entry)
           for entry in timings):
        return False
    by_id = {entry["id"]: entry for entry in timings}
    # normalize_vision assigns one sequential event ID per detection candidate.
    for index, event in enumerate(events, 1):
        if not isinstance(event, dict) or event.get("id") != f"event-{index:03d}":
            return False
        observations = event.get("observations")
        if not isinstance(observations, list) or not observations or not all(isinstance(o, dict) for o in observations):
            return False
        times = by_id.get(event["id"], {})
        if checked or "visual_check" in event or "generation_method" in event:
            if not isinstance(event.get("visual_check"), dict) or "visual_check_s" not in times:
                return False
        if "generation_method" in event and "draft_s" not in times:
            return False
    return True


def candidate_events(job_id: str, raw: dict, job: dict, *, checked: bool = False) -> tuple:
    """The file's candidates with their evidence frames, the step times so far and a function that saves both.

    After a restart between candidates or phases, the saved ones are kept with what was already done,
    but only when the saved candidates match this detection record.
    """
    saved_path = job["directory"] / "scan-events.json"
    digest = raw_sha256(raw)
    try:
        saved = server.load_json(saved_path)
    except (FileNotFoundError, ValueError):
        saved = None
    if valid_handoff(saved, digest, len(raw.get("events", [])), checked):
        events, timings = saved["events"], saved["timings"]
    else:
        events, timings = server.normalize_vision(raw, job_id, job["path"], frame=decoded_frame(raw)), []

    def save(current):
        payload = {"raw_sha256": digest, "events": current, "timings": timings}
        server.write_json(saved_path, {**payload, "handoff_sha256": raw_sha256(payload)})
    save(events)
    return events, timings, save


def observations(directory: Path, raw: dict):
    """The recording's sampled frames the scan saved (scan_detect.OBSERVATIONS, one gzip member per checkpoint), or None."""
    path = directory / "vision" / Path(raw.get("observations_file") or scan_detect.OBSERVATIONS).name
    if not path.is_file():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def event_layer(raw: dict, events: list, row: dict, site: dict, directory: Path) -> dict:
    """The record's event layer: every candidate ranked and the candidates grouped into events (incidents.build).

    With the camera's floor calibration (site file, cameras.<id>.ground) the ranking also has the
    approximate distance, closing speed and time to contact; the block used is kept in the layer.
    """
    video = raw.get("video") or {}
    block = (site["cameras"].get(row["camera"]) or {}).get("ground")
    calibration = None
    if block and video.get("width") and video.get("height"):
        calibration = ground.Calibration(block, video["width"], video["height"])
    layer = incidents.build(events, observations(directory, raw), calibration)
    layer["implementation"] = {"incidents_sha256": workers.sha256(incidents.__file__), "ground_sha256": workers.sha256(ground.__file__)}
    if calibration is not None:
        layer["ground"] = {"camera": row["camera"], "video_size": [video["width"], video["height"]], **block}
    return layer


def file_stamp(path: Path, identity: dict | None = None) -> dict | None:
    """The file identity plus what a replacement under the same name, size and modification time still changes: the
    file's ID (inode, or the NTFS file index) and device, and its ctime (inode change; creation time on Windows)."""
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return {**(identity or scan_detect.file_identity(Path(path))), "ino": stat.st_ino, "dev": stat.st_dev, "ctime_ns": stat.st_ctime_ns}


def finish(job_id: str, row: dict, site: dict, job: dict, raw: dict, events: list, timings: list, device, detection_s: float,
           started: float, phases=None, immediate: bool = False) -> dict:
    """Complete one file's review job; returns the file's summary for the queue. started: time.monotonic() at its start.

    The file is hashed again first: a recording replaced after its detection fails here, its saved detection
    and candidates removed, rather than its old candidates being anchored to the new file's hash. The one
    exception is immediate (the file had no candidates, so nothing ran since its detection) when this process
    made that detection, hashing the file as it read it, and the file's size and modification time are still
    the ones the detection started and ended with: a second read would only hash the same bytes again.
    """
    streamed = (raw.get("video") or {}).get("sha256")
    detected = JUST_DETECTED.pop(job_id, None)
    hashed = immediate and detected is not None and file_stamp(job["path"]) == detected
    if record_chain.is_sha256(streamed) and not hashed and workers.sha256(job["path"]) != streamed:
        for name in ("vision-output.json", "scan-events.json"):
            (job["directory"] / name).unlink(missing_ok=True)
        raise ValueError(f"{row['path']} changed while it was scanned: its SHA-256 is no longer the one the detector read. "
                         "Its detection was discarded; it is scanned again when it is queued again.")
    for event in events:
        event["wall_clock"] = {key: at(row["start"], event[key]) for key in ("start", "end", "peak")}
    layer = event_layer(raw, events, row, site, job["directory"])  # gives each candidate its "ranking"
    result = server.build_result(job_id, raw, events, job["source"], job["path"], job["settings"], job["profile"], device, started)
    result["incidents"] = layer
    if raw.get("ignore"):  # the camera's ignore zones and what they dropped, under the header hash
        result["ignore"] = raw["ignore"]
    files = record_chain.side_files(job["directory"])  # the detections behind the event layer, under the header hash
    if files:
        result["side_files"] = files
    vision, video = raw.get("timing", {}), raw.get("video", {})
    stages = {"detection_s": round(detection_s, 3), **{key: vision.get(key) for key in (
                  "decode_wait_s", "decode_cpu_s", "inference_s", "detector_s", "evidence_s", "hash_s", "model_load_s")},
              "sampled_frames": vision.get("sampled_frames"),
              "visual_check_s": round(sum(t.get("visual_check_s", 0) for t in timings), 3),
              "draft_s": round(sum(t.get("draft_s", 0) for t in timings), 3), "candidates": timings,
              "total_s": round(time.monotonic() - started, 3)}
    extra = {}
    if phases is not None:
        stages["phases"] = phases.done
        result["schedule"] = phases.record()
        extra["phase"] = "done"
    result["scan"] = {**job["meta"], "sampling": raw.get("sampling", {}), "timing": stages}
    result["drafts_pending"] = bool(events) and site["drafts"] != "overnight"
    record_chain.start(result, server.now())  # anchored with the camera and wall-clock start of the recording
    rows = layer["counts"]["events"]
    message = (f"Overnight scan complete: {len(events)} candidate{'s' if len(events) != 1 else ''} in {rows} "
               f"event{'s' if rows != 1 else ''}. Review each observation before approval.")
    server.update_job(job_id, status="completed", progress=100, message=message, result=result, **extra)
    work = DEVICE_WORK.pop(job_id, None)
    if device is not None and work and work["inferred"]:
        server.device_job_done(work["started"])
    dropped = (raw.get("ignore") or {}).get("dropped")
    return {"candidates": len(events), "footage_s": video.get("duration_s"), "processing_s": stages["total_s"],
            "stats": {**stages, "backend": result["backend"], "sampling": raw.get("sampling", {}),
                      "verdicts": verdict_counts(events), "events": rows, **({"ignored": dropped} if dropped else {})}}


def process_file(job_id: str, row: dict, site: dict) -> dict:
    """One NVR file as a review job, every step at once; returns the file's summary for the queue.

    Raises after recording the job as failed; a DeviceError (UGen300 fault) also releases the device.
    """
    started = time.monotonic()
    job = file_job(job_id, row, site)
    path, label = job["path"], job["label"]
    device = None
    with recorded_failure(job_id, started):
        if server.backend() == "hailo":
            server.update_job(job_id, status="running", progress=2, message="Loading the UGen300 models", error=None)
            device = server.device_runtime()
        server.update_job(job_id, status="running", progress=5, message=f"Scanning {label}", error=None)
        if not path.is_file():
            raise FileNotFoundError(f"{row['path']} is no longer in the watch folder")
        tick = time.monotonic()
        raw = detect(job_id, path, job["directory"], job["settings"], site, label, device, ignore=job["ignore"])
        detection_s = time.monotonic() - tick
        server.update_job(job_id, progress=70, message="Building observations and linked frames")
        events, timings, save = candidate_events(job_id, raw, job)
        video = raw.get("video", {})
        server.review_candidates(job_id, events, path, (int(video.get("width", 0)), int(video.get("height", 0))), job["directory"],
                                 device, crop=decoded_crop(raw), draft=site["drafts"] == "overnight", saved=save, timings=timings)
        return finish(job_id, row, site, job, raw, events, timings, device, detection_s, started, immediate=not events)


# The UGen300 scan, in phases across the queue (see the module docstring)

def device_phases(job_id: str):
    """The device and the phases this file's job has already run (from its job record, so they survive a restart)."""
    device = server.device_runtime()
    return device, server.Phases(job_id, device, server.read_job(job_id).get("phases"))


def detection_phase(job_id: str, row: dict, site: dict, *, watch=None) -> dict:
    """Detect one file on the UGen300 and save its candidates; its next phase is the visual check ("done" without candidates)."""
    started = time.monotonic()
    job = file_job(job_id, row, site)
    with recorded_failure(job_id, started):
        server.update_job(job_id, status="running", progress=2, message="Loading the UGen300 models", error=None,
                          search_profile=job["profile"], requested_vision_settings=job["settings"])
        device, phases = device_phases(job_id)
        server.update_job(job_id, progress=5, message=f"Scanning {job['label']}")
        if not job["path"].is_file():
            raise FileNotFoundError(f"{row['path']} is no longer in the watch folder")
        with phases.run("detection") as entry:
            with watch(job_id, "detection") if watch else nullcontext() as progress:
                raw = detect(job_id, job["path"], job["directory"], job["settings"], site, job["label"], device,
                             ignore=job["ignore"], progress=progress)
            server.update_job(job_id, progress=70, message="Building observations and linked frames")
            events, timings, _ = candidate_events(job_id, raw, job)
            entry.update(sampled_frames=raw.get("timing", {}).get("sampled_frames"), candidates=len(events))
        if not events:
            return {**finish(job_id, row, site, job, raw, events, timings, device, phases.seconds("detection"),
                             time.monotonic() - phases.total(), phases, immediate=True), "phase": "done"}
        server.update_job(job_id, status="queued", phase="visual_check", progress=70,
                          message=f"Detected {len(events)} candidate{'s' if len(events) != 1 else ''}; the visual checks start "
                                  "once every queued recording has been scanned")
        return {"phase": "visual_check", "candidates": len(events)}


def review_phase(job_id: str, row: dict, site: dict, step: str, *, watch=None) -> dict:
    """The visual checks ("visual_check") or the drafts ("draft") of every candidate of one file on the UGen300."""
    started = time.monotonic()
    job = file_job(job_id, row, site)
    with recorded_failure(job_id, started):
        server.update_job(job_id, status="running", error=None,
                          message=f"{'Visual checks' if step == 'visual_check' else 'Drafts'} of {job['label']} on the UGen300")
        device, phases = device_phases(job_id)
        output = job["directory"] / "vision-output.json"
        retry_reason = "Detection configuration changed."
        try:
            raw = load_detection(output)
        except DetectionIntegrityError as exc:
            raw, retry_reason = {}, str(exc)
        key = detection_settings_key(job["settings"], site, device, job["ignore"])
        saved_key, model = raw.get("cache_key") or {}, raw.get("model") or {}
        if (saved_key.get("settings_sha256") != key["settings_sha256"]
                or model.get("sha256") != key["model_sha256"]
                or model.get("onnx_sha256") != device.models["detector"]["onnx_sha256"]):
            output.unlink(missing_ok=True)
            (job["directory"] / "scan-events.json").unlink(missing_ok=True)
            server.update_job(job_id, status="queued", phase="detection", phases={}, progress=0,
                              message=f"{retry_reason} Queued to scan again.")
            return {"phase": "detection"}
        events, timings, save = candidate_events(job_id, raw, job, checked=step == "draft")
        if step == "draft" and any("visual_check" not in event for event in events):
            server.update_job(job_id, status="queued", phase="visual_check", progress=70,
                              message="Visual checks need to be repeated before drafting.")
            return {"phase": "visual_check", "candidates": len(events)}
        video = raw.get("video", {})
        with watch(job_id, step) if watch else nullcontext() as progress:
            def save_step(current):
                if progress:
                    progress()
                save(current)

            # With the opt-in follow-up describe, describe right after the verdict.
            server.review_candidates(job_id, events, job["path"], (int(video.get("width", 0)), int(video.get("height", 0))),
                                     job["directory"], device, crop=decoded_crop(raw), saved=save_step, timings=timings,
                                     steps=(step,), phases=phases,
                                     describe=server.describe_follow_up() and site["drafts"] == "overnight")
        if step == "visual_check" and site["drafts"] == "overnight":
            server.update_job(job_id, status="queued", phase="draft", progress=85,
                              message="Visual checks done; the drafts start once every candidate of the night has been checked")
            return {"phase": "draft", "candidates": len(events)}
        return {**finish(job_id, row, site, job, raw, events, timings, device, phases.seconds("detection"),
                         time.monotonic() - phases.total(), phases), "phase": "done"}


def check_phase(job_id: str, row: dict, site: dict, *, watch=None) -> dict:
    return review_phase(job_id, row, site, "visual_check", watch=watch)


def draft_phase(job_id: str, row: dict, site: dict, *, watch=None) -> dict:
    return review_phase(job_id, row, site, "draft", watch=watch)


DEVICE_PHASES = {"detection": detection_phase, "visual_check": check_phase, "draft": draft_phase}


def verdict(event: dict) -> str:
    status = (event.get("visual_check") or {}).get("status")
    return status if status in VERDICTS else "unavailable"


def verdict_counts(events) -> dict:
    counts = {key: 0 for key in VERDICTS}
    for event in events:
        counts[verdict(event)] += 1
    return counts


class Scanner:
    """The scan of one site: the persistent queue, the polling loop, its status and the morning list.

    process(job_id, row, site) reviews one file (process_file) on the host CPU; on the UGen300,
    phases[name](job_id, row, site) runs one phase of one file (DEVICE_PHASES) and returns its next
    phase ("done" with the file's summary). submit(function, *args) runs either on the server's
    analysis pool so scans and uploads take turns, or here when None.
    """

    def __init__(self, site: dict, runtime: Path, process=None, submit=None, device_state=None, clock=time.time, phases=None):
        self.site, self.process, self.submit, self.device_state, self.clock = site, process or process_file, submit, device_state, clock
        self.phases = phases or {name: partial(run, watch=self.watch_progress) for name, run in DEVICE_PHASES.items()}
        self.db_path = Path(runtime) / "scan" / site["id"] / "queue.sqlite3"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.stop_event, self.thread = threading.Event(), None
        self.current, self.paused, self.note = None, None, None
        self.watchdog_pause, self.active_stalls = None, set()
        self.stall_seconds = DEVICE_STALL_SECONDS
        if self.phased():
            self.stall_seconds = float(os.environ.get("TRACEBRIEF_SCAN_STALL_SECONDS", DEVICE_STALL_SECONDS))
            if not math.isfinite(self.stall_seconds) or not 0 < self.stall_seconds <= threading.TIMEOUT_MAX:
                raise ValueError("TRACEBRIEF_SCAN_STALL_SECONDS must be a positive, finite number of seconds")
        # processing_s sums each file's own time; elapsed_s is the wall time the scan worked (files side by side count once).
        self.session = {"since": server.now(), "files": 0, "footage_s": 0.0, "processing_s": 0.0, "candidates": 0, "elapsed_s": 0.0}
        self.phase_session = {name: {"files": 0, "seconds": 0.0} for name in server.PHASES}
        self.cache, self.lock, self.static_cache = {}, threading.Lock(), {}
        self.renew_seconds = max(1.0, max(5, site["poll_seconds"]) / 3)  # the claim lapses after 3 x max(5, poll) seconds
        with self.db() as db:
            db.executescript(SCHEMA)
            if "phase" not in {column[1] for column in db.execute("PRAGMA table_info(files)")}:
                db.execute("ALTER TABLE files ADD COLUMN phase TEXT")  # a queue made before the phased device scan

    @contextmanager
    def db(self):
        """One connection per use, committed on success: safe from the scan thread and the HTTP threads alike."""
        with closing(sqlite3.connect(self.db_path, timeout=30)) as connection:
            connection.row_factory = sqlite3.Row
            with connection:
                yield connection

    def rows(self, where: str = "1", *args) -> list[dict]:
        with self.db() as db:
            return [dict(r) for r in db.execute(f"SELECT * FROM files WHERE {where} ORDER BY night, start, camera, path", args)]

    def update(self, row_id: int, **values):
        with self.db() as db:
            db.execute(f"UPDATE files SET {', '.join(f'{k} = ?' for k in values)} WHERE id = ?", (*values.values(), row_id))

    # The queue

    def claim(self):
        """Become the scanner of this site; another live process (heartbeat within three polls) keeps it."""
        me = (os.getpid(), socket.gethostname())
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            now = self.clock()
            owner = db.execute("SELECT * FROM owner WHERE id = 1").fetchone()
            if owner and (owner["pid"], owner["host"]) != me and now - owner["heartbeat"] < 3 * max(5, self.site["poll_seconds"]):
                raise ScannerBusy(f"Process {owner['pid']} on {owner['host']} is already scanning site {self.site['id']}; "
                                  "stop it or use another TRACEBRIEF_RUNTIME.")
            db.execute("INSERT OR REPLACE INTO owner (id, pid, host, heartbeat) VALUES (1, ?, ?, ?)", (*me, now))

    def heartbeat(self):
        """Renew this process's claim on the site."""
        with self.db() as db:
            db.execute("UPDATE owner SET heartbeat = ? WHERE id = 1 AND pid = ? AND host = ?",
                       (self.clock(), os.getpid(), socket.gethostname()))

    @contextmanager
    def leased(self):
        """Keep the claim on the site fresh while one file or phase is processed, however long it takes, so no
        other process takes the site over from a scanner that is busy rather than gone."""
        stop = threading.Event()

        def renew():
            while not stop.wait(self.renew_seconds):
                try:
                    self.heartbeat()
                except sqlite3.Error:
                    traceback.print_exc()
        thread = threading.Thread(target=renew, daemon=True, name="tracebrief-scan-lease")
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()

    def poll(self) -> int:
        """Record new and changed files and queue those stable for stable_seconds; returns how many were queued."""
        self.claim()
        watch, now = Path(self.site["watch"]), self.clock()
        if not watch.is_dir():
            self.note = f"Watch folder not found: {watch}"
            return 0
        self.note = None
        seen, root, folders, outside = {}, watch.resolve(), {}, 0

        def inside(path: Path) -> bool:
            """Whether a file, with every link (or Windows junction) on its way followed, is still in the watch folder."""
            try:
                if path.parent not in folders:  # resolved once per folder and poll
                    folders[path.parent] = path.parent.resolve().is_relative_to(root)
                return folders[path.parent] and (not path.is_symlink() or path.resolve().is_relative_to(root))
            except RuntimeError:  # a link loop
                return False

        for path in sorted(watch.rglob("*")):
            if path.suffix.lower() in site_config.VIDEO_SUFFIXES and not path.name.startswith("."):
                try:
                    if path.is_file():
                        if not inside(path):
                            outside += 1
                            continue
                        stat = path.stat()
                        seen[path.relative_to(watch).as_posix()] = (stat.st_size, stat.st_mtime)
                except OSError:
                    continue
        if outside:
            self.note = f"Skipped {outside} file{'s' if outside != 1 else ''} that link outside the watch folder"
        known = {row["path"]: row for row in self.rows()}
        stable = []
        with self.db() as db:
            for relative, row in known.items():
                if row["state"] == "waiting" and relative not in seen:  # deleted or moved before it settled
                    db.execute("UPDATE files SET state = 'missing', note = 'no longer in the watch folder' WHERE id = ?", (row["id"],))
            for relative, (size, mtime) in seen.items():
                row = known.get(relative)
                if row is None:
                    db.execute("INSERT INTO files (path, size, mtime, seen_at, stable_since, state) VALUES (?, ?, ?, ?, ?, 'waiting')",
                               (relative, size, mtime, now, now))
                elif (row["size"], row["mtime"]) != (size, mtime):
                    if row["state"] != "processing":  # a file rewritten while it is processed is caught when it finishes
                        note = (f"changed after it was scanned (job {row['job_id']}); scanned again" if row["state"] == "done" else
                                None if row["state"] == "missing" else row["note"])
                        db.execute("UPDATE files SET size = ?, mtime = ?, stable_since = ?, state = 'waiting', job_id = NULL, "
                                   "backend = NULL, error = NULL, note = ? WHERE id = ?", (size, mtime, now, note, row["id"]))
                elif row["state"] == "missing":  # back in the folder: it settles again
                    db.execute("UPDATE files SET state = 'waiting', stable_since = ?, note = NULL WHERE id = ?", (now, row["id"]))
                elif row["state"] == "waiting" and now - row["stable_since"] >= self.site["stable_seconds"]:
                    stable.append(row)
        queued = 0
        for row in stable:
            path = watch / row["path"]
            try:
                info = sampling.probe(path)
            except ValueError as exc:  # an MP4 still being written has no index yet
                if row["unreadable"] + 1 >= UNREADABLE_POLLS:
                    self.update(row["id"], state="failed", error=f"ffprobe cannot read it: {exc}", unreadable=row["unreadable"] + 1)
                else:
                    self.update(row["id"], unreadable=row["unreadable"] + 1, note=f"not readable yet: {exc}")
                continue
            placed = site_config.identify(row["path"], self.site, info, row["mtime"])
            fields = {k: placed[k] for k in ("camera", "camera_name", "camera_zone", "start", "start_source", "rule", "night", "duration")}
            if placed["night"] is None:
                self.update(row["id"], state="skipped", note="recorded outside the scan window", **fields)
            else:
                self.update(row["id"], state="queued", queued_at=now, note=None, **fields)
                queued += 1
        return queued

    def next_row(self) -> dict | None:
        """An interrupted file first (it resumes), then the oldest queued recording."""
        for state in ("processing", "queued"):
            rows = self.rows("state = ?", state)
            if rows:
                return rows[0]
        return None

    def run(self, function, *args):
        return self.submit(self.timed, function, *args).result() if self.submit else self.timed(function, *args)

    def timed(self, function, *args):
        """function(*args), its wall time added to the session's elapsed_s (not the time it waited for the pool)."""
        tick = time.perf_counter()
        try:
            return function(*args)
        finally:
            self.session["elapsed_s"] += time.perf_counter() - tick

    def phased(self) -> bool:
        """The device-aware scan: on the UGen300 the queue is reviewed in phases (see the module docstring)."""
        return server.backend() == "hailo"

    @contextmanager
    def watch_progress(self, job_id: str, phase: str):
        """Watch a phase after device_runtime returned. UI ticks and the queue lease are not progress."""
        seconds = self.stall_seconds
        condition = threading.Condition()
        deadline = time.monotonic() + seconds
        stopped, reason = False, None

        def expire():
            nonlocal reason
            reason = (f"UGen300 {phase.replace('_', ' ')} made no progress for {seconds:g} seconds. "
                      "Restart TraceBrief to resume the scan. If the device is missing, replug its USB-C cable first.")
            server.note_fault(ScanStalled(reason))
            server.update_job(job_id, status="failed", progress=0, message=reason, error=reason, scan_stalled=True)
            with self.lock:
                self.active_stalls.add(job_id)
                self.watchdog_pause = {"reason": reason, "since": server.now(), "until": None}

        def progress():
            nonlocal deadline
            with condition:
                now = time.monotonic()
                if not reason and now >= deadline:
                    expire()  # the worker can regain the GIL before the watchdog thread does
                if reason:
                    raise ScanStalled(reason)
                deadline = now + seconds
                condition.notify()

        def watch():
            with condition:
                while not stopped and not reason:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        expire()
                        return
                    condition.wait(remaining)

        thread = threading.Thread(target=watch, daemon=True, name="tracebrief-scan-watchdog")
        thread.start()
        try:
            yield progress
        finally:
            with condition:
                stopped = True
                condition.notify()
            thread.join()
            if reason:
                with self.lock:
                    self.active_stalls.discard(job_id)
                pending = sys.exc_info()[1]
                if pending is None or isinstance(pending, Exception):
                    raise ScanStalled(reason)

    def run_once(self) -> bool:
        """Poll, then review the next file (on the UGen300: run the next phase of one file); True when work was done."""
        self.poll()
        if self.watchdog_pause or (self.paused and self.clock() < self.paused["until"]):
            return False
        if self.phased():
            return self.run_phase()
        row = self.next_row()
        if row is None:
            return False
        selected = server.backend()
        job_id, note = row["job_id"], row["note"]
        if job_id and row["backend"] not in (None, selected):
            # Never mix backends in one review: the partial work of the other backend is left as it was.
            note = f"restarted on {selected}; the partial {row['backend']} review {job_id} was set aside"
            job_id = None
        job_id = job_id or uuid.uuid4().hex[:16]
        self.update(row["id"], state="processing", phase=None, job_id=job_id, backend=selected, started_at=self.clock(), note=note,
                    error=None)
        row = {**row, "job_id": job_id}
        self.current = {"file": row["path"], "camera": row["camera"], "camera_name": row["camera_name"], "start": row["start"],
                        "job": job_id, "started_at": server.now()}
        try:
            with self.leased():
                summary = self.run(self.process, job_id, row, self.site)
        except CancelledError:  # the server is shutting down; the file resumes at the next start
            self.update(row["id"], state="queued")
            return False
        except DeviceError as exc:
            # Not the file's fault: it stays queued, and the scan waits for the device rather than use the CPU.
            self.update(row["id"], state="queued", error=str(exc))
            self.paused = {"reason": str(exc), "since": server.now(), "until": self.clock() + DEVICE_RETRY_SECONDS}
            return False
        except Exception as exc:
            traceback.print_exc()
            self.update(row["id"], state="failed", error=f"{type(exc).__name__}: {exc}", attempts=row["attempts"] + 1,
                        finished_at=self.clock())
        else:
            self.paused = None
            self.done(row, summary)
        finally:
            self.current = None
        return True

    def done(self, row: dict, summary: dict):
        """Record a finished file in the queue and the session totals."""
        self.update(row["id"], state="done", phase=None, finished_at=self.clock(), processing_s=summary["processing_s"],
                    candidates=summary["candidates"], stats=json.dumps(summary["stats"]), duration=summary["footage_s"] or row["duration"])
        for key, value in (("files", 1), ("footage_s", summary["footage_s"] or 0), ("processing_s", summary["processing_s"]),
                           ("candidates", summary["candidates"])):
            self.session[key] += value

    # The UGen300 scan, in phases

    def next_step(self):
        """(phase, row) of the earliest phase with work, oldest recording first, or None.

        Detection comes first (a file interrupted in it, then the queued ones), then the visual checks,
        then the drafts: a phase starts only when no earlier phase has work left.
        """
        rows = self.rows("state = 'processing' AND (phase IS NULL OR phase = 'detection')") or self.rows("state = 'queued'")
        if rows:
            return "detection", rows[0]
        for phase in server.PHASES[1:]:
            rows = self.rows("state = 'processing' AND phase = ?", phase)
            if rows:
                return phase, rows[0]
        return None

    def run_phase(self) -> bool:
        """Run the next phase of one file on the UGen300; True when one ran (done, moved on or failed).

        With decode_workers above 1 the detection phase instead takes several files at once (detect_concurrently)."""
        step = self.next_step()
        if step is None:
            return False
        phase, row = step
        try:
            scan_profile(self.site)
        except (DeviceError, ValueError) as exc:
            self.paused = {"reason": str(exc), "since": server.now(), "until": self.clock() + DEVICE_RETRY_SECONDS}
            return False
        if phase == "detection" and self.site.get("decode_workers", 1) > 1:
            return self.run_detections()
        phase, row = self.begin_phase(phase, row)
        tick = time.perf_counter()
        try:
            with self.leased():
                outcome = self.run(self.phases[phase], row["job_id"], row, self.site)
        except BaseException as exc:  # recorded by settle_phase; anything that is not an Exception is raised again there
            outcome = exc
        try:
            return self.settle_phase(phase, row, tick, outcome)
        finally:
            self.current = None

    def begin_phase(self, phase: str, row: dict) -> tuple[str, dict]:
        """Mark one file as processing in a phase on the UGen300; returns (phase, row with its job)."""
        job_id, note = row["job_id"], row["note"]
        if job_id and row["backend"] not in (None, "hailo"):
            # Never mix backends in one review: the partial work of the other backend is left as it was.
            note = f"restarted on hailo; the partial {row['backend']} review {job_id} was set aside"
            job_id, phase = None, "detection"
        resumed = row["state"] == "processing" and job_id is not None and row["started_at"]
        job_id = job_id or uuid.uuid4().hex[:16]
        self.update(row["id"], state="processing", phase=phase, job_id=job_id, backend="hailo", note=note, error=None,
                    started_at=row["started_at"] if resumed else self.clock())
        row = {**row, "job_id": job_id, "phase": phase}
        self.current = {"file": row["path"], "camera": row["camera"], "camera_name": row["camera_name"], "start": row["start"],
                        "job": job_id, "phase": phase, "started_at": server.now()}
        return phase, row

    def settle_phase(self, phase: str, row: dict, tick: float, outcome) -> bool:
        """Record how one file's phase ended: outcome is its summary or the exception it raised. True when it ran."""
        if isinstance(outcome, BaseException):
            DEVICE_WORK.pop(row["job_id"], None)  # also covers failures before phase work starts
        if isinstance(outcome, CancelledError):  # the server is shutting down; the file resumes at this phase at the next start
            self.update(row["id"], state="queued" if phase == "detection" else "processing")
            return False
        if isinstance(outcome, DeviceError):
            # Not the file's fault: it keeps its phase, and the scan waits for the device rather than use the CPU.
            self.update(row["id"], state="queued" if phase == "detection" else "processing", error=str(outcome))
            self.paused = {"reason": str(outcome), "since": server.now(), "until": self.clock() + DEVICE_RETRY_SECONDS}
            return False
        if isinstance(outcome, BaseException) and not isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, Exception):
            traceback.print_exception(type(outcome), outcome, outcome.__traceback__)
            self.update(row["id"], state="failed", error=f"{type(outcome).__name__}: {outcome}", attempts=row["attempts"] + 1,
                        finished_at=self.clock())
            return True
        self.paused = None
        next_phase = outcome.get("phase", "done")
        if next_phase in server.PHASES[:server.PHASES.index(phase)]:
            self.update(row["id"], state="processing", phase=next_phase, candidates=outcome.get("candidates"))
            return True
        totals = self.phase_session[phase]
        totals["files"] += 1
        totals["seconds"] += time.perf_counter() - tick
        if next_phase == "done":
            self.done(row, outcome)
        else:
            self.update(row["id"], state="processing", phase=next_phase, candidates=outcome.get("candidates"))
        return True

    def run_detections(self) -> bool:
        """The detection phase with several files at once, as one unit of work on the analysis pool (detect_concurrently)."""
        try:
            with self.leased():
                return self.run(self.detect_concurrently)
        except CancelledError:  # not started; no file was claimed
            return False

    def detect_concurrently(self) -> bool:
        """Detect up to decode_workers files at once: each has its own decoder (ffmpeg) and sampler thread, and all of
        them feed the process's one UGen300 detector, whose device turn (hailo_backend.Turns) takes one batch at a time.

        The device is still held by this process only (device_guard); only decoding, evidence images and the file
        re-hash run side by side. A file's frames, batches and candidates are those of a one-at-a-time scan. A finished
        file is replaced by the next file waiting for detection until none is left, a device fault pauses the scan or
        the scanner stops; files already running finish first. True when at least one file ran.
        """
        from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
        workers, running, worked, fault = self.site["decode_workers"], {}, False, None

        def waiting():
            busy = {row["id"] for row, _ in running.values()}
            rows = self.rows("state = 'processing' AND (phase IS NULL OR phase = 'detection')") + self.rows("state = 'queued'")
            return next((row for row in rows if row["id"] not in busy), None)

        def show():
            rows = [row for row, _ in running.values()]
            if not rows:
                self.current = None
                return
            first = rows[0]
            self.current = {"file": first["path"], "camera": first["camera"], "camera_name": first["camera_name"],
                            "start": first["start"], "job": first["job_id"], "phase": "detection", "started_at": server.now(),
                            "files": [row["path"] for row in rows]}

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tracebrief-detect") as pool:
            try:
                while True:
                    while len(running) < workers and not fault and not self.watchdog_pause and not self.stop_event.is_set():
                        row = waiting()
                        if row is None:
                            break
                        phase, row = self.begin_phase("detection", row)
                        running[pool.submit(self.phases[phase], row["job_id"], row, self.site)] = (row, time.perf_counter())
                        show()
                    if not running:
                        break
                    finished, _ = wait(list(running), return_when=FIRST_COMPLETED)
                    for future in finished:
                        row, tick = running.pop(future)
                        try:
                            outcome = future.result()
                        except BaseException as exc:
                            outcome = exc
                        worked = self.settle_phase("detection", row, tick, outcome) or worked
                        if isinstance(outcome, DeviceError):
                            fault = self.paused  # kept below, also when a file already running then finishes
                    show()
            finally:
                self.current = None
        if fault:
            self.paused = fault
        return worked

    def schedule(self) -> dict:
        """How the queue is worked: one file at a time through every step (host CPU), or in phases (UGen300).

        In phases: the running or next phase, the files waiting for each phase, and the time each phase
        took, this session and over every scanned file.
        """
        if not self.phased():
            return {"mode": "per-file"}
        with self.db() as db:
            waiting = {"detection": db.execute("SELECT COUNT(*) FROM files WHERE state = 'queued' OR "
                                               "(state = 'processing' AND (phase IS NULL OR phase = 'detection'))").fetchone()[0]}
            for name in server.PHASES[1:]:
                waiting[name] = db.execute("SELECT COUNT(*) FROM files WHERE state = 'processing' AND phase = ?", (name,)).fetchone()[0]
            stats = [json.loads(r[0]) for r in db.execute("SELECT stats FROM files WHERE state = 'done' AND stats IS NOT NULL")]
        scanned = {name: {"files": 0, "seconds": 0.0, "candidates": 0} for name in server.PHASES}
        for record in stats:
            for name, entry in (record.get("phases") or {}).items():
                if name in scanned:
                    scanned[name]["files"] += 1
                    scanned[name]["seconds"] = round(scanned[name]["seconds"] + entry.get("seconds", 0.0), 3)
                    scanned[name]["candidates"] += entry.get("candidates") or 0
        current = self.current
        return {"mode": "phased", "order": list(server.PHASES),
                "phase": current["phase"] if current else next((name for name in server.PHASES if waiting[name]), None),
                "running": current is not None, "waiting_files": waiting,
                "session": {name: {"files": t["files"], "seconds": round(t["seconds"], 3)} for name, t in self.phase_session.items()},
                "scanned": scanned}

    def pending(self) -> int:
        with self.db() as db:
            return db.execute("SELECT COUNT(*) FROM files WHERE state IN ('waiting', 'queued', 'processing')").fetchone()[0]

    # Running

    def loop(self):
        while not self.stop_event.is_set():
            try:
                worked = self.run_once()
            except ScannerBusy as exc:
                self.note = str(exc)
                worked = False
            except Exception:
                traceback.print_exc()
                worked = False
            if not worked:
                self.stop_event.wait(self.site["poll_seconds"])

    def start(self):
        """Scan in a thread; while another process holds the site, the thread waits and the status says why."""
        self.thread = threading.Thread(target=self.loop, daemon=True, name="tracebrief-scan")
        self.thread.start()

    def stop(self, timeout=None):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout)

    def until_idle(self, report=None) -> int:
        """Process what is in the watch folder, waiting for files to become stable, then return; 1 if paused or failed."""
        while True:
            worked = self.run_once()
            paused = self.watchdog_pause or self.paused
            if paused:
                print(f"TraceBrief scan paused: {paused['reason']}", file=sys.stderr, flush=True)
                return 1
            if report and worked:
                report(self)
            if not worked and not self.pending():
                return 1 if self.rows("state = 'failed'") else 0
            if not worked:
                time.sleep(min(1.0, self.site["poll_seconds"]) or 0.2)

    # What the UI shows

    def nights(self) -> list[dict]:
        """Every night with files, latest first, and how far each one is."""
        with self.db() as db:
            return [dict(r) for r in db.execute(
                "SELECT night, COUNT(*) AS files, SUM(state = 'done') AS done, SUM(state IN ('waiting', 'queued', 'processing')) AS pending, "
                "SUM(state = 'failed') AS failed, SUM(COALESCE(candidates, 0)) AS candidates FROM files WHERE night IS NOT NULL "
                "GROUP BY night ORDER BY night DESC")]

    def status(self) -> dict:
        """Queue, current file, throughput, backend and device state, for /api/scan/status."""
        nights = self.nights()
        with self.db() as db:
            counts = dict(db.execute("SELECT state, COUNT(*) FROM files GROUP BY state").fetchall())
            cameras = [r[0] for r in db.execute("SELECT DISTINCT camera FROM files WHERE camera IS NOT NULL ORDER BY camera")]
            last = db.execute("SELECT * FROM files WHERE state = 'done' ORDER BY finished_at DESC LIMIT 1").fetchone()
            failed = [dict(r) for r in db.execute("SELECT path, error FROM files WHERE state = 'failed' ORDER BY finished_at DESC LIMIT 5")]
            scanned = db.execute("SELECT COUNT(*), SUM(COALESCE(duration, 0)), SUM(COALESCE(processing_s, 0)), SUM(COALESCE(candidates, 0)) "
                                 "FROM files WHERE state = 'done'").fetchone()
        current = dict(self.current) if self.current else None
        if current:
            try:
                job = server.read_job(current["job"])
                current.update(progress=job.get("progress"), message=job.get("message"))
            except (OSError, ValueError):
                pass
        session = dict(self.session)
        session["realtime_factor"] = round(session["footage_s"] / session["processing_s"], 2) if session["processing_s"] else None
        session["elapsed_s"] = round(session["elapsed_s"], 3)
        session["elapsed_realtime_factor"] = round(session["footage_s"] / session["elapsed_s"], 2) if session["elapsed_s"] else None
        overall = {"files": scanned[0], "footage_s": round(scanned[1] or 0, 1), "processing_s": round(scanned[2] or 0, 1),
                   "candidates": scanned[3] or 0, "realtime_factor": round(scanned[1] / scanned[2], 2) if scanned[2] else None}
        last_stats = json.loads(last["stats"]) if last and last["stats"] else None
        latest = nights[0]["night"] if nights else None
        paused = self.watchdog_pause or self.paused
        state = ("paused" if paused and (paused["until"] is None or self.clock() < paused["until"]) else
                 "scanning" if current else "stopped" if self.stop_event.is_set() else "idle")
        return {"enabled": True, "site": site_config.public(self.site, cameras), "backend": server.backend(), "state": state,
                "schedule": self.schedule(), "paused": paused, "note": self.note, "queue": {key: counts.get(key, 0) for key in STATES},
                "current": current, "session": session, "scanned": overall, "nights": nights, "failed": failed,
                "ignored": {"night": latest, "cameras": self.ignored(latest)},
                "last": {"file": last["path"], "camera_name": last["camera_name"], "finished_at": last["finished_at"],
                         "footage_s": last["duration"], "processing_s": last["processing_s"], "candidates": last["candidates"],
                         "stats": last_stats} if last else None,
                "device": self.device_state() if self.device_state else None}

    def ignored(self, night: str | None) -> dict:
        """Detections the cameras' ignore zones and objects dropped in one night's scanned files:
        {camera: {"forklift", "person", "frames", "files", "zones", "objects"}}."""
        def fresh(entry):
            return {"forklift": 0, "person": 0, "frames": 0, "files": 0, "zones": len(entry.get("ignore") or []),
                    "objects": len(entry.get("ignore_objects") or [])}
        found = {key: fresh(entry) for key, entry in self.site["cameras"].items() if entry.get("ignore") or entry.get("ignore_objects")}
        if night is None:
            return found
        with self.db() as db:
            rows = db.execute("SELECT camera, stats FROM files WHERE state = 'done' AND night = ? AND stats LIKE '%\"ignored\"%'",
                              (night,)).fetchall()
        for camera_id, stats in rows:
            dropped = (json.loads(stats) or {}).get("ignored") or {}
            entry = found.setdefault(camera_id, fresh(self.site["cameras"].get(camera_id) or {}))
            for key in ("forklift", "person", "frames"):
                entry[key] += int(dropped.get(key) or 0)
            entry["files"] += 1
        return found

    # Ignore zones and "never moved all night" suggestions (ignore_zones.py); the supervisor decides each one

    def set_ignore(self, camera_id: str, zones, objects=None) -> dict:
        """Replace one camera's ignore zones (and its ignore objects, when given) in the site file; files scanned
        from now on use them."""
        with site_config.WRITE_LOCK:
            site = site_config.set_ignore(self.site["file"], camera_id, zones, objects)
            with self.lock:
                self.site, self.static_cache = site, {}
        entry = site["cameras"].get(camera_id, {})
        return {"camera": camera_id, "zones": entry.get("ignore") or [], "objects": entry.get("ignore_objects") or []}

    def night_frames(self, night: str) -> dict:
        """Every sampled frame of one night's scanned files, per camera, on one clock (wall time in seconds)."""
        frames = {}
        for row in self.rows("night = ? AND state = 'done' AND job_id IS NOT NULL", night):
            directory = server.job_path(row["job_id"]).parent
            try:
                raw = server.load_json(directory / "vision-output.json")
                saved = observations(directory, raw)
            except (OSError, ValueError, EOFError):
                continue
            video = raw.get("video") or {}
            if not saved or not video.get("width") or not video.get("height"):
                continue
            start = datetime.fromisoformat(row["start"]).timestamp()
            frames.setdefault(row["camera"], []).extend(
                {"t": start + float(o["time_s"]), "time_s": float(o["time_s"]), "job": row["job_id"], "size": [video["width"], video["height"]],
                 "detections": o.get("detections") or []} for o in saved)
        return frames

    def static_suggestions(self, night: str | None = None) -> dict:
        """Forklift boxes that never moved in one night (ignore_zones.suggest), per camera, each with a still to judge it by.

        Nothing is ignored from here: a suggestion becomes an ignore zone only when accepted (accept_static).
        """
        nights = [n["night"] for n in self.nights()]
        night = night or next(iter(nights), None)
        if night is None:
            return {"night": None, "rule": ignore_zones.STATIC, "cameras": [], "suggestions": []}
        stamp = tuple((r["job_id"], r["finished_at"]) for r in self.rows("night = ? AND state = 'done'", night))
        key = (night, stamp, json.dumps({k: [v.get("ignore"), v.get("ignore_objects")] for k, v in self.site["cameras"].items()},
                                        sort_keys=True))
        with self.lock:
            cached = self.static_cache.get(key)
        if cached:
            return cached
        cameras, suggestions = [], []
        for camera_id, frames in sorted(self.night_frames(night).items()):
            entry = self.site["cameras"].get(camera_id) or {}
            found = ignore_zones.suggest(frames, zones=entry.get("ignore") or [], objects=entry.get("ignore_objects") or [])
            shown = site_config.camera(self.site, camera_id)
            # The camera's most stable "forklift" boxes, suggested or not: the editor's object mode offers them to pick.
            boxes = [{**{k: c[k] for k in ("box", "video_size", "presence", "windows_present", "span_s", "frames", "files", "static")},
                      "ignored_by": c.get("ignored_by"), "object": ignore_zones.as_object(c)} for c in found["clusters"][:STABLE_BOXES]]
            cameras.append({"camera": camera_id, "name": shown["name"], "frames": found["frames"], "windows": found["windows"],
                            "clusters": len(found["clusters"]), "already_ignored": sum(1 for c in found["clusters"] if c.get("ignored_by")),
                            "stable_boxes": boxes})
            for entry in found["suggestions"]:
                ident = hashlib.sha256(json.dumps([night, camera_id, entry["box"]]).encode("utf-8")).hexdigest()[:12]
                suggestions.append({"id": ident, "camera": camera_id, "camera_name": shown["name"], "night": night,
                                    **{k: entry[k] for k in ("box", "video_size", "polygon", "object", "presence", "windows_present", "windows",
                                                             "span_s", "frames", "files")},
                                    "first": datetime.fromtimestamp(entry["first_t"], self.site["timezone"]).isoformat(timespec="seconds"),
                                    "last": datetime.fromtimestamp(entry["last_t"], self.site["timezone"]).isoformat(timespec="seconds"),
                                    "example": {"job": entry["example"]["job"], "time_s": entry["example"]["time_s"]},
                                    "still": self.still(entry["example"]["job"], entry["example"]["time_s"])})
        found = {"night": night, "nights": nights, "rule": ignore_zones.STATIC, "cameras": cameras, "suggestions": suggestions}
        with self.lock:
            self.static_cache = {key: found}
        return found

    def stills(self) -> Path:
        return self.db_path.parent / "stills"

    def still(self, job_id: str, seconds: float) -> dict | None:
        """A frame of a scanned recording (960 pixels wide), kept with the site's queue: {"url", "time_s"}, or None."""
        name = f"{job_id}-{int(round(float(seconds) * 1000)):09d}.jpg"
        output = self.stills() / name
        if not output.is_file():
            job = self.job(job_id) or {}
            video = server.scanned_video(job.get("scan"))  # inside the watch folder, or None
            try:
                if video is None:
                    return None
                server.frame_image(video, output, seconds)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                output.unlink(missing_ok=True)
                return None
        return {"url": f"/media/scan-stills/{name}", "time_s": seconds}

    def camera_still(self, camera_id: str) -> dict:
        """A still of a camera for drawing its zones: from its latest scanned recording, one second in."""
        rows = self.rows("camera = ? AND state = 'done' AND job_id IS NOT NULL", camera_id)
        tried = 0
        for row in sorted(rows, key=lambda r: r["start"], reverse=True):  # the latest recording still in the folder
            if not Path((self.job(row["job_id"]) or {}).get("scan", {}).get("path") or "").is_file():
                continue
            found = self.still(row["job_id"], 1.0 if (row["duration"] or 0) > 1.5 else 0.0)
            if found:
                return {**found, "camera": camera_id, "file": row["path"], "start": row["start"]}
            tried += 1
            if tried == 3:
                break
        raise FileNotFoundError(f"No scanned recording of {camera_id} to take a still from")

    def accept_static(self, night: str, suggestion_id: str, label: str | None = None, mode: str = "object") -> dict:
        """The supervisor accepted a suggestion, as one of two choices:

        "object" (the default, the narrower one): its box is remembered as an ignore object (forklift), so only
        a detection matching that box is dropped and a forklift driving over the spot is kept;
        "area": its padded box becomes an ignore zone (forklift only), which drops anything standing in it.
        """
        if mode not in ACCEPT_MODES:
            raise ValueError(f"mode must be one of {', '.join(ACCEPT_MODES)}, not {mode!r}")
        # One accept at a time: a second click on the same suggestion finds it covered, and two accepts on one camera both stay.
        with site_config.WRITE_LOCK:
            found = next((s for s in self.static_suggestions(night)["suggestions"] if s["id"] == suggestion_id), None)
            if found is None:
                raise FileNotFoundError(f"No suggestion {suggestion_id} for the night of {night}")
            entry = self.site["cameras"].get(found["camera"]) or {}
            zones, objects = list(entry.get("ignore") or []), list(entry.get("ignore_objects") or [])
            common = {"label": (label or "").strip() or f"Recurring forklift box ({night})", "source": "static-suggestion",
                      "added_at": server.now(), "suggestion": {k: found[k] for k in ("night", "box", "presence", "span_s", "frames", "files")}}
            if mode == "area":
                zones.append({**common, "scope": "forklift", "points": found["polygon"], "image_size": found["video_size"]})
                return self.set_ignore(found["camera"], zones)
            objects.append({**common, **found["object"]})
            return self.set_ignore(found["camera"], zones, objects)

    def job(self, job_id: str) -> dict | None:
        """A completed job record, re-read only when its file changed (a night is read on every list request)."""
        path = server.job_path(job_id)
        try:
            st = path.stat()
        except OSError:
            return None
        # An atomic save replaces the file, which can keep the same modification time on a coarse clock;
        # the file identity and size catch the replacement.
        stamp = (st.st_mtime_ns, st.st_size, st.st_ino, st.st_ctime_ns)
        with self.lock:
            cached = self.cache.get(job_id)
            if cached and cached[0] == stamp:
                return cached[1]
        job = server.read_job(job_id)
        with self.lock:
            self.cache[job_id] = (stamp, job)
        return job

    def candidates(self, night: str | None = None, camera: str | None = None, verdict_filter: str | None = None,
                   sort: str = "severity") -> dict:
        """The morning list: one night's events and candidates from every camera, the night's totals and a camera-by-hour grid.

        An event is one row: the candidates of one recording that the record's event layer grouped
        (incidents.py: the same forklift followed continuously, or a parked forklift in the same place
        within 60 s), with its best candidate's frame and every candidate listed under it. A record made
        before the event layer shows each candidate as its own event. The filters keep the candidates
        that match, and the events that keep at least one.

        sort, for the events and the flat candidate list alike: "severity" (incidents.rank_key: the
        ranking tier, then the detector's own score, P(person) x P(forklift); without a floor
        calibration every tier is "unknown" and a moving forklift comes before a parked one, then the
        score), "confidence" (the detector's score, highest first; a candidate without one follows,
        earliest first), "time", "-time" or "camera". Every candidate is listed.
        """
        nights = [n["night"] for n in self.nights()]
        night = night or next(iter(nights), None)
        if verdict_filter and verdict_filter not in VERDICTS:
            raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}")
        if sort not in SORTS:
            raise ValueError(f"sort must be {', '.join(SORTS[:-1])} or {SORTS[-1]}")
        rows = self.rows("night = ?", night) if night else []
        done = [row for row in rows if row["state"] == "done" and row["job_id"]]
        items, layers = [], {}
        for row in done:
            job = self.job(row["job_id"])
            if not job or job.get("status") != "completed":
                continue
            result = job["result"]
            layer = result.get("incidents") if isinstance(result.get("incidents"), dict) else {}
            member_of = {member: item for item in layer.get("items", []) for member in item.get("candidates", [])}
            for event in result.get("events", []):
                check = event.get("visual_check") or {}
                seen = check.get("status") in ("confirmed", "check-suggested")
                frames = [o.get("frame_url") for o in event.get("observations", []) if o.get("frame_url")]
                offset, _ = near_miss.observed_span(event)
                wall = at(row["start"], offset)
                ranking = event.get("ranking") or {}
                group = member_of.get(event["id"])
                item = {"job": row["job_id"], "event": event["id"], "camera": row["camera"], "camera_name": row["camera_name"],
                        "zone": row["camera_zone"], "time": wall, "offset_s": offset, "file": row["path"],
                        "time_source": row["start_source"], "verdict": verdict(event),
                        "description": check.get("description") if seen else (event.get("summary") or check.get("reason") or ""),
                        "title": event.get("title"), "review_status": event.get("status"),
                        "dismiss_reason": (event.get("dismiss_reason") or {}).get("code") if event.get("status") == "dismissed" else None,
                        "thumbnail": check.get("crop_url") if seen and check.get("crop_url") else next(iter(frames), None),
                        "frame": next(iter(frames), None), "drafted": bool(event.get("generation_method")),
                        "detector_confidence": (event.get("detector_confidence") or {}).get("score"),
                        "url": f"/?review={row['job_id']}&candidate={event['id']}",
                        "incident": f"{row['job_id']}/{group['id'] if group else event['id']}",
                        "severity": ranking.get("severity", "unknown"), "forklift_moving": ranking.get("forklift_moving"),
                        "calibrated": "distance_m" in ranking}
                if item["calibrated"]:  # only from a floor calibration; never estimated without one
                    item.update({key: ranking.get(key) for key in GROUND_FIELDS})
                items.append(item)
                layers[item["incident"]] = (row, group)
        counts = {key: 0 for key in VERDICTS}
        dismissed = {}
        for item in items:
            counts[item["verdict"]] += 1
            if item["review_status"] == "dismissed":  # why the night's dismissed candidates were dismissed
                code = item["dismiss_reason"] or "not-recorded"
                dismissed[code] = dismissed.get(code, 0) + 1
        cameras = {key: site_config.camera(self.site, key) for key in self.site["cameras"]}
        for row in rows:
            cameras.setdefault(row["camera"], {"id": row["camera"], "name": row["camera_name"], "zone": row["camera_zone"]})
        hours = site_config.window_hours(self.site.get("window"))
        grid = {camera_id: {"camera": camera_id, "name": shown["name"], "zone": shown["zone"], "counts": [0] * len(hours),
                            "confirmed": [0] * len(hours)} for camera_id, shown in cameras.items()}
        for item in items:
            hour = datetime.fromisoformat(item["time"]).hour
            if hour in hours:
                grid[item["camera"]]["counts"][hours.index(hour)] += 1
                grid[item["camera"]]["confirmed"][hours.index(hour)] += item["verdict"] == "confirmed"
        shown = [item for item in items if (not camera or item["camera"] == camera) and (not verdict_filter or item["verdict"] == verdict_filter)]
        ordered(shown, sort, lambda item: incidents.rank_key(item["severity"], item["forklift_moving"], item["detector_confidence"]),
                lambda item: item["detector_confidence"])
        rows_shown = event_rows(shown, layers)
        ordered(rows_shown, sort, lambda event: event["rank"], lambda event: event["detector_confidence"])
        for event in rows_shown:
            del event["rank"]
        summary = {"files": len(rows), "files_done": len(done), "files_pending": sum(r["state"] in ("waiting", "queued", "processing") for r in rows),
                   "files_failed": sum(r["state"] == "failed" for r in rows),
                   "cameras_scanned": sorted({row["camera"] for row in done}), "cameras": len(cameras),
                   "footage_hours": round(sum(row["duration"] or 0 for row in done) / 3600, 3),
                   "processing_seconds": round(sum(row["processing_s"] or 0 for row in done), 1),
                   "counts": {**counts, "total": len(items)}, "events": len({item["incident"] for item in items}),
                   "ignored": self.ignored(night),
                   "dismissed": {"total": sum(dismissed.values()),
                                 "reasons": [{"code": code, "label": server.DISMISS_REASONS.get(code, "Reason not recorded"), "count": n}
                                             for code, n in sorted(dismissed.items(), key=lambda pair: (-pair[1], pair[0]))]}}
        return {"enabled": True, "site": site_config.public(self.site), "night": night, "nights": nights, "summary": summary,
                "grid": {"hours": hours, "rows": list(grid.values())}, "events": rows_shown, "candidates": shown}


def ordered(entries: list, sort: str, rank, score):
    """Sort morning-list rows in place: by rank or score (highest first, then earliest), time or camera."""
    if sort in ("severity", "confidence"):
        entries.sort(key=lambda entry: entry["time"])
        if sort == "severity":
            entries.sort(key=rank, reverse=True)
        else:
            entries.sort(key=lambda entry: -1.0 if score(entry) is None else score(entry), reverse=True)
    elif sort == "camera":
        entries.sort(key=lambda entry: (entry["camera_name"], entry["time"]))
    else:
        entries.sort(key=lambda entry: entry["time"], reverse=sort == "-time")


def event_rows(shown: list, layers: dict) -> list:
    """The morning list's events: the shown candidates gathered by their event (layers: event key -> (queue row, layer item)).

    The best candidate (incidents.rank_key over the shown ones, the earliest of equals) gives the row's
    frame, link, description and verdict. The approximate distance, closing speed and TTC appear only when the
    camera had a floor calibration: the nearest distance, the fastest closing speed, the shortest TTC.
    """
    gathered = {}
    for item in shown:
        gathered.setdefault(item["incident"], []).append(item)
    found = []
    for incident, members in gathered.items():
        members.sort(key=lambda item: item["time"])
        best = max(members, key=lambda item: (incidents.rank_key(item["severity"], item["forklift_moving"], item["detector_confidence"]),
                                              -members.index(item)))
        group = layers[incident][1]
        scores = [item["detector_confidence"] for item in members if item["detector_confidence"] is not None]
        severity = max((item["severity"] for item in members), key=lambda s: ground.SEVERITY_ORDER.get(s, 0))
        moving = any(item["forklift_moving"] for item in members)
        entry = {"id": incident, "job": best["job"], "camera": best["camera"], "camera_name": best["camera_name"], "zone": best["zone"],
                 "time": members[0]["time"], "file": best["file"], "time_source": best["time_source"],
                 "candidate_count": len(members), "candidates_total": len(group["candidates"]) if group else 1,
                 "grouped": group is not None, "joined_by": sorted(set(group.get("joined_by", []))) if group else [],
                 "best": best["event"], "url": best["url"], "thumbnail": best["thumbnail"], "frame": best["frame"],
                 "description": best["description"], "verdict": best["verdict"],
                 "verdicts": {key: sum(item["verdict"] == key for item in members) for key in VERDICTS},
                 "reviewed": sum(item["review_status"] in record_chain.REVIEWED for item in members),
                 "severity": severity, "forklift_moving": moving, "detector_confidence": max(scores) if scores else None,
                 "calibrated": any(item["calibrated"] for item in members), "candidates": members}
        entry["rank"] = incidents.rank_key(severity, moving, entry["detector_confidence"])
        if entry["calibrated"]:
            measured = [item for item in members if item.get("distance_m") is not None]
            nearest = min(measured, key=lambda item: item["distance_m"]) if measured else None
            closing = [item["closing_mps"] for item in members if item.get("closing_mps") is not None]
            ttc = [item["ttc_s"] for item in members if item.get("ttc_s") is not None]
            entry.update({"distance_m": nearest["distance_m"] if nearest else None,
                          "distance_uncertain": nearest["distance_uncertain"] if nearest else None,
                          "closing_mps": max(closing) if closing else None, "ttc_s": min(ttc) if ttc else None})
        found.append(entry)
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description="Scan an NVR export folder with TraceBrief, without the web server")
    parser.add_argument("--site", default=os.environ.get("TRACEBRIEF_SITE"), help="site file (default: TRACEBRIEF_SITE)")
    parser.add_argument("--until-idle", action="store_true", help="process what is in the folder, then exit")
    args = parser.parse_args(argv)
    if not args.site:
        parser.error("name a site file with --site or TRACEBRIEF_SITE")
    selected = server.backend()  # an invalid TRACEBRIEF_BACKEND stops here
    os.environ.setdefault("PYTHONUTF8", "1")
    server.RUNTIME.mkdir(parents=True, exist_ok=True)
    scanner = Scanner(site_config.load(args.site), server.RUNTIME,
                      device_state=server.device_health if selected == "hailo" else None)

    def report(current):
        last = current.status()["last"]
        if last:
            print(f"{last['file']}: {last['candidates']} candidate(s), {last['footage_s'] or 0:.0f} s of footage in "
                  f"{last['processing_s']:.1f} s", flush=True)
    try:
        if args.until_idle:
            return scanner.until_idle(report)
        scanner.claim()
        scanner.loop()
        return 0
    except ScannerBusy as exc:
        print(f"TraceBrief scan: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    finally:
        if selected == "hailo":
            server.close_device()
        workers.close_all()


if __name__ == "__main__":
    sys.exit(device_guard.run(main))  # a process that opened the UGen300 ends inside run() (device_guard)
