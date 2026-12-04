"""Local TraceBrief server. Only Python's standard library is required for HTTP.

Inference runs in configurable isolated Python environments. Runtime inputs and
review edits are saved locally; no cloud API is called by this application.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer as _ThreadingHTTPServer
import html
import ipaddress
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from urllib.parse import parse_qs, unquote, urlparse, urlsplit
import uuid

from . import cpu_pipeline, device_guard, evidence, media, near_miss, pdf, record_chain, voice_note, workers
from .cpu_pipeline import generate, visual_check
from .hailo_backend import DeviceError, OptionalModelConfigError
from .look import configured as look_configured, key_pair


class ThreadingHTTPServer(_ThreadingHTTPServer):
    """The standard threading server, but on Windows a port that is already listening cannot be bound again.

    http.server sets SO_REUSEADDR, which on Windows lets a second process bind the same listening port, so a second
    launch would share the port instead of failing. SO_EXCLUSIVEADDRUSE makes that bind fail; elsewhere SO_REUSEADDR
    only allows reuse after close and is kept.
    """

    if os.name == "nt":
        allow_reuse_address = False

        def server_bind(self):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            super().server_bind()


ROOT = Path(__file__).resolve().parents[2]
RUNTIME = Path(os.environ.get("TRACEBRIEF_RUNTIME", ROOT / ".runtime")).resolve()
POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tracebrief-analysis")
LOCK = threading.RLock()
MAX_UPLOAD = 500 * 1024 * 1024
BACKENDS = ("cpu", "hailo")
# The UGen300 runtime of this process: one VDevice with the detector and VLM, created once.
DEVICE = {"runtime": None, "error": None}
DEVICE_LOCK = threading.Lock()
# Health publication stays independent of the lock held during model loading.
HEALTH_LOCK = threading.Lock()
EMPTY_HEALTH = (None, None, None)  # fault monotonic time, public fault record, last completion time
# The overnight scan of this process (scan.Scanner), when the server was started with a site file.
SCAN = {"scanner": None}
# A process that holds the UGen300 ends with os._exit (device_guard), so atexit does not stop the CPU workers there.
device_guard.on_exit(workers.close_all)
# Served types for the files the app ships or stores; the Windows registry can map .js to text/plain,
# which browsers refuse under nosniff.
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".json": "application/json; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg", ".mp4": "video/mp4", ".mov": "video/quicktime", ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska", ".webm": "video/webm", ".ts": "video/mp2t"}
# Detection-stage time limit: the Stage I 30 minutes at least, longer for long videos, never more than 12 hours.
VISION_TIMEOUT_FLOOR, VISION_TIMEOUT_CAP = 1800, 12 * 3600
# Measured Stage I CPU seconds per second of video at 1 sampled frame/s, decode included.
VISION_SECONDS_PER_VIDEO_SECOND = {"compact-onnx": 0.08, "grounding-dino": 7.1}
CANDIDATE_STEP_SECONDS = 15  # a visual check or a draft, either path
# The phases of a job on the UGen300, in the order they run (Phases).
PHASES = ("detection", "visual_check", "draft")
# Why a reviewer dismisses a candidate; "other" needs a reviewer note. web/index.html lists the same codes.
DISMISS_REASONS = {
    "shelf-rack": "Shelf or rack, not a forklift",
    "other-vehicle": "Pallet truck or other vehicle",
    "parked-no-person": "Parked forklift, no person nearby",
    "operator-on-board": "The person is the operator on board",
    "duplicate": "Duplicate of another candidate",
    "camera-artefact": "Camera artefact",
    "other": "Other (see the reviewer notes)",
}
MAX_RECORD = 64 * 1024 * 1024  # an exported record sent to POST /api/verify
DESCRIBE_WAIT_S = 60  # how long POST .../description waits for the device before answering 202 (queued)
VOICE_WAIT_S = 60  # how long POST .../voice-note waits for its transcript before answering 202 (queued)
# Voice-note transcriptions of this process by job and record name (voice_note.key); a record left queued or running
# by an earlier process is reported as interrupted.
VOICE = {}
VOICE_LOCK = threading.RLock()
STORE_LOCK = threading.Lock()  # one upload stored and converted at a time: two copies of a note share its files
REQUEST_TIMEOUT_S = 120  # a connection that sends or reads nothing this long is closed (Handler.timeout)
# Host names a browser may use besides IP addresses; TRACEBRIEF_ALLOWED_HOSTS adds more (comma-separated).
LOCAL_HOSTS = {"localhost"}


def now():
    return datetime.now(timezone.utc).isoformat()


def retried(action, attempts=10):
    """action(), retried on PermissionError: Windows refuses to replace or open a file another thread has open."""
    for attempt in range(attempts):
        try:
            return action()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def load_json(path: Path):
    return retried(lambda: json.loads(Path(path).read_text(encoding="utf-8")))


def write_json(path: Path, value):
    """Write atomically: a reader, such as the UI polling a job, sees the old or the new file, never part of one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(value, ensure_ascii=False, indent=2))
            handle.flush()
            os.fsync(handle.fileno())
        retried(lambda: os.replace(tmp, path))
    finally:
        tmp.unlink(missing_ok=True)


def job_path(job_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{16}", job_id):
        raise ValueError("Invalid review ID")
    return RUNTIME / "jobs" / job_id / "job.json"


def read_job(job_id):
    return load_json(job_path(job_id))


def update_job(job_id, **updates):
    with LOCK:
        path = job_path(job_id)
        job = load_json(path)
        job.update(updates, updated_at=now())
        write_json(path, job)
    return job


def samples():
    manifest = ROOT / "data" / "samples" / "manifest.json"
    return load_json(manifest)["samples"] if manifest.exists() else []


def backend():
    """TRACEBRIEF_BACKEND: "cpu" (default) runs every model on the host; "hailo" runs them on the UGen300."""
    name = os.environ.get("TRACEBRIEF_BACKEND", "cpu").strip().lower() or "cpu"
    if name not in BACKENDS:
        raise ValueError(f"TRACEBRIEF_BACKEND must be cpu or hailo, not {name!r}")
    return name


def describe_follow_up() -> bool:
    """TRACEBRIEF_DESCRIBE_FOLLOW_UP=1: describe each look-v2-fast check right after its verdict, on the same context.

    Tried and not adopted (off by default): in the 2026-11-13 demo night on the UGen300 each description took about 0.9 s
    less (first token 0.35 s instead of 1.36 s), but the drafts quoting the new descriptions took as much longer, so the
    night took 277.6 s against 277.8 s, and 7 of 9 descriptions repeated the verdict question's "powered industrial truck".
    """
    return os.environ.get("TRACEBRIEF_DESCRIBE_FOLLOW_UP", "").strip().lower() in ("1", "on", "true", "yes")


def device_profile(profile):
    """Only the compact detector is compiled to a HEF; Grounding DINO searches have no device path.

    A compact profile marked "device": false (the Stage I detector) has no HEF either: the detector HEF
    is compiled from the Fast search model only.
    """
    if profile.get("device") is False:
        return False
    settings = load_json(safe_file(ROOT / "config", profile["settings_file"]))
    return isinstance(settings, dict) and settings.get("backend") == "compact-onnx"


def hailo_manifest() -> Path:
    return Path(os.environ.get("TRACEBRIEF_HAILO_MANIFEST", ROOT / "config" / "hailo-manifest.json"))


def search_profiles():
    """Resolve the available searches from configuration without loading a device."""
    profiles = load_json(ROOT / "config" / "search_profiles.json")
    if backend() != "hailo":
        return profiles

    from .hailo_backend import detector_key, read_manifest
    manifest, key = hailo_manifest(), detector_key()
    device, reason = [], None
    try:
        entry = (read_manifest(manifest).get("models") or {}).get(key)
        if entry is None:
            raise DeviceError(f"{manifest} has no {key!r} entry. Add it or set TRACEBRIEF_HAILO_DETECTOR to a configured detector.")
        if not isinstance(entry, dict):
            raise DeviceError(f"Cannot parse HEF manifest {manifest}: the {key!r} entry must be a JSON object.")
        onnx = entry.get("onnx_sha256")
        if not onnx:
            raise DeviceError(f"{manifest}: the {key!r} entry records no onnx_sha256. Add the SHA-256 of the ONNX file "
                              "its HEF was compiled from (weights/yolox-s-warehouse-v5.onnx for v5, -v4.onnx for v4).")
        device = [p for p in profiles["profiles"] if device_profile(p)
                  and load_json(safe_file(ROOT / "config", p["settings_file"])).get("model_sha256") == onnx]
        if not device:
            raise DeviceError(f"{manifest}: no device search matches {key!r}'s onnx_sha256. Check the recorded ONNX hash "
                              "and TRACEBRIEF_HAILO_DETECTOR.")
    except DeviceError as exc:
        reason = str(exc)

    default = profiles["default"] if any(p["id"] == profiles["default"] for p in device) else (device[0]["id"] if device else None)
    return {**profiles, "default": default, "profiles": device, **({"reason": reason} if reason else {})}


def device_runtime():
    """The process's single UGen300 runtime, loaded on first use and kept until shutdown.

    Missing HailoRT, no device or a HEF hash mismatch raises DeviceError; the job fails with that
    message and the next job tries again. There is no CPU fallback in hailo mode.
    """
    with DEVICE_LOCK:
        if DEVICE["runtime"] is None:
            from .hailo_backend import HailoRuntime
            try:
                profiles = search_profiles()
                if profiles.get("reason"):
                    raise DeviceError(profiles["reason"])
                manifest = hailo_manifest()
                settings = load_json(safe_file(ROOT / "config", profiles["profiles"][0]["settings_file"]))
                DEVICE["runtime"] = HailoRuntime(manifest, ROOT, confidence=settings.get("confidence", 0.40),
                                                 nms_iou=settings.get("nms_iou", 0.45),
                                                 batch_size=int(os.environ.get("TRACEBRIEF_HAILO_BATCH", "8")))
                DEVICE["error"] = None
            except DeviceError as exc:
                DEVICE["error"] = f"UGen300 backend (TRACEBRIEF_BACKEND=hailo) not ready: {exc} To run on the host CPU instead, set TRACEBRIEF_BACKEND=cpu."
                raise DeviceError(DEVICE["error"]) from exc
            except Exception as exc:
                DEVICE["error"] = str(exc)
                raise
        return DEVICE["runtime"]


def note_fault(exc):
    """Publish the latest UGen300 fault and retain the last completed job."""
    with HEALTH_LOCK:
        _, _, last_job_at = DEVICE.get("health", EMPTY_HEALTH)
        DEVICE["health"] = (time.monotonic(), {"at": now(), "message": str(exc)}, last_job_at)


def device_job_done(started):
    """Publish a persisted device completion, clearing only faults recorded before it started."""
    with HEALTH_LOCK:
        fault_time, fault, _ = DEVICE.get("health", EMPTY_HEALTH)
        if fault_time is not None and fault_time < started:
            fault_time, fault = None, None
        DEVICE["health"] = (fault_time, fault, now())


def close_device():
    """Release the UGen300 models and VDevice: on shutdown, and after a device fault so the next job reloads.

    Under device_guard (armed once this process opened the device) nothing is released and the runtime stays: a
    release can drop the UGen300 off USB, and a second VDevice and VLM in one process are not safe either. The next
    job runs on the same runtime; a part that a fault left unusable says to restart TraceBrief.
    """
    if device_guard.armed():
        return
    with DEVICE_LOCK:
        runtime, DEVICE["runtime"] = DEVICE["runtime"], None
    if runtime is not None:
        runtime.close()


def warm_device():
    try:
        device_runtime()
    except Exception as exc:
        print(f"TraceBrief: UGen300 backend not ready: {exc}", file=sys.stderr, flush=True)


def device_health():
    """Health in hailo mode; reads the loaded runtime and never loads models itself."""
    runtime, error = DEVICE["runtime"], DEVICE["error"]
    with HEALTH_LOCK:
        _, last_fault, last_job_at = DEVICE.get("health", EMPTY_HEALTH)
    state = "ready" if runtime else "failed" if error else "not-loaded"
    version = runtime.version if runtime else None
    if version is None:
        try:
            from .hailo_backend import hailort
            version = hailort().__version__
        except Exception:
            pass
    return {"ok": state != "failed", "version": "0.1.0", "backend": "hailo", "state": state, "error": error,
            "hardware": runtime.hardware_label() if runtime else "UGen300 not loaded", "hailort_version": version,
            "last_fault": last_fault, "last_job_at": last_job_at,
            "device": runtime.record() if runtime else None, "local_generation_available": runtime is not None,
            "visual_check_available": runtime is not None, "voice_notes": voice_health(runtime), "offline": True}


def voice_health(runtime):
    """Whether supervisor voice notes can be transcribed here: only on the UGen300, with a Whisper HEF in the manifest."""
    if runtime is None:
        return {"available": False, "reason": "The UGen300 models are not loaded yet." if not DEVICE["error"] else DEVICE["error"]}
    state = runtime.speech_state()
    needed = sorted({voice_note.model_key(language) for language in voice_note.LANGUAGES})
    missing = [name for name in needed if name not in state["pinned"]]
    reason = next(iter(state["errors"].values()), None)
    if not reason and missing:
        reason = (f"The {', '.join(missing)} HEF is missing or unpinned. Install it and record its SHA-256 in the HEF "
                  "manifest to record voice notes.")
    return {**state, "available": not missing and not state["errors"], "reason": reason}


def public_profile(profile):
    return {key: profile[key] for key in ("id", "label", "description")}


def safe_file(base: Path, name: str) -> Path:
    target = (base / name).resolve()
    if not target.is_relative_to(base.resolve()) or not target.is_file():
        raise FileNotFoundError(name)
    return target


def frame_image(video: Path, output: Path, seconds: float, fps: float | None = None):
    """An evidence frame, 960 pixels wide: the frame the detector analysed at seconds (media.frame_at)."""
    media.frame_at(video, max(0.0, float(seconds)), output, fps, "scale=960:-2")


def detector_rate(raw) -> float | None:
    """The frame rate a single-clip detector record counted its frames at (compact_vision, vision)."""
    try:
        fps = float((raw.get("video") or {}).get("fps") or 0)
    except (TypeError, ValueError):
        return None
    return fps if math.isfinite(fps) and fps > 0 else None


def detector_crop(raw):
    """The visual check's crop maker for a single-clip record: the pair crop of the frame the detector analysed."""
    fps = detector_rate(raw)

    def crop(video, seconds, region, output):
        return media.crop_at(video, seconds, region, output, fps)
    return crop


def detector_confidence(item, detections=None):
    """The detector's own score for a candidate, P(person) x P(forklift), from its stored detections.

    The pair is the one the visual check crops (look.key_pair: the evidence frame nearest the peak and
    its closest pair); each factor is that box's confidence among the frame's detections, kept with
    the evidence (overnight scan) or in the record's observations (detections: time -> detections).
    The review lists are ordered by it, highest first; it never removes a candidate. None when the
    frame's detections were not stored (records made before the score was kept).
    """
    chosen = key_pair({"vision_record": item})
    if chosen is None:
        return None
    frame, pair = chosen
    found = frame.get("detections") or (detections or {}).get(float(frame.get("time_s", -1))) or []

    def score(name, box):
        return next((float(d["confidence"]) for d in found if isinstance(d, dict) and d.get("class_name") == name
                     and list(d.get("bbox_xyxy") or []) == list(box)), None)
    person, forklift = score("person", pair["person_bbox"]), score("forklift", pair["forklift_bbox"])
    if person is None or forklift is None:
        return None
    return {"score": round(person * forklift, 4), "person": person, "forklift": forklift, "time": float(frame.get("time_s", 0))}


def normalize_vision(raw, job_id, video, frame=None):
    """Adapt the vision worker output without inventing unobserved actions.

    frame(video, output, seconds) writes each evidence frame: frame_image, the frame the detector
    analysed at that time, unless the overnight scan passes the frames it kept from decoding.
    """
    fps = detector_rate(raw)
    frame = frame or (lambda video, output, seconds: frame_image(video, output, seconds, fps))
    detections = {float(o["time_s"]): o.get("detections") for o in raw.get("observations", [])
                  if isinstance(o, dict) and "time_s" in o}
    events = []
    directory = job_path(job_id).parent
    for index, item in enumerate(raw.get("events", [])):
        event_id = f"event-{index+1:03d}"
        start = float(item.get("start_s", item.get("start", 0)))
        end = float(item.get("end_s", item.get("end", start)))
        peak = float(item.get("peak_s", item.get("peak", (start+end)/2)))
        observations = []
        evidence = item.get("evidence", [])
        # Keep beginning, strongest moment, and end; avoid a wall of near-duplicate frames.
        if len(evidence) > 3:
            evidence = [evidence[0], min(evidence, key=lambda e: abs(float(e.get("time_s", peak))-peak)), evidence[-1]]
            evidence = list({float(e.get("time_s", peak)): e for e in evidence}.values())
        for i, ev in enumerate(evidence):
            if not isinstance(ev, dict):
                continue
            seconds = float(ev.get("time_s", ev.get("timestamp", ev.get("time", peak))))
            text = ev.get("text") or ev.get("description") or ev.get("observation") or ev.get("fact")
            if not text:
                text = "A person and a forklift were detected in the configured candidate region."
            pairs = ev.get("pairs", [])
            if pairs:
                # These are model-box facts, not world-space distance or contact.
                overlaps = any(
                    min(p["person_bbox"][2], p["forklift_bbox"][2]) > max(p["person_bbox"][0], p["forklift_bbox"][0])
                    and min(p["person_bbox"][3], p["forklift_bbox"][3]) > max(p["person_bbox"][1], p["forklift_bbox"][1])
                    for p in pairs
                )
                text = ("Predicted person and forklift boxes overlap in the image."
                        if overlaps else "Predicted person and forklift boxes are close but do not overlap in the image.")
            text = f"At {seconds:g}s: {text}"
            observations.append({"id": f"{event_id}-obs-{i+1}", "text": str(text), "time": seconds})
        if not observations:
            observations = [
                {"id": f"{event_id}-obs-1", "text": "The detector reported a person and a forklift in an image-space proximity candidate.", "time": peak},
                {"id": f"{event_id}-obs-2", "text": "This candidate was selected by the configured image-space rule; physical distance and contact have not been established.", "time": peak},
            ]
        for i, observation in enumerate(observations):
            image_name = f"{event_id}-{i+1}.jpg"
            try:
                frame(video, directory / "frames" / image_name, observation["time"])
                observation["frame_url"] = f"/media/jobs/{job_id}/frames/{image_name}"
                observation["image_kind"] = "Original video frame; predicted geometry is recorded in the audit JSON."
                observation["original_frame_url"] = observation["frame_url"]
                matching = next((e for e in evidence if float(e.get("time_s", -1)) == observation["time"]), {})
                predicted = Path(matching.get("image_path", ""))
                if predicted.is_file() and predicted.resolve().is_relative_to((directory / "vision").resolve()):
                    annotated_name = f"{event_id}-{i+1}-predicted.jpg"
                    shutil.copyfile(predicted, directory / "frames" / annotated_name)
                    observation["frame_url"] = f"/media/jobs/{job_id}/frames/{annotated_name}"
                    observation["image_kind"] = "Model-predicted boxes overlaid on the source frame; labels require visual verification."
            except (OSError, subprocess.SubprocessError):
                observation["frame_url"] = None
        uncertainties = list(item.get("limitations", [])) or [
            "Image-space proximity does not establish physical clearance, contact, or a safety violation.",
            "Site procedures and any required follow-up need supervisor review.",
        ]
        events.append({
            "id": event_id, "title": "Interaction awaiting review", "start": start,
            "end": end, "peak": peak, "status": "draft", "summary": "",
            "observations": observations, "uncertainties": uncertainties,
            "review_questions": [], "notes": "", "reviewer_notes": "", "history": [], "vision_record": item,
            "detector_confidence": detector_confidence(item, detections),
        })
    return events


def vision_estimate(settings: dict, duration) -> float:
    """Expected seconds of the detection stage on the host CPU; an unknown duration counts as a 10-second clip."""
    kind = "compact-onnx" if settings.get("backend") == "compact-onnx" else "grounding-dino"
    rate = max(1.0, float(settings.get("sample_fps", 1.0) or 1.0))
    return 10 + float(duration or 10) * VISION_SECONDS_PER_VIDEO_SECOND[kind] * rate


def vision_timeout(estimate: float) -> int:
    """Four times the estimate plus ten minutes, kept between VISION_TIMEOUT_FLOOR and VISION_TIMEOUT_CAP."""
    return int(min(VISION_TIMEOUT_CAP, max(VISION_TIMEOUT_FLOOR, 4 * estimate + 600)))


def stage_progress(low: float, high: float, elapsed: float, expected: float) -> float:
    """Progress within one stage: linear to 80% of its span at the expected time, then slower, never past high."""
    fraction = max(0.0, elapsed) / max(expected, 1e-6)
    share = 0.8 * fraction if fraction <= 1 else 0.8 + 0.2 * (1 - math.exp(1 - fraction))
    return round(low + (high - low) * share, 1)


@contextmanager
def ticking(job_id, low, high, expected, message):
    """Keep progress and elapsed time moving, once a second, while one blocking step runs."""
    def show(progress, text):
        with LOCK:
            if read_job(job_id).get("status") == "running":
                update_job(job_id, progress=progress, message=text)

    show(round(low, 1), message)
    stop = threading.Event()
    started = time.monotonic()

    def tick():
        while not stop.wait(1):
            elapsed = time.monotonic() - started
            try:
                show(stage_progress(low, high, elapsed, expected), f"{message} · {int(elapsed)}s elapsed")
            except OSError as exc:
                print(f"TraceBrief: progress update failed: {exc}", file=sys.stderr, flush=True)
    thread = threading.Thread(target=tick, daemon=True, name="tracebrief-progress")
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()  # no late update may overwrite the next step's


class Phases:
    """A job's phases on the UGen300, kept in its job record: "phase" names the running (or next) one, "phases" times each.

    On the device the detector and the VLM take turns, so a job runs in phases instead of interleaving
    them: detection of the whole clip (batched), then the visual check of every candidate, then every
    draft. Measured on a UGen300 over USB (HailoRT 5.3.2, Windows host, 0.9 A): while the VLM generated
    in the same process the detector ran at 0.37-0.38 FPS (72-74 FPS alone), because the genai binding
    holds the GIL while it reads tokens, and a second process cannot open the device at all. done: the
    entries of phases already run (a resumed overnight scan file).
    """

    def __init__(self, job_id, device, done=None):
        self.job_id, self.device = job_id, device
        self.done = json.loads(json.dumps(done or {}))

    @contextmanager
    def run(self, name):
        """Time one phase; the entry it yields takes counts such as the candidates it handled."""
        entry = self.done.setdefault(name, {"seconds": 0.0})
        entry.setdefault("started_at", now())
        update_job(self.job_id, phase=name, phases=self.done)
        turns = getattr(self.device, "turns", None)
        switches, tick = (turns.switches if turns else 0), time.perf_counter()
        try:
            yield entry
            entry["finished_at"] = now()
        finally:  # also kept when the phase fails, so a resumed scan file counts the time spent before
            entry["seconds"] = round(entry["seconds"] + time.perf_counter() - tick, 3)
            if turns is not None:  # how often the device changed model during this phase: at most once, at its start
                entry["model_switches"] = entry.get("model_switches", 0) + turns.switches - switches
            update_job(self.job_id, phases=self.done)

    def seconds(self, name) -> float:
        return (self.done.get(name) or {}).get("seconds", 0.0)

    def total(self) -> float:
        return round(sum(entry.get("seconds", 0.0) for entry in self.done.values()), 3)

    def record(self) -> dict:
        """result["schedule"]: how the job used the device."""
        return {"mode": "phased", "order": [name for name in PHASES if name in self.done], "phases": self.done,
                "total_s": self.total()}


def source_sha256(raw: dict, path: Path) -> str:
    """The SHA-256 the detector streamed while reading this video; hashed here, in chunks, only if it is missing."""
    video = raw.get("video") or {}
    digest = str(video.get("sha256", ""))
    if re.fullmatch(r"[0-9a-f]{64}", digest) and video.get("path") == str(path):
        return digest
    return workers.sha256(path)


def run_vision_process(job_id, directory, script, request, output, expected, message):
    """Run a detection script of scripts/ in the vision environment; progress moves until it exits or passes its limit."""
    interpreter = os.environ.get("TRACEBRIEF_VISION_PYTHON", sys.executable)
    timeout = vision_timeout(expected)
    log_path = directory / "vision.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [interpreter, str(ROOT / "scripts" / script), str(request), str(output)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"},
        )
        try:
            write_json(directory / "process.json", {"pid": process.pid, "started_at": now(), "command": script, "timeout_seconds": timeout})
            tick = time.monotonic()
            while process.poll() is None:
                elapsed = time.monotonic() - tick
                if elapsed > timeout:
                    raise RuntimeError(f"Vision analysis exceeded the {timeout // 60}-minute runtime limit for this video.")
                update_job(job_id, progress=stage_progress(10, 69, elapsed, expected), message=message(elapsed))
                time.sleep(1)
        finally:  # the time limit, a failed progress write or shutdown: the detector process never outlives the job
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    if process.returncode:
        # Keep the full traceback in the log, and surface decoding errors on the job.
        try:
            with log_path.open("rb") as log:
                log.seek(max(0, log_path.stat().st_size - 4096))
                lines = log.read().splitlines()
        except OSError:
            lines = []
        kind, _, detail = lines[-1].partition(b": ") if lines else (b"", b"", b"")
        if detail and kind in (b"tracebrief.vision.IncompleteVideoError", b"tracebrief.sampling.SamplingError"):
            raise RuntimeError(detail.decode("utf-8", errors="replace"))
        raise RuntimeError(f"Vision analysis failed (exit {process.returncode}). See the local run log.")
    return load_json(output)


def apply_draft(event, audit, directory):
    """Record a draft's audit and put its accepted text on the candidate, keeping the original for provenance."""
    write_json(directory / f"generation-{event['id']}-audit.json", audit)
    accepted = audit["accepted"]
    event.update(title=accepted["title"], summary=accepted["summary"], review_questions=accepted["review_questions"],
                 generation_method=audit["method"], generation_warning=audit.get("warning"),
                 cited_evidence_ids=accepted["evidence_ids"])
    event["generation_provenance"] = {
        "original_input_observations": [{k:o[k] for k in ("id", "time", "text")} for o in event["observations"]],
        "raw_model_output": audit.get("model_output"),
        "automatic_check_errors": audit.get("validation_errors", []),
        "original_accepted_draft": accepted,
    }


def check_candidate(job_id, event, input_path, video_size, directory, device, extra, describe=False):
    """The visual check of one candidate, on the device or the host CPU; a failed crop is recorded, a device fault raised.

    describe (device): describe a look-v2-fast check right after its verdict, on the same context.
    """
    if device is not None:
        from . import device_pipeline
        try:
            event["visual_check"] = device_pipeline.visual_check(device, event, input_path, video_size, directory / "frames",
                                                                 f"/media/jobs/{job_id}/frames", **extra, describe_now=describe)
        except (OSError, subprocess.SubprocessError) as exc:  # the host-side ffmpeg crop; device faults propagate
            event["visual_check"] = {"status": "unavailable", "reason": f"Visual check crop failed: {exc}"}
    else:
        try:
            event["visual_check"] = visual_check(event, input_path, video_size, directory / "frames",
                                                 f"/media/jobs/{job_id}/frames", ROOT, directory, **extra)
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
            event["visual_check"] = {"status": "unavailable", "reason": f"Visual check failed: {exc}"}


def draft_candidate(event, directory, device):
    if device is not None:
        from . import device_pipeline
        audit = device_pipeline.generate(device, event, directory)
    else:
        audit = generate(event, ROOT, directory)
    apply_draft(event, audit, directory)


def review_candidates(job_id, events, input_path, video_size, directory, device, crop=None, draft=True, saved=None, timings=None,
                      steps=None, phases=None, describe=None):
    """The visual check and the draft of every candidate, in 72-97% of the job's progress.

    On the host CPU each candidate is checked, then drafted, in its own slice of the range. On the
    UGen300 the steps run in phases (see Phases): every candidate's visual check, then every draft,
    so the device changes model once per phase rather than once per candidate. crop: how the pair crop is
    made (a single clip passes detector_crop, the scan its decoded crops; default media.crop_at at the
    file's own frame rate). draft=False leaves the drafts for draft_pending (an overnight scan set to
    draft on first open); steps, on the device, names the phases to run instead. A
    candidate that already has a visual check or a draft (a resumed scan) keeps it. saved(events)
    runs after each candidate, timings, when given, gets each candidate's step times, and phases (a
    Phases) times each device phase. describe, on the device: whether each look-v2-fast check is described
    right after its verdict, as a follow-up on the same context (default: only with describe_follow_up() on,
    and when this call also drafts); otherwise the draft phase describes each candidate before drafting it.
    """
    extra = {"make_crop": crop} if crop else {}
    if device is None:
        for index, event in enumerate(events):
            # Each candidate has its own slice of 72-97%: the visual check, then the draft.
            low, high = 72 + 25 * index / len(events), 72 + 25 * (index + 1) / len(events)
            middle = low + 0.45 * (high - low)
            tick, step_times = time.monotonic(), {}
            if "visual_check" not in event:
                with ticking(job_id, low, middle, CANDIDATE_STEP_SECONDS, f"Visual check of candidate {index+1} of {len(events)}"):
                    check_candidate(job_id, event, input_path, video_size, directory, None, extra)
                step_times["visual_check_s"] = round(time.monotonic() - tick, 3)
            if draft and "generation_method" not in event:
                tick = time.monotonic()
                with ticking(job_id, middle, high, CANDIDATE_STEP_SECONDS, f"Drafting local review {index+1} of {len(events)}"):
                    draft_candidate(event, directory, None)
                step_times["draft_s"] = round(time.monotonic() - tick, 3)
            if timings is not None and step_times:
                timings.append({"id": event["id"], **step_times})
            if saved:
                saved(events)
        return
    steps = tuple(steps or (("visual_check", "draft") if draft else ("visual_check",)))
    describe = describe_follow_up() and "draft" in steps if describe is None else describe
    shares = {"visual_check": 0.45, "draft": 0.55}
    weight = sum(shares[step] for step in steps)
    low = 72.0
    by_id = {entry["id"]: entry for entry in timings} if timings is not None else {}
    for step in steps:
        high = low + 25 * shares[step] / weight
        done = "visual_check" if step == "visual_check" else "generation_method"
        todo = [event for event in events if done not in event]
        if not todo:
            low = high
            continue
        with phases.run(step) if phases else nullcontext({}) as entry:
            for index, event in enumerate(todo):
                start, end = low + (high - low) * index / len(todo), low + (high - low) * (index + 1) / len(todo)
                message = (f"Visual check of candidate {index+1} of {len(todo)} on the UGen300" if step == "visual_check"
                           else f"Drafting review {index+1} of {len(todo)} on the UGen300")
                tick = time.perf_counter()
                with ticking(job_id, start, end, CANDIDATE_STEP_SECONDS, message):
                    if step == "visual_check":
                        check_candidate(job_id, event, input_path, video_size, directory, device, extra, describe)
                    else:
                        draft_candidate(event, directory, device)
                if timings is not None:
                    if event["id"] not in by_id:
                        by_id[event["id"]] = {"id": event["id"]}
                        timings.append(by_id[event["id"]])
                    by_id[event["id"]][f"{step}_s"] = round(time.perf_counter() - tick, 3)
                if saved:
                    saved(events)
            entry["candidates"] = sum(done in event for event in events)  # including any done before a restart
        low = high


def build_result(job_id, raw, events, source, input_path, inference_settings, search_profile, device, started):
    """The review record of a completed job: the source, its candidates and how each step was run."""
    video_info = raw.get("video", {})
    method = raw.get("model", {})
    result = {
        "id": job_id, "title": source["name"], "video_url": source["video_url"],
        "duration": video_info.get("duration_s", source.get("duration", 0)),
        "source_label": source["source_label"],
        "source_url": source.get("source_url"), "source_sha256": source_sha256(raw, input_path),
        "method_label": method.get("id", "Local RGB vision") if isinstance(method, dict) else str(method),
        "events": events, "warnings": raw.get("warnings", []),
        "analysis_seconds": round(time.monotonic()-started, 2),
        # Labeled from the device that ran the job; a CPU run is never labeled as a device run.
        "hardware_label": device.hardware_label() if device is not None else "Host CPU · Stage I prototype",
        "backend": "hailo" if device is not None else "cpu",
        "generated_at": now(), "evidence_version": "1.0", "vision_timing": raw.get("timing", {}),
        "vision_model": raw.get("model", {}),
        "vision_implementation": raw.get("implementation", {}),
        "requested_vision_settings": inference_settings,
        "search_profile": search_profile,
        "vision_settings": {k:v for k,v in raw.get("settings", {}).items() if k not in {"model_dir", "output_dir"}},
        "review_status": "unreviewed", "source": source,
    }
    if device is not None:
        result["device"] = device.record()
    return result


def process_job(job_id, input_path, source, inference_settings, search_profile=None):
    started = time.monotonic()
    directory = job_path(job_id).parent
    device = phases = None
    try:
        if backend() == "hailo":
            from . import device_pipeline, hailo_backend
            update_job(job_id, status="running", progress=2, message="Loading the UGen300 models")
            device = device_runtime()
            phases = Phases(job_id, device)
        update_job(job_id, status="running", progress=5, message="Reading local video and starting detection")
        settings = json.loads(json.dumps(inference_settings))
        settings["output_dir"] = str(directory / "vision")
        request = directory / "vision-input.json"
        output = directory / "vision-output.json"
        write_json(request, {"path": str(input_path), "settings": settings})
        expected = vision_estimate(settings, source.get("duration"))
        if device is not None:
            # The detection phase: the whole clip on the detector, then the evidence frames on the host.
            with phases.run("detection") as entry:
                with ticking(job_id, 10, 69, expected, "Detecting on the UGen300"):
                    raw = device_pipeline.analyze_video(device, input_path, settings)
                raw["implementation"] = {name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                                         for name, module in (("vision_sha256", device_pipeline), ("backend_sha256", hailo_backend))}
                write_json(output, raw)
                update_job(job_id, progress=70, message="Building observations and linked frames")
                events = normalize_vision(raw, job_id, input_path)
                entry.update(sampled_frames=raw["timing"]["sampled_frames"], inference_s=raw["timing"]["inference_s"],
                             candidates=len(events))
        else:
            hint = "" if settings.get("backend") == "compact-onnx" else " · Grounding DINO takes about a minute per 10-second clip on CPU"
            raw = run_vision_process(job_id, directory, "vision_worker.py", request, output, expected,
                                     lambda elapsed: f"Analyzing video locally · {int(elapsed)}s elapsed{hint}")
            update_job(job_id, progress=70, message="Building observations and linked frames")
            events = normalize_vision(raw, job_id, input_path)
        video_info = raw.get("video", {})
        video_size = (int(video_info.get("width", 0)), int(video_info.get("height", 0)))
        review_candidates(job_id, events, input_path, video_size, directory, device, crop=detector_crop(raw), phases=phases)
        result = build_result(job_id, raw, events, source, input_path, inference_settings, search_profile, device, started)
        extra = {}
        if phases is not None:
            result["schedule"] = phases.record()
            extra["phase"] = "done"
        record_chain.start(result, now())
        update_job(job_id, status="completed", progress=100, message="Analysis complete. Review each observation before approval.",
                   result=result, **extra)
        if device is not None:
            device_job_done(started)
    except Exception as exc:
        if isinstance(exc, DeviceError):
            note_fault(exc)
            close_device()  # a device fault can leave the runtime unusable; the next job reloads it
        update_job(job_id, status="failed", progress=0, message=str(exc), error=str(exc))


def draft_pending(job_id, first=None):
    """Draft the candidates of a completed job that have no draft yet: an overnight scan set to draft on first open.

    The requested candidate goes first. A candidate the reviewer has already edited keeps the
    reviewer's text. Progress is in the job's "drafting" entry; the review itself stays completed.
    """
    directory = job_path(job_id).parent
    timings = []
    try:
        device = device_runtime() if backend() == "hailo" else None
        if device is not None:
            from . import device_pipeline
        events = read_job(job_id)["result"]["events"]
        pending = sorted((e for e in events if not e.get("generation_method") and not e.get("history")),
                         key=lambda e: e["id"] != first)
        for done, event in enumerate(pending):
            update_job(job_id, drafting={"status": "running", "done": done, "total": len(pending), "current": event["id"],
                                         "timings": timings})
            tick = time.monotonic()
            audit = device_pipeline.generate(device, event, directory) if device is not None else generate(event, ROOT, directory)
            with LOCK:
                job = read_job(job_id)
                target = next(e for e in job["result"]["events"] if e["id"] == event["id"])
                described = "description_seconds" in audit and device_pipeline.needs_description(target)
                if described:
                    target["visual_check"] = event["visual_check"]  # described before drafting (a look-v2-fast check)
                if not target.get("history"):  # edited while this draft was written: the reviewer's text stays
                    apply_draft(target, audit, directory)
                    record_chain.ensure(job["result"], now())
                    record_chain.append(job["result"], now(), "draft-written", [target], method=audit["method"],
                                        model_sha256=(audit.get("model_output") or {}).get("model_sha256"))
                elif described:
                    record_chain.ensure(job["result"], now())
                    record_chain.append(job["result"], now(), "description-written", [target],
                                        prompt_version=target["visual_check"].get("description_prompt_version"))
                timings.append({"id": event["id"], "draft_s": round(time.monotonic() - tick, 3)})
                write_json(job_path(job_id), job)
        with LOCK:
            job = read_job(job_id)
            job["result"]["drafts_pending"] = False
            job["drafting"] = {"status": "completed", "done": len(pending), "total": len(pending), "timings": timings,
                               "finished_at": now()}
            job["updated_at"] = now()
            write_json(job_path(job_id), job)
    except Exception as exc:
        if isinstance(exc, DeviceError):
            note_fault(exc)
            close_device()
        update_job(job_id, drafting={"status": "failed", "error": str(exc), "timings": timings})


def describe_candidate(job_id, event_id):
    """The description of a candidate's look-v2-fast visual check, written when a reviewer first opens it (UGen300).

    Runs in POOL, so it waits for any job or draft on the device and never splits a job's phases. The candidate's
    check gains the description and the record's hash chain a "description-written" entry; returns the check.
    """
    from . import device_pipeline
    directory = job_path(job_id).parent
    with LOCK:
        event = next(e for e in read_job(job_id)["result"]["events"] if e["id"] == event_id)
        if not device_pipeline.needs_description(event):
            return event.get("visual_check")
        event = json.loads(json.dumps(event))
    try:
        check = device_pipeline.describe(device_runtime(), event, directory / "frames")
    except DeviceError as exc:
        note_fault(exc)
        close_device()
        raise
    with LOCK:
        job = read_job(job_id)
        target = next(e for e in job["result"]["events"] if e["id"] == event_id)
        if device_pipeline.needs_description(target):
            target["visual_check"] = check
            record_chain.ensure(job["result"], now())
            record_chain.append(job["result"], now(), "description-written", [target],
                                prompt_version=check.get("description_prompt_version"))
            job["updated_at"] = now()
            write_json(job_path(job_id), job)
        return target["visual_check"]


def voice_record_path(job_id, name):
    return job_path(job_id).parent / "voice" / f"{name}.json"


def read_voice(job_id, name):
    """A transcription record of a job's voice note; one that an earlier process left queued or running is interrupted."""
    with VOICE_LOCK:  # the record and whether its transcription runs, read together (a finishing one writes done first)
        record = load_json(voice_record_path(job_id, name))
        live = (job_id, name) in VOICE
    if record.get("status") in ("queued", "running") and not live:
        record = {**record, "status": "interrupted", "error": "TraceBrief restarted before this note was transcribed; record or upload it again."}
    return record


def store_voice(job_id, audio: bytes, content_type, filename, language):
    """Keep an uploaded note under the job's voice/ folder and convert it for Whisper; returns (record name, upload facts).

    The original is kept as recorded (its SHA-256 names it); the 16 kHz mono WAV beside it is what the device hears.
    A file that is not audio, or longer than voice_note.MAX_SECONDS, is a ValueError and leaves nothing behind.
    """
    suffix = voice_note.extension(content_type, filename)
    digest = hashlib.sha256(audio).hexdigest()
    name = voice_note.key(digest, language)
    folder = job_path(job_id).parent / "voice"
    folder.mkdir(parents=True, exist_ok=True)
    original, wav = folder / f"{digest}{suffix}", folder / voice_note.wav_name(digest)
    with STORE_LOCK:
        if not original.is_file():
            part = original.with_name(original.name + f".{uuid.uuid4().hex[:8]}.part")
            part.write_bytes(audio)
            retried(lambda: os.replace(part, original))
        try:
            if wav.is_file():
                seconds = round(voice_note.wav_seconds(wav), 3)
            else:  # converted under another name and renamed when complete, so a reader never sees half a WAV
                part = wav.with_name(f"{digest}.{uuid.uuid4().hex[:8]}.part.wav")
                try:
                    seconds = voice_note.convert(original, part)
                    retried(lambda: os.replace(part, wav))
                finally:
                    part.unlink(missing_ok=True)
        except (ValueError, OSError, EOFError) as exc:
            original.unlink(missing_ok=True)
            wav.unlink(missing_ok=True)
            raise ValueError(str(exc)) from exc
    return name, {"audio_sha256": digest, "audio_file": original.name, "audio_type": (content_type or "").split(";")[0].strip(),
                  "audio_seconds": seconds, "wav_sha256": voice_note.sha256(wav)}


def transcribe_voice(job_id, name, upload, language):
    """Transcribe one stored note on the UGen300 (in POOL, so never inside a job's phases); writes its record."""
    path = voice_record_path(job_id, name)
    base = {**upload, "language_requested": language}
    try:
        write_json(path, {**base, "status": "running", "started_at": now()})
        record = voice_note.transcribe(device_runtime(), path.parent / voice_note.wav_name(upload["audio_sha256"]), language, upload)
        write_json(path, record)
        return record
    except Exception as exc:
        if isinstance(exc, DeviceError) and not isinstance(exc, OptionalModelConfigError):
            note_fault(exc)
            close_device()
        record = {**base, "status": "failed", "error": str(exc) if isinstance(exc, (DeviceError, ValueError)) else
                  f"Transcription failed: {type(exc).__name__}: {exc}", "failed_at": now()}
        write_json(path, record)
        return record


def submit_voice(job_id, name, upload, language):
    """The transcription of a stored note: the one already running or done, or a new one queued on the device."""
    path = voice_record_path(job_id, name)
    with VOICE_LOCK:
        future = VOICE.get((job_id, name))
        if future is None:
            if path.is_file() and load_json(path).get("status") == "done":
                return None
            write_json(path, {**upload, "language_requested": language, "status": "queued", "queued_at": now()})
            future = VOICE[(job_id, name)] = POOL.submit(transcribe_voice, job_id, name, upload, language)
            future.add_done_callback(lambda done: forget_voice(job_id, name, done))
    return future


def forget_voice(job_id, name, future):
    with VOICE_LOCK:
        if VOICE.get((job_id, name)) is future:
            del VOICE[(job_id, name)]


def translate_pending(job_id):
    """Write the Chinese form drafts of briefs that are missing one, changed since, or fell back to English.

    The local Qwen2.5-1.5B translates on the host CPU on either backend; without it the form prints
    the English. A brief edited while its translation was written keeps no translation. Progress is in
    the job's "translating" entry; each stored translation is an entry of the record's hash chain.
    """
    directory = job_path(job_id).parent
    try:
        if not near_miss.model_configured():
            update_job(job_id, translating={"status": "unavailable", "error": "The local language model (TRACEBRIEF_LLM_MODEL) is not "
                                            "configured, so the form prints the English text."})
            return
        events = read_job(job_id)["result"]["events"]
        pending = [e for e in events if e.get("status") != "dismissed" and
                   near_miss.translation_state(e) in ("missing", "stale", "fallback")]
        failed = []
        for done, event in enumerate(pending):
            update_job(job_id, translating={"status": "running", "done": done, "total": len(pending), "current": event["id"]})
            translation = near_miss.translate(event, ROOT, directory)
            if translation["errors"]:  # the model did not answer: nothing is stored, so the brief can be drafted again
                failed.append(f"{event['id']}: {translation['errors'][0]}")
                continue
            with LOCK:
                job = read_job(job_id)
                target = next(e for e in job["result"]["events"] if e["id"] == event["id"])
                if near_miss.source_sha256(target) == translation["source_sha256"]:
                    stamp = now()
                    translation["at"] = stamp
                    target["translation_zh"] = translation
                    record_chain.ensure(job["result"], stamp)
                    record_chain.append(job["result"], stamp, "translation-drafted", [target], method=translation["method"],
                                        model_sha256=translation.get("model_sha256"), prompt_version=translation["prompt_version"])
                    job["updated_at"] = stamp
                    write_json(job_path(job_id), job)
        if failed:
            update_job(job_id, translating={"status": "failed", "error": " ".join(failed), "done": len(pending) - len(failed),
                                            "total": len(pending)})
        else:
            update_job(job_id, translating={"status": "completed", "done": len(pending), "total": len(pending), "finished_at": now()})
    except Exception as exc:
        update_job(job_id, translating={"status": "failed", "error": str(exc)})


def chained_job(job_id):
    """A job record whose completed result has a hash chain; a record made before chains existed gets its first entry now."""
    with LOCK:
        job = read_job(job_id)
        if job.get("status") == "completed" and record_chain.ensure(job["result"], now()):
            job["updated_at"] = now()
            write_json(job_path(job_id), job)
    return job


def present(result):
    """A record as the workspace and the exports show it: each brief's evidence links, its Chinese-draft state, the chain's head."""
    shown = json.loads(json.dumps(result))
    for event in shown.get("events", []):
        event["evidence_coverage"] = evidence.coverage(event)
        event["translation_state"] = near_miss.translation_state(event)
    shown["evidence_coverage"] = evidence.summary(shown.get("events", []))
    shown["record_head"] = {"entries": len(record_chain.entries(result)), "sha256": record_chain.head(result)}
    return shown


def present_job(job):
    return {**job, "result": present(job["result"])} if job.get("result") else job


def source_video(job):
    """The video file a job reviewed, if it is still here: a bundled sample, an upload or a scanned NVR file."""
    source = job.get("source") or {}
    if source.get("id") and source.get("path"):
        try:
            return safe_file(ROOT / "data" / "samples", source["path"])
        except FileNotFoundError:
            return None
    url = str(source.get("video_url", ""))
    if url.startswith("/media/uploads/"):
        try:
            return safe_file(RUNTIME / "uploads", url.removeprefix("/media/uploads/"))
        except FileNotFoundError:
            return None
    scanned = Path((job.get("scan") or {}).get("path", ""))
    return scanned if scanned.suffix.lower() in MIME and scanned.is_file() else None


def scanned_video(record) -> Path | None:
    """The recording a scan job reviewed, while it is a video file inside the watch folder it was found in.

    record: the job's scan record, whose path is that folder joined with its file. A link (or Windows junction) that
    now leads outside the folder is not followed.
    """
    record = record if isinstance(record, dict) else {}
    path, relative = record.get("path"), record.get("file")
    if not (isinstance(path, str) and path and isinstance(relative, str) and relative):
        return None
    video, tail = Path(path), Path(relative).parts
    if video.suffix.lower() not in MIME or not 0 < len(tail) < len(video.parts) or video.parts[-len(tail):] != tail:
        return None
    try:
        inside = video.resolve().is_relative_to(Path(*video.parts[:-len(tail)]).resolve())
    except (OSError, RuntimeError):  # an unreadable link or a link loop
        return None
    return video if inside and video.is_file() else None


METHOD_LABELS = {
    "local-qwen-draft": "Local Qwen draft",
    "fixed-template": "Fixed template",
    "fixed-template-after-local-rejection": "Fixed template (model draft rejected by source checks)",
    "ugen300-qwen2-vl-draft": "UGen300 Qwen2-VL draft",
    "ugen300-qwen2.5-draft": "UGen300 Qwen2.5 draft",
}


def embedded_frame(url, alt, caption):
    """Inline one saved job frame as a data URI so the exported report stands alone."""
    relative = str(url or "").removeprefix("/media/jobs/")
    if not re.fullmatch(r"[a-f0-9]{16}/frames/[A-Za-z0-9_.-]+\.jpg", relative):
        return ""
    try:
        encoded = base64.b64encode(safe_file(RUNTIME / "jobs", relative).read_bytes()).decode("ascii")
    except FileNotFoundError:
        return "<p>Evidence image unavailable; consult the original video.</p>"
    return f"<figure><img style='width:100%;max-width:640px' alt='{html.escape(alt)}' src='data:image/jpeg;base64,{encoded}'><figcaption>{html.escape(caption)}</figcaption></figure>"


def visual_check_html(event):
    check = event.get("visual_check") or {}
    if check.get("status") not in ("confirmed", "check-suggested"):
        reason = check.get("reason", "Not run for this record.")
        return f"<h3 id='{html.escape(event.get('id', ''))}-look'>Visual check</h3><p class='meta'>Unavailable: {html.escape(reason)}</p>"
    seen = f"Forklift seen: {check['forklift']} · Person seen: {check['person']}"
    advice = ("" if check["status"] == "confirmed" else
              "<p><strong>The visual check did not see both a person and a forklift. Check whether this is a false candidate.</strong></p>")
    image = embedded_frame(check.get("crop_url"), f"Visual check crop at {check['time']:.2f} seconds",
                           "Crop around the predicted person and forklift boxes, as checked by the local vision-language model.")
    return (f"<h3 id='{html.escape(event.get('id', ''))}-look'>Visual check</h3><p class='meta'>{html.escape(check.get('runtime_label', 'Local Qwen2-VL-2B'))} · key frame at {check['time']:.2f}s · {html.escape(seen)}</p>"
            f"<p>{html.escape(check.get('description') or 'No description was generated for this check.')}</p>{advice}{image}")


COVERAGE_LABELS = {"linked": "", "needs-review": "Needs review · ", "accepted": "Accepted by the reviewer · ", "empty": ""}
BASIS_LABELS = {"detector-record": "detector record", "visual-check": "visual check, a model note", "citation": "cited observation"}


def coverage_html(event):
    """The evidence-link badge of one brief and its overview, sentence by sentence, each linked to its frame."""
    esc = lambda text: html.escape(str(text))
    coverage = event.get("evidence_coverage") or evidence.coverage(event)
    times = {o["id"]: o["time"] for o in event.get("observations", [])}
    rows = []
    for row in coverage["sentences"]:
        if row["supported"]:
            links = [f"<a href='#{esc(event.get('id', ''))}-look'>visual check</a>" if link == "visual-check" else
                     f"<a href='#{esc(link)}'>{times[link]:.2f}s</a>" for link in row["links"] if link == "visual-check" or link in times]
            rows.append(f"<li>{esc(row['text'])} <small>{esc(BASIS_LABELS[row['basis']])} → {' · '.join(links)}</small></li>")
        else:
            accepted = " Accepted as written by the reviewer." if row.get("accepted") else ""
            rows.append(f"<li class='unlinked'>{esc(row['text'])} <small>No evidence link: {esc(row['reason'])}{accepted}</small></li>")
    badge = (f"{coverage['supported']} of {coverage['total']} sentences linked" if coverage["total"] else "no overview")
    return (f"<p class='badge {esc(coverage['state'])}'>Evidence links · {esc(COVERAGE_LABELS[coverage['state']])}{esc(badge)}</p>"
            + (f"<ol class='sentences'>{''.join(rows)}</ol>" if rows else ""))


def supervisor_note_html(event):
    """The candidate's supervisor note (spoken and transcribed on the UGen300, or typed) and where it came from."""
    note = event.get("supervisor_note") or {}
    if not note.get("text"):
        return "<h3>Supervisor note</h3><p>None recorded.</p>"
    return (f"<h3>Supervisor note</h3><p style='white-space:pre-wrap'>{html.escape(note['text'])}</p>"
            f"<p class='meta'>{html.escape(voice_note.provenance(note, 'en'))}</p>")


def dismissal_html(event):
    reason = event.get("dismiss_reason") or {}
    if event.get("status") != "dismissed":
        return ""
    return f"<p class='label'>Dismissed: {html.escape(reason.get('label', 'reason not recorded'))}</p>"


def chain_html(result):
    """The record's hash chain as a table: what each entry did and the hashes that link it."""
    esc = lambda text: html.escape(str(text))
    entries = record_chain.entries(result)
    if "record_chain" not in result:
        return "<h2>Record hash chain</h2><p class='meta'>No hash chain recorded for this record.</p>"
    anchor = entries[0].get("anchor") if entries and isinstance(entries[0], dict) else None
    detector = anchor.get("detector") if isinstance(anchor, dict) else None
    if not isinstance(detector, dict) or any(not isinstance(e, dict) or not isinstance(e.get("events"), dict) for e in entries):
        return "<h2>Record hash chain</h2><p class='meta'>The recorded hash chain is malformed.</p>"
    rows = "".join(f"<tr><td>{esc(e.get('seq'))}</td><td>{esc(e.get('at', ''))}</td><td>{esc(e.get('action', ''))}</td>"
                   f"<td>{esc(', '.join(sorted(e['events'])) or '—')}</td><td><code>{esc(e.get('sha256', ''))}</code></td>"
                   f"<td><code>{esc(str(e.get('prev_sha256', ''))[:16])}…</code></td></tr>" for e in entries)
    return (f"<section><h2>Record hash chain</h2><p class='meta'>{len(entries)} entries · head <code>{esc(entries[-1].get('sha256', ''))}</code><br>"
            f"Anchored to the source video SHA-256 {esc(anchor.get('source_sha256', '—'))} and the detector "
            f"{esc(detector.get('sha256') or detector.get('revision') or '—')}. "
            "Check an exported JSON record with <code>python scripts/verify_record.py record.json</code>.</p>"
            f"<table class='chain'><tr><th>#</th><th>At</th><th>Action</th><th>Candidates</th><th>SHA-256</th><th>Previous</th></tr>{rows}</table></section>")


def export_html(result):
    esc = lambda text: html.escape(str(text))
    blocks = []
    for event in result["events"]:
        observation_blocks = []
        for o in event["observations"]:
            image = embedded_frame(o.get("frame_url"), f"Evidence frame at {o['time']:.2f} seconds", o.get("image_kind", "Original video frame"))
            observation_blocks.append(f"<li id='{esc(o['id'])}'><strong>{o['time']:.2f}s</strong> — {esc(o['text'])} <small>{esc(o['id'])}</small>{image}</li>")
        observations = "".join(observation_blocks)
        unknowns = "".join(f"<li>{esc(x)}</li>" for x in event["uncertainties"])
        questions = "".join(f"<li>{esc(x)}</li>" for x in event.get("review_questions", []))
        observed = near_miss.when(event, result, "en")
        playback = f"{near_miss.clock(event['start'])}–{near_miss.clock(event['end'])} into the recording"
        estimate = near_miss.ground_parts(event.get("ranking"), "en")  # a floor-calibrated camera only
        estimate = (f"<p class='meta'>Estimated distance (from the image): {esc(' · '.join(estimate))}<br>"
                    f"{esc(near_miss.GROUND_NOTE['en'])}</p>" if estimate else "")
        blocks.append(f"<section><p class='label'>{esc(event['status'])}</p>"
                      f"<p class='meta'>Observed incident time · {observed}<br>Playback window · {playback}</p>"
                      f"{dismissal_html(event)}<h2>{esc(event['title'])}</h2>{estimate}<p>{esc(event['summary'])}</p>{coverage_html(event)}{visual_check_html(event)}<h3>Linked observations</h3><ol>{observations}</ol><h3>Unresolved details</h3><ul>{unknowns}</ul><h3>Review questions</h3><ul>{questions}</ul><h3>Reviewer notes</h3><p>{esc(event.get('notes', '')) or 'None recorded.'}</p>{supervisor_note_html(event)}<p class='meta'>Draft method: {esc(METHOD_LABELS.get(event.get('generation_method'), event.get('generation_method') or 'not recorded'))}<br>Review history entries: {len(event.get('history', []))}</p></section>")
    scan = result.get("scan")
    camera = (f"<br>Camera: {esc(scan['camera_name'])}{' · ' + esc(scan['zone']) if scan.get('zone') else ''} · recording started "
              f"{esc(scan['start'])} (from the {esc(scan['start_source'].replace('_', ' '))})" if scan else "")
    links = evidence.summary(result["events"])
    linked = (f"<br>Evidence links: {links['supported']} of {links['sentences']} sentences in {links['briefs']} brief{'s' if links['briefs'] != 1 else ''}"
              f"{' · ' + str(links['needs_review']) + ' brief' + ('s' if links['needs_review'] != 1 else '') + ' need review' if links['needs_review'] else ''}"
              if links["sentences"] else "")
    head = record_chain.head(result)
    chained = f"<br>Record hash (head of {len(record_chain.entries(result))} chain entries): {esc(head)}" if head else ""
    return f"""<!doctype html><html lang='en'><meta charset='utf-8'><title>TraceBrief — {esc(result['title'])}</title><style>body{{font:16px/1.6 Arial,sans-serif;max-width:900px;margin:48px auto;color:#20313a;padding:24px}}h1{{font-size:36px}}h2{{font-size:25px}}h3{{font-size:17px}}.label{{text-transform:uppercase;font-size:12px;letter-spacing:1px;color:#146b62}}.meta,small{{color:#65747a;font-size:12px}}section{{border-top:1px solid #cbd5d8;padding:24px 0}}li{{margin-bottom:10px}}.badge{{display:inline-block;font-size:12px;font-weight:bold;color:#146b62;border:1px solid #d6e5d9;background:#eaf2ed;border-radius:4px;padding:2px 8px}}.badge.needs-review,.badge.accepted{{color:#8a6339;border-color:#e7d8bf;background:#fff8ed}}.sentences{{font-size:14px}}.sentences li.unlinked{{color:#8a6339}}.sentences a{{color:#146b62}}table.chain{{border-collapse:collapse;font-size:11px;width:100%}}table.chain td,table.chain th{{border:1px solid #cbd5d8;padding:4px;text-align:left;vertical-align:top}}code{{font-size:11px;word-break:break-all}}@media print{{body{{margin:0;max-width:none}}section{{break-inside:avoid}}}}</style><p class='label'>TraceBrief / Local incident review</p><h1>{esc(result['title'])}</h1><p>{esc(result['source_label'])}</p><p class='meta'>Created {esc(result['generated_at'])}<br>Source SHA-256: {esc(result['source_sha256'])}{camera}<br>{esc(result['hardware_label'])}<br>Search approach: {esc((result.get('search_profile') or {}).get('label', 'Earlier analysis; see recorded settings in JSON'))}{linked}{chained}</p><p>This document records candidate interactions for human review. It does not establish physical distance, contact, responsibility, or safety compliance. Each sentence of a brief is listed with the evidence it restates or cites; a sentence without one is marked for review.</p>{''.join(blocks) or '<section>No candidate events were found. This does not establish absence of risk.</section>'}{chain_html(result)}<footer class='meta'>Generated locally by TraceBrief. The original video and audit JSON should accompany formal review.</footer></html>"""


def export_record(result):
    """The portable record: evidence facts without machine-specific inference image paths, each brief's evidence links,
    and the hash chain that scripts/verify_record.py checks."""
    return present(record_chain.portable(result))


def export_form(result, lang="zh"):
    """The near-miss report form, Chinese or English, with the evidence frames embedded."""
    return near_miss.form_html(present(result), lang, embedded_frame)


class NeedsConfirmation(ValueError):
    """A brief with unsupported sentences was marked reviewed without the reviewer accepting them."""

    def __init__(self, sentences):
        count = len(sentences)
        super().__init__(f"{count} sentence{'s' if count != 1 else ''} of the overview {'have' if count != 1 else 'has'} no evidence link. "
                         "Cite an observation, for example [obs-2], remove the sentence, or confirm that you accept it as written.")
        self.sentences = sentences


def proposed_coverage(job, event_id, data):
    """The evidence links an edited overview would have; nothing is saved."""
    if job.get("status") != "completed":
        raise ValueError("Analysis has not completed")
    event = json.loads(json.dumps(next(e for e in job["result"]["events"] if e["id"] == event_id)))
    summary = data.get("summary", event.get("summary", ""))
    if not isinstance(summary, str) or len(summary) > 10000: raise ValueError("Invalid summary")
    changes = data.get("observations", [])
    if not isinstance(changes, list): raise ValueError("Invalid observations")
    texts = {c.get("id"): c.get("text") for c in changes if isinstance(c, dict) and isinstance(c.get("text"), str)}
    for observation in event.get("observations", []):
        observation["text"] = texts.get(observation["id"], observation["text"])[:10000]
    return evidence.coverage(event, summary)


def export_health():
    """What /api/health says about the exports: the browser that prints PDFs and the model that drafts the Chinese form."""
    browser = pdf.find_browser()
    return {"pdf_browser": pdf.label(browser), "form_translation_available": near_miss.model_configured()}


class Refused(Exception):
    """A request answered with an HTTP status other than 400, and a reason."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def allowed_host(host: str) -> bool:
    """A Host header this server answers state-changing requests for: an IP address, localhost, or a configured name.

    A web page on another site can make a browser send requests here; a name it controls that resolves to this
    machine (DNS rebinding) is refused because the Host header then carries that name.
    """
    try:
        name = (urlsplit(f"//{host}").hostname or "").rstrip(".").lower()
    except ValueError:
        return False
    extra = {h.strip().lower() for h in os.environ.get("TRACEBRIEF_ALLOWED_HOSTS", "").split(",") if h.strip()}
    if name in LOCAL_HOSTS | extra:
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


class ClientDisconnected(Exception):
    """The request socket stopped accepting reads or writes."""


class ClientStream:
    """Tag disconnects at the socket boundary, including reads and writes by the HTTP base handler."""

    def __init__(self, stream):
        self.stream = stream

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def read(self, size):
        return self.call(self.stream.read, size)

    def readline(self, size):
        return self.call(self.stream.readline, size)

    def write(self, data):
        return self.call(self.stream.write, data)

    @staticmethod
    def call(operation, arg):
        try:
            return operation(arg)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, TimeoutError) as exc:
            raise ClientDisconnected(type(exc).__name__) from exc


class Handler(BaseHTTPRequestHandler):
    server_version = "TraceBrief/0.1"
    timeout = REQUEST_TIMEOUT_S  # a stalled client does not hold a server thread forever

    def log_message(self, fmt, *args):
        sys.stderr.write(f"{self.log_date_time_string()} {fmt % args}\n")

    def setup(self):
        super().setup()
        self.rfile = ClientStream(self.rfile)
        self.wfile = ClientStream(self.wfile)

    def handle(self):
        try:
            super().handle()
        except ClientDisconnected as exc:
            sys.stderr.write(f"{self.log_date_time_string()} client disconnected ({exc})\n")

    def json_response(self, value, status=200):
        data = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD": self.wfile.write(data)

    def internal_error(self, exc, *, committed=False):
        """Log the traceback. Send 500 only while the response headers can still change."""
        traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
        if committed:
            self.close_connection = True
            return
        self.json_response({"error": f"Internal error ({type(exc).__name__}); see the server log."}, 500)

    def same_origin(self):
        """Refuse a POST or PATCH that a page of another site made the browser send (403).

        Browsers send Origin with cross-origin requests and with same-origin POST and PATCH; it must name this
        server as the Host header does. Requests without Origin (scripts, curl) are accepted from allowed hosts.
        """
        host = self.headers.get("Host")
        if host is not None and not allowed_host(host):
            raise Refused(403, f"Requests for host {host!r} are not accepted; open TraceBrief by its IP address or localhost, "
                               "or add the name to TRACEBRIEF_ALLOWED_HOSTS.")
        origin = self.headers.get("Origin")
        if origin is not None:
            parts = urlsplit(origin)
            if parts.scheme not in ("http", "https") or not host or parts.netloc.lower() != host.lower():
                raise Refused(403, "Requests from another site are not accepted.")

    def read_json(self, limit=1024*1024):
        n = int(self.headers.get("Content-Length", 0))
        if not 0 <= n <= limit: raise ValueError("Request is too large")
        kind = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if n and kind != "application/json":  # a form or text/plain body is what another site's page can send unasked
            raise Refused(415, "Send the request body as application/json")
        body = self.rfile.read(n)
        if len(body) != n: raise ClientDisconnected("request body ended early")
        value = json.loads(body or b"{}")
        if not isinstance(value, dict): raise ValueError("Request body must be a JSON object")
        return value

    def read_body(self, limit, too_large):
        """The raw request body, at most limit bytes."""
        size = int(self.headers.get("Content-Length", 0))
        if not 0 < size <= limit: raise ValueError(too_large if size else "The request has no body")
        data, remaining = [], size
        while remaining:
            chunk = self.rfile.read(min(65536, remaining))
            if not chunk: raise ValueError("Upload ended early")
            data.append(chunk); remaining -= len(chunk)
        return b"".join(data)

    def send_file(self, path):
        size = path.stat().st_size
        start, end = 0, size-1
        range_header = self.headers.get("Range")
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header)
            if not match: raise ValueError("Unsupported byte range")
            left, right = match.groups()
            if not (left or right): raise ValueError("Unsupported byte range")
            if left:
                start, end = int(left), min(int(right), end) if right else end
            elif right:
                start = max(0, size-int(right))
            if start >= size or start > end:
                self.send_response(416); self.send_header("Content-Range", f"bytes */{size}"); self.end_headers(); return
        content_type = MIME.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        committed = False
        try:
            with (nullcontext() if self.command == "HEAD" else path.open("rb")) as file:
                if file is not None:
                    file.seek(start)
                self.send_response(206 if range_header else 200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(end-start+1))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("X-Content-Type-Options", "nosniff")
                if range_header: self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                committed = True
                if file is None: return
                remaining = end-start+1
                while remaining:
                    data = file.read(min(65536, remaining))
                    if not data:
                        raise EOFError("Media file ended before the advertised content length.")
                    self.wfile.write(data)
                    remaining -= len(data)
        except ClientDisconnected:
            raise
        except Exception as exc:
            self.internal_error(exc, committed=committed)

    def do_HEAD(self): self.do_GET()

    def do_GET(self):
        url = urlparse(self.path)
        path = unquote(url.path)
        try:
            if path == "/api/health":
                if backend() == "hailo":
                    return self.json_response({**device_health(), **export_health()})
                model = os.environ.get("TRACEBRIEF_LLM_MODEL", "")
                return self.json_response({"ok": True, "version": "0.1.0", "backend": "cpu", "local_generation_available": bool(model and Path(model).is_file()), "visual_check_available": look_configured(), "hardware": "host-cpu", "offline": True,
                                           "resident_workers": cpu_pipeline.enabled(), "workers": cpu_pipeline.status(),
                                           "voice_notes": {"available": False, "reason": voice_note.CPU_MESSAGE}, **export_health()})
            if path == "/api/samples":
                rows = [{**{k:v for k,v in row.items() if k != "path"}, "video_url": f"/media/samples/{row['id']}"} for row in samples()]
                return self.json_response({"samples": rows})
            if path == "/api/search-profiles":
                profiles = search_profiles()
                return self.json_response({"default": profiles["default"], "profiles": [public_profile(p) for p in profiles["profiles"]],
                                           **({"reason": profiles["reason"]} if profiles.get("reason") else {})})
            if path in ("/api/scan/status", "/api/scan/candidates", "/api/scan/static") or path.startswith("/api/scan/cameras/"):
                scanner = SCAN["scanner"]
                if scanner is None:
                    return self.json_response({"enabled": False, "candidates": [], "nights": []})
                if path == "/api/scan/static":  # suggestions only; nothing is ignored until the supervisor accepts one
                    return self.json_response(scanner.static_suggestions(parse_qs(url.query).get("night", [None])[0] or None))
                match = re.fullmatch(r"/api/scan/cameras/([^/]{1,120})/still", path)
                if match:
                    return self.json_response(scanner.camera_still(match[1]))
                if path.startswith("/api/scan/cameras/"):
                    raise FileNotFoundError(path)
                if path == "/api/scan/status":
                    return self.json_response(scanner.status())
                query = {key: values[0] for key, values in parse_qs(url.query).items() if values and values[0]}
                return self.json_response(scanner.candidates(query.get("night"), query.get("camera"), query.get("verdict"),
                                                             query.get("sort", "severity")))
            match = re.fullmatch(r"/api/jobs/([a-f0-9]{16})/voice/([0-9a-f]{64}-(?:auto|zh|en))", path)
            if match:
                return self.json_response(read_voice(match[1], match[2]))
            match = re.fullmatch(r"/api/jobs/([a-f0-9]{16})(/export|/verify)?", path)
            if match:
                if not match[2]: return self.json_response(present_job(read_job(match[1])))
                if read_job(match[1])["status"] != "completed": return self.json_response({"error": "Analysis has not completed"}, 409)
                job = chained_job(match[1])
                query = parse_qs(url.query)
                if match[2] == "/verify":
                    video = source_video(job) if query.get("video", [""])[0] == "1" else None
                    record = export_record(job["result"])
                    # This job's own frames folder, named even when it is missing: its images then count as missing,
                    # rather than skipped. POST /api/verify keeps checking an exported record on its own.
                    report = record_chain.verify(record, workers.sha256(video) if video else None,
                                                 frames=job_path(match[1]).parent / "frames")
                    if report["ok"]:
                        notes = {event["id"]: note["text"] for event in record["events"]
                                 if isinstance(note := event.get("supervisor_note"), dict) and note.get("text")}
                        if notes:
                            report["supervisor_notes"] = notes
                    return self.json_response({**report, "video_checked": video is not None})
                form, lang = query.get("format", ["html"])[0], query.get("lang", ["zh"])[0]
                if form in ("form", "form-pdf") and lang not in near_miss.LANGUAGES: raise ValueError("The form language must be zh or en")
                suffix = {"json": "json", "html": "html", "pdf": "pdf", "form": f"form-{lang}.html", "form-pdf": f"form-{lang}.pdf"}.get(form)
                if form == "json": data = json.dumps(export_record(job["result"]), ensure_ascii=False, indent=2).encode(); mime="application/json"
                elif form == "html": data = export_html(present(job["result"])).encode(); mime="text/html; charset=utf-8"
                elif form == "form": data = export_form(job["result"], lang).encode(); mime="text/html; charset=utf-8"
                elif form in ("pdf", "form-pdf"):
                    document = export_html(present(job["result"])) if form == "pdf" else export_form(job["result"], lang)
                    try:
                        data = pdf.print_pdf(document); mime = "application/pdf"
                    except pdf.Unavailable as exc:
                        return self.json_response({"error": str(exc)}, 503)
                else: raise ValueError("Export must be html, json, pdf, form or form-pdf")
                self.send_response(200); self.send_header("Content-Type", mime)
                self.send_header("Content-Disposition", f'attachment; filename="TraceBrief-{match[1]}.{suffix}"')
                self.send_header("Content-Length", str(len(data))); self.end_headers()
                if self.command != "HEAD": self.wfile.write(data)
                return
            if path.startswith("/media/samples/"):
                row = next(r for r in samples() if r["id"] == path.rsplit("/", 1)[1])
                return self.send_file(safe_file(ROOT / "data" / "samples", row["path"]))
            if path.startswith("/media/uploads/"):
                return self.send_file(safe_file(RUNTIME / "uploads", path.removeprefix("/media/uploads/")))
            match = re.fullmatch(r"/media/scan-stills/([a-f0-9]{16}-\d{9}\.jpg)", path)
            if match and SCAN["scanner"] is not None:
                return self.send_file(safe_file(SCAN["scanner"].stills(), match[1]))
            match = re.fullmatch(r"/media/scan/([a-f0-9]{16})", path)
            if match:
                # The NVR file a scan job reviewed; its path was recorded by the scanner, never taken from the request.
                video = scanned_video(read_job(match[1]).get("scan"))
                if video is None: raise FileNotFoundError(path)
                return self.send_file(video)
            if path.startswith("/media/jobs/"):
                relative = path.removeprefix("/media/jobs/")
                if not re.fullmatch(r"[a-f0-9]{16}/frames/[A-Za-z0-9_.-]+\.jpg", relative): raise FileNotFoundError(path)
                return self.send_file(safe_file(RUNTIME / "jobs", relative))
            static_name = "index.html" if path == "/" else path.removeprefix("/static/").lstrip("/")
            return self.send_file(safe_file(ROOT / "web", static_name))
        except (FileNotFoundError, StopIteration): self.json_response({"error": "Not found"}, 404)
        except (ValueError, json.JSONDecodeError) as exc: self.json_response({"error": str(exc)}, 400)
        except ClientDisconnected: raise
        except Exception as exc: self.internal_error(exc)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            self.same_origin()
            if path == "/api/uploads":
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= MAX_UPLOAD: raise ValueError("Choose a video smaller than 500 MB")
                name = Path(unquote(self.headers.get("X-Filename", "video.mp4"))).name
                ext = Path(name).suffix.lower()
                if ext not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}: raise ValueError("Unsupported video format")
                upload_id = uuid.uuid4().hex[:16]
                target = RUNTIME / "uploads" / (upload_id+ext)
                target.parent.mkdir(parents=True, exist_ok=True)
                # Written under a .part name and renamed when complete; nothing of a failed upload stays behind.
                part = target.with_name(target.name + ".part")
                try:
                    with part.open("wb") as file:
                        remaining = size
                        while remaining:
                            data = self.rfile.read(min(65536, remaining))
                            if not data: raise ValueError("Upload ended early")
                            file.write(data); remaining -= len(data)
                    retried(lambda: os.replace(part, target))
                    # The duration scales the detection time limit; ffprobe reads it from any video it can open.
                    duration = media.duration(target)
                    if duration is None: raise ValueError("This file could not be read as a video; choose another file")
                    write_json(target.with_suffix(".json"), {"name": name, "path": target.name, "duration": duration})
                except BaseException:
                    part.unlink(missing_ok=True)
                    target.unlink(missing_ok=True)
                    raise
                return self.json_response({"id": upload_id, "filename": name}, 201)
            if path in ("/api/scan/ignore", "/api/scan/static/accept"):
                # The supervisor's decision: a camera's ignore zones and ignore objects, written to the site file.
                scanner = SCAN["scanner"]
                if scanner is None: return self.json_response({"error": "The overnight scan is not enabled"}, 409)
                body = self.read_json()
                if path == "/api/scan/ignore":  # "objects" left out keeps the camera's ignore objects as they are
                    return self.json_response(scanner.set_ignore(body.get("camera"), body.get("zones"), body.get("objects")))
                return self.json_response(scanner.accept_static(str(body.get("night") or ""), str(body.get("id") or ""), body.get("label"),
                                                                str(body.get("mode") or "object")))
            if path == "/api/verify":
                # An exported JSON record, checked against its own hash chain; nothing is stored.
                return self.json_response(record_chain.verify(self.read_json(MAX_RECORD)))
            match = re.fullmatch(r"/api/jobs/([a-f0-9]{16})/events/(event-\d{3,})/coverage", path)
            if match:
                return self.json_response(proposed_coverage(read_job(match[1]), match[2], self.read_json()))
            match = re.fullmatch(r"/api/jobs/([a-f0-9]{16})/events/(event-\d{3,})/description", path)
            if match:
                # A look-v2-fast check on the UGen300 has its description written when the candidate is first opened.
                job = read_job(match[1])
                if job["status"] != "completed": return self.json_response({"error": "Analysis has not completed"}, 409)
                event = next(e for e in job["result"]["events"] if e["id"] == match[2])
                check = event.get("visual_check") or {}
                if not check.get("description_pending"): return self.json_response({"visual_check": check})
                if backend() != "hailo": return self.json_response({"error": "Descriptions are written on the UGen300 backend"}, 409)
                future = POOL.submit(describe_candidate, match[1], match[2])
                try:
                    return self.json_response({"visual_check": future.result(timeout=DESCRIBE_WAIT_S)})
                except FutureTimeout:  # queued behind a job or a draft on the device; the caller asks again
                    return self.json_response({"status": "queued"}, 202)
                except DeviceError as exc:
                    return self.json_response({"error": str(exc)}, 503)
            match = re.fullmatch(r"/api/jobs/([a-f0-9]{16})/events/(event-\d{3,})/voice-note", path)
            if match:
                # A supervisor's spoken note: kept with the job, transcribed on the UGen300, returned as an editable draft.
                audio = self.read_body(voice_note.MAX_BYTES, "Keep the voice note under one minute (the file is too large)")
                kind = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if kind in ("text/plain", "multipart/form-data", "application/x-www-form-urlencoded"):
                    raise Refused(415, "Send the voice note as audio")  # what another site's page can send unasked
                job = read_job(match[1])
                if job["status"] != "completed": return self.json_response({"error": "Analysis has not completed"}, 409)
                next(e for e in job["result"]["events"] if e["id"] == match[2])
                if backend() != "hailo": return self.json_response({"error": voice_note.CPU_MESSAGE, "voice_notes": False}, 409)
                language = (self.headers.get("X-Language") or "auto").strip().lower()
                if language not in voice_note.LANGUAGES: raise ValueError("The note language must be auto, zh or en")
                name, upload = store_voice(match[1], audio, self.headers.get("Content-Type"),
                                           unquote(self.headers.get("X-Filename", "")), language)
                future = submit_voice(match[1], name, upload, language)
                if future is not None:
                    try:
                        future.result(timeout=VOICE_WAIT_S)
                    except FutureTimeout:  # queued behind a job or a draft on the device; the page asks GET .../voice/<name>
                        return self.json_response({"status": "queued", "name": name, **upload}, 202)
                record = read_voice(match[1], name)
                if record.get("status") == "failed":
                    return self.json_response({**record, "name": name}, 503)
                return self.json_response({**record, "name": name})
            match = re.fullmatch(r"/api/jobs/([a-f0-9]{16})/translations", path)
            if match:
                with LOCK:
                    job = read_job(match[1])
                    if job["status"] != "completed": return self.json_response({"error": "Analysis has not completed"}, 409)
                    if (job.get("translating") or {}).get("status") in {"queued", "running"}: return self.json_response(present_job(job), 202)
                    job["translating"] = {"status": "queued", "done": 0, "total": None}
                    write_json(job_path(match[1]), job)
                POOL.submit(translate_pending, match[1])
                return self.json_response(present_job(job), 202)
            match = re.fullmatch(r"/api/jobs/([a-f0-9]{16})/drafts", path)
            if match:
                first = self.read_json().get("candidate")
                if first is not None and (not isinstance(first, str) or not re.fullmatch(r"event-\d{3,}", first)): raise ValueError("Invalid candidate")
                with LOCK:
                    job = read_job(match[1])
                    if job["status"] != "completed": return self.json_response({"error": "Analysis has not completed"}, 409)
                    if not job["result"].get("drafts_pending"): return self.json_response(present_job(job))
                    if (job.get("drafting") or {}).get("status") in {"queued", "running"}: return self.json_response(present_job(job), 202)
                    job["drafting"] = {"status": "queued", "done": 0, "total": None}
                    write_json(job_path(match[1]), job)
                POOL.submit(draft_pending, match[1], first)
                return self.json_response(present_job(job), 202)
            if path == "/api/jobs":
                data = self.read_json()
                profiles = search_profiles()
                if profiles.get("reason"):
                    raise ValueError(profiles["reason"])
                if data.get("sample_id"):
                    source = dict(next(s for s in samples() if s["id"] == data["sample_id"]))
                    input_path = safe_file(ROOT / "data" / "samples", source["path"])
                    source["video_url"] = f"/media/samples/{source['id']}"
                elif isinstance(data.get("upload_id"), str) and re.fullmatch(r"[a-f0-9]{16}", data["upload_id"]):
                    meta = load_json(safe_file(RUNTIME / "uploads", data["upload_id"]+".json"))
                    input_path = safe_file(RUNTIME / "uploads", meta["path"])
                    source = {"name": meta["name"], "source_label": "User-provided video · locally stored", "video_url": f"/media/uploads/{meta['path']}"}
                    if meta.get("duration"):
                        source["duration"] = meta["duration"]
                else: raise ValueError("Select a sample or upload a video")
                profile_id = data.get("search_profile", profiles["default"])
                if not isinstance(profile_id, str): raise ValueError("Invalid search approach")
                profile = next((p for p in profiles["profiles"] if p["id"] == profile_id), None)
                if profile is None: raise ValueError("Only the compact detector (Fast search) runs on the UGen300 backend" if backend() == "hailo" else "Invalid search approach")
                inference_settings = load_json(safe_file(ROOT / "config", profile["settings_file"]))
                if not isinstance(inference_settings, dict): raise ValueError("Invalid local vision configuration")
                recorded_profile = public_profile(profile)
                job_id = uuid.uuid4().hex[:16]
                job = {"id": job_id, "status": "queued", "progress": 0, "message": "Queued for local analysis", "created_at": now(), "source": source,
                       "requested_vision_settings": inference_settings, "search_profile": recorded_profile}
                write_json(job_path(job_id), job)
                POOL.submit(process_job, job_id, input_path, source, json.loads(json.dumps(inference_settings)), json.loads(json.dumps(recorded_profile)))
                return self.json_response(job, 202)
            self.json_response({"error": "Not found"}, 404)
        except Refused as exc: self.json_response({"error": str(exc)}, exc.status)
        except (FileNotFoundError, StopIteration): self.json_response({"error": "Source not found"}, 404)
        except (ValueError, json.JSONDecodeError) as exc: self.json_response({"error": str(exc)}, 400)
        except ClientDisconnected: raise
        except Exception as exc: self.internal_error(exc)

    def do_PATCH(self):
        try:
            self.same_origin()
            match = re.fullmatch(r"/api/jobs/([a-f0-9]{16})/events/(event-\d{3,})", urlparse(self.path).path)
            if not match: return self.json_response({"error": "Not found"}, 404)
            job_id, event_id = match.groups()
            data = self.read_json()
            if "reviewer_notes" in data:
                data["notes"] = data["reviewer_notes"]
            with LOCK:
                job = read_job(job_id)
                if job["status"] != "completed": return self.json_response({"error": "Analysis has not completed"}, 409)
                stamp = now()
                record_chain.ensure(job["result"], stamp)  # a record made before chains existed; written only with this edit
                event = next(e for e in job["result"]["events"] if e["id"] == event_id)
                before = json.loads(json.dumps(event))
                for key in ("title", "summary", "notes"):
                    if key in data:
                        if not isinstance(data[key], str) or len(data[key]) > 10000: raise ValueError(f"Invalid {key}")
                        event[key] = data[key]
                event["reviewer_notes"] = event.get("notes", "")
                if "status" in data:
                    if not isinstance(data["status"], str) or data["status"] not in {"draft", "reviewed", "approved", "dismissed"}: raise ValueError("Invalid status")
                    event["status"] = data["status"]
                if "supervisor_note" in data:
                    note = voice_note.note_from_edit(data["supervisor_note"], job_path(job_id).parent, before.get("supervisor_note"), stamp)
                    if note is None:
                        event.pop("supervisor_note", None)
                    else:
                        event["supervisor_note"] = note
                if "observations" in data:
                    if not isinstance(data["observations"], list): raise ValueError("Invalid observations")
                    existing = {o["id"]:o for o in event["observations"]}
                    for change in data["observations"]:
                        if not isinstance(change, dict) or not isinstance(change.get("id"), str) or change["id"] not in existing or not isinstance(change.get("text"), str): raise ValueError("Invalid observation edit")
                        existing[change["id"]]["text"] = change["text"][:10000]
                if event["status"] == "dismissed" and ("status" in data or "dismiss_reason" in data):
                    # The code given now, or the one already recorded when an earlier dismissal is updated.
                    code = data.get("dismiss_reason") or (before.get("dismiss_reason") or {}).get("code")
                    if not isinstance(code, str) or code not in DISMISS_REASONS:
                        raise ValueError("Choose a reason for dismissing this candidate")
                    if code == "other" and not event.get("notes", "").strip():
                        raise ValueError("Add a reviewer note explaining why this candidate is dismissed")
                    event["dismiss_reason"] = {"code": code, "label": DISMISS_REASONS[code]}
                    if code == "other":
                        event["dismiss_reason"]["text"] = event["notes"].strip()
                elif event["status"] != "dismissed":
                    event.pop("dismiss_reason", None)
                # A brief is never marked reviewed with a sentence that has no evidence link, unless the reviewer accepts it.
                unlinked = [row["text"] for row in evidence.coverage(event)["sentences"] if not row["supported"]]
                accepted_now = []
                if event["status"] in {"reviewed", "approved"} and unlinked:
                    if data.get("accept_unsupported") is True:
                        accepted_now = [text for text in unlinked if text not in evidence.accepted(event)]
                        event["unsupported_accepted"] = {"sentences": unlinked, "at": stamp}
                    elif set(unlinked) - set(evidence.accepted(event)):
                        raise NeedsConfirmation([text for text in unlinked if text not in evidence.accepted(event)])
                    else:
                        event["unsupported_accepted"]["sentences"] = unlinked
                else:
                    event.pop("unsupported_accepted", None)
                entry = {"at": stamp, "action": "reviewer-edit", "previous_status": before["status"], "new_status": event["status"],
                         "changes": {k:{"before":before.get(k),"after":event.get(k)} for k in ("title","summary","notes","observations","status","dismiss_reason","supervisor_note") if before.get(k)!=event.get(k)},
                         "chain_seq": record_chain.next_seq(job["result"])}
                if accepted_now:
                    entry["accepted_unsupported"] = accepted_now
                event["history"].append(entry)
                if data.get("status") == "approved": event["approved_at"] = stamp
                elif event["status"] != "approved": event.pop("approved_at", None)
                record_chain.append(job["result"], stamp, "reviewer-edit", [event], event=event_id,
                                    **{k: v for k, v in entry.items() if k not in ("at", "action", "chain_seq")})
                states = [e["status"] for e in job["result"]["events"]]
                reviewed = sum(s in {"reviewed", "approved", "dismissed"} for s in states)
                job["result"]["review_status"] = "reviewed" if reviewed == len(states) else "partially-reviewed" if reviewed else "unreviewed"
                job["updated_at"] = now()
                write_json(job_path(job_id), job)
            shown = present(job["result"])
            return self.json_response({"event": next(e for e in shown["events"] if e["id"] == event_id), "result": shown})
        except (FileNotFoundError, StopIteration): self.json_response({"error": "Review not found"}, 404)
        except Refused as exc: self.json_response({"error": str(exc)}, exc.status)
        except NeedsConfirmation as exc: self.json_response({"error": str(exc), "unsupported": exc.sentences, "confirm": "accept_unsupported"}, 409)
        except record_chain.BrokenChain as exc: self.json_response({"error": str(exc), "chain_broken": True}, 409)
        except (ValueError, json.JSONDecodeError) as exc: self.json_response({"error": str(exc)}, 400)
        except ClientDisconnected: raise
        except Exception as exc: self.internal_error(exc)


def hold_runtime(runtime: Path):
    """Lock the runtime folder for this process: an open descriptor, or None while another live process holds it.

    The operating system drops the lock when the holding process ends, however it ends, so a server that crashed or
    was killed never blocks the next start. Keep the descriptor open until the process ends (release_runtime).
    """
    fd = os.open(runtime / "server.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):  # EAGAIN or EACCES: another process holds it
        os.close(fd)
        return None
    except BaseException:
        os.close(fd)
        raise
    return fd


def release_runtime(fd):
    os.close(fd)  # closing the descriptor drops the lock


def recover_interrupted(resuming=()):
    """Restore queued scans and mark other unfinished work interrupted."""
    for path in (RUNTIME / "jobs").glob("*/job.json"):
        try:
            recover_job(path, resuming)
        except Exception as exc:  # one unreadable record does not keep the server from starting
            print(f"TraceBrief: skipped {path} while recovering interrupted jobs: {type(exc).__name__}: {exc}", file=sys.stderr)


def recover_job(path: Path, resuming=()):
    """Recover one job record, using the site's queue to identify resumable scans."""
    job = load_json(path)
    if not isinstance(job, dict):
        raise ValueError("the record is not a JSON object")
    unfinished = job.get("status") in {"queued", "running"}
    if path.parent.name in resuming and (unfinished or job.get("scan_stalled")):
        job.pop("scan_stalled", None)
        job.update(status="queued", error=None, message="TraceBrief restarted. Queued to resume the overnight scan.")
        write_json(path, job)
    elif unfinished:
        job.update(status="failed", error="Application restarted before analysis completed.", message="Interrupted analysis. Start a new review.")
        write_json(path, job)
    elif (job.get("drafting") or {}).get("status") in {"queued", "running"}:
        job["drafting"] = {"status": "interrupted", "error": "Application restarted while drafting; open the review to draft again."}
        write_json(path, job)
    if (job.get("translating") or {}).get("status") in {"queued", "running"}:
        job["translating"] = {"status": "interrupted", "error": "Application restarted while the form was drafted; prepare it again."}
        write_json(path, job)


def main():
    parser = argparse.ArgumentParser(description="Run TraceBrief locally")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--site", default=os.environ.get("TRACEBRIEF_SITE"), help="site file of an overnight scan (default: TRACEBRIEF_SITE)")
    args = parser.parse_args()
    selected = backend()  # an invalid TRACEBRIEF_BACKEND stops here
    # Child interpreters, the frozen per-call scripts included, read the UTF-8 files this server writes.
    os.environ.setdefault("PYTHONUTF8", "1")
    RUNTIME.mkdir(parents=True, exist_ok=True)
    # Startup recovery rewrites unfinished records, so it waits until this process owns the runtime folder and its port.
    held = hold_runtime(RUNTIME)
    if held is None:
        print(f"TraceBrief: another TraceBrief server is already running with the runtime folder {RUNTIME}. "
              "Use that server, or stop it before starting again. Nothing was changed.", file=sys.stderr, flush=True)
        return 1
    scanner, resuming = None, set()
    if args.site:
        # Scan jobs take turns with uploads on the one analysis pool; an interrupted scan job resumes.
        from . import scan, site_config
        state = device_health if selected == "hailo" else lambda: {"backend": "cpu", "resident_workers": cpu_pipeline.enabled(), "workers": cpu_pipeline.status()}
        scanner = scan.Scanner(site_config.load(args.site), RUNTIME, submit=POOL.submit, device_state=state)
        resuming = {row["job_id"] for row in scanner.rows(
            "state IN ('queued', 'processing') AND job_id IS NOT NULL AND (backend = ? OR backend IS NULL)", selected)}
    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as exc:
        release_runtime(held)
        print(f"TraceBrief: cannot listen on {args.host}:{args.port} ({exc.strerror or exc}). Another program may be "
              "using the port; stop it or choose another port. Nothing was changed.", file=sys.stderr, flush=True)
        return 1
    recover_interrupted(resuming)
    if scanner is not None:
        SCAN["scanner"] = scanner
        scanner.start()
        print(f"TraceBrief: scanning {scanner.site['watch']} for site {scanner.site['id']}", flush=True)
    if selected == "hailo":
        # Load the device models before the first job; /api/health reports the state or the error.
        POOL.submit(warm_device)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # runs the shutdown below, as Ctrl+C does
    if selected == "hailo":
        print(f"TraceBrief: loading UGen300 backend (http://{args.host}:{args.port}/api/health)", flush=True)
    else:
        print(f"TraceBrief available at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()  # no new connections while the running work finishes
        if scanner is not None:
            scanner.stop(timeout=0)  # takes no new file; one in progress finishes or resumes at the next start
            if scanner.watchdog_pause and device_guard.armed():
                # Cancel queued work first. An active stall still owns the pool, and its models already loaded.
                # A phase that returned could have let later work (including model loading) start.
                POOL.shutdown(wait=False, cancel_futures=True)
                if scanner.active_stalls:
                    device_guard.finish(1)
        # Queued jobs are cancelled (recover_interrupted marks them at the next start); a running one finishes.
        print("Waiting for a running analysis" + (", then releasing the UGen300." if selected == "hailo" else "."),
              file=sys.stderr, flush=True)
        POOL.shutdown(wait=True, cancel_futures=True)
        if selected == "hailo":
            close_device()
        workers.close_all()  # the resident CPU workers; they also exit on their own when this process's pipes close
        release_runtime(held)


if __name__ == "__main__": sys.exit(device_guard.run(main))
