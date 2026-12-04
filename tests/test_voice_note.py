"""Supervisor voice notes: transcribed on the UGen300 (a fake Speech2Text), kept as edited text, hashed with the record.

The device is the fake hailo_platform of tests/conftest.py; the audio is a tone written here and converted by the real
ffmpeg, so these tests check what is stored, sent to the device, printed and refused, not what Whisper hears.
"""
import base64
from concurrent.futures import Future
import hashlib
import io
import json
import math
from pathlib import Path
import re
import struct
from urllib.parse import parse_qs, urlsplit
import wave

import pytest

from conftest import needs_ffmpeg
from tracebrief import device_guard, hailo_backend, near_miss, record_chain, server, voice_note
from tracebrief.hailo_backend import DeviceError, HailoRuntime

JOB = "eeeeeeeeeeeeeeee"
ZH = "堆高機在充電區離揀貨員不到一公尺。沒有人受傷。"
EN = "The forklift came within one metre of a picker. No injury."


def tone(seconds=3.0, rate=8000, channels=2) -> bytes:
    """A WAV of a 440 Hz tone: another rate and channel count than Whisper's, so the conversion is exercised."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        frames = (struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * n / rate))) * channels for n in range(int(seconds * rate)))
        handle.writeframes(b"".join(frames))
    return buffer.getvalue()


def make_result():
    event = {"id": "event-001", "start": 1.0, "end": 9.0, "status": "draft", "title": "Person beside forklift", "summary": "",
             "notes": "", "reviewer_notes": "", "history": [], "uncertainties": [], "review_questions": [],
             "observations": [{"id": "event-001-obs-1", "time": 2.0,
                               "text": "At 2s: Predicted person and forklift boxes are close but do not overlap in the image."}]}
    result = {"id": JOB, "title": "Warehouse interaction 01", "source_label": "Synthetic", "source_sha256": "a" * 64,
              "generated_at": "2026-11-14T01:00:00+00:00", "hardware_label": "UGen300", "events": [event],
              "review_status": "unreviewed"}
    record_chain.start(result, "2026-11-14T01:00:01+00:00")
    return result


class SyncPool:
    """POOL, running each task at once (or holding it until run() when held)."""

    def __init__(self, held=False):
        self.held, self.tasks = held, []

    def submit(self, function, *args):
        future = Future()
        self.tasks.append((future, function, args))
        if not self.held:
            self.run()
        return future

    def run(self):
        while self.tasks:
            future, function, args = self.tasks.pop(0)
            future.set_result(function(*args))


def handler(path, command="POST", body=b"", headers=None):
    value = object.__new__(server.Handler)
    value.path, value.command = path, command
    value.headers = {"Content-Length": str(len(body)), **(headers or {})}
    value.rfile = io.BytesIO(body)
    value.responses, value.sent = [], []
    value.json_response = lambda answer, status=200: value.responses.append((status, answer))
    value.send_response = lambda status: value.sent.append(("status", status))
    value.send_header = lambda name, content: value.sent.append((name, content))
    value.end_headers = lambda: None
    value.wfile = io.BytesIO()
    return value


def send(audio, language="auto", content_type="audio/wav", filename="note.wav", *, job_id=JOB, event_id="event-001"):
    request = handler(f"/api/jobs/{job_id}/events/{event_id}/voice-note", body=audio,
                      headers={"Content-Type": content_type, "X-Language": language, "X-Filename": filename})
    request.do_POST()
    return request.responses[0]


def patch(note, *, job_id=JOB, event_id="event-001", **fields):
    body = json.dumps({"supervisor_note": note, **fields}).encode()
    request = handler(f"/api/jobs/{job_id}/events/{event_id}", "PATCH", body, {"Content-Type": "application/json"})
    request.read_json = lambda limit=None: json.loads(body)
    request.do_PATCH()
    return request.responses[0]


@pytest.fixture
def speech_manifest(manifest, tmp_path):
    """The conftest manifest with both Whisper HEFs pinned."""
    value = json.loads(manifest.read_text(encoding="utf-8"))
    for key in ("whisper_small", "whisper_base"):
        path = tmp_path / "hefs" / f"{key}.hef"
        path.write_bytes(f"fixture {key} hef".encode())
        value["models"][key] = {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "source": "test fixture"}
    manifest.write_text(json.dumps(value), encoding="utf-8")
    return manifest


@pytest.fixture
def device(fake_hailo, speech_manifest, tmp_path, monkeypatch):
    """A completed job on the hailo backend, with a fake UGen300 runtime and a pool that runs at once."""
    fake = fake_hailo()
    runtime = HailoRuntime(speech_manifest, tmp_path)
    monkeypatch.setenv("TRACEBRIEF_BACKEND", "hailo")
    monkeypatch.setattr(server, "RUNTIME", tmp_path / "runtime")
    monkeypatch.setattr(server, "POOL", SyncPool())
    monkeypatch.setattr(server, "DEVICE", {"runtime": runtime, "error": None})
    server.write_json(server.job_path(JOB), {"id": JOB, "status": "completed", "result": make_result()})
    return fake, runtime


# The device model

def test_whisper_loads_on_the_first_note_only_and_takes_its_turn(fake_hailo, speech_manifest, tmp_path):
    import numpy as np
    fake = fake_hailo()
    runtime = HailoRuntime(speech_manifest, tmp_path)
    assert fake.speeches == [] and fake.genai == [("load", "vlm")]  # nothing loaded before a note is recorded
    audio = np.zeros(16000, dtype=np.float32)
    first = runtime.speech("whisper_small").transcribe(audio, "zh")
    runtime.speech("whisper_small").transcribe(audio, None)
    assert len(fake.speeches) == 1 and fake.genai == [("load", "vlm"), ("load", "speech")]
    assert [t["language"] for t in fake.transcriptions] == ["zh", None]
    assert first["text"] == ZH and len(first["segments"]) == 2 and first["seconds"] >= 0
    assert runtime.turns.last == "speech" and not fake.overlaps
    record = runtime.speech_record("whisper_small")
    assert record["name"] == "Whisper-Small" and record["sha256"] == json.loads(speech_manifest.read_text())["models"]["whisper_small"]["sha256"]
    assert runtime.speech_state()["loaded"] == ["whisper_small"]


def test_a_whisper_hef_that_does_not_match_its_hash_is_not_loaded(fake_hailo, speech_manifest, tmp_path):
    fake = fake_hailo()
    runtime = HailoRuntime(speech_manifest, tmp_path)
    (tmp_path / "hefs" / "whisper_small.hef").write_bytes(b"another build")
    with pytest.raises(DeviceError, match="whisper_small HEF SHA-256 mismatch"):
        runtime.speech("whisper_small")
    assert fake.speeches == []


def test_without_a_whisper_entry_voice_notes_say_what_is_missing(fake_hailo, manifest, tmp_path, monkeypatch):
    fake_hailo()
    runtime = HailoRuntime(manifest, tmp_path)
    with pytest.raises(DeviceError, match="has no 'whisper_small' HEF entry"):
        runtime.speech("whisper_small")
    monkeypatch.setitem(server.DEVICE, "error", None)
    health = server.voice_health(runtime)
    assert health["available"] is False and "whisper_small" in health["reason"]


def test_a_failed_load_is_not_tried_again_in_the_same_process(fake_hailo, speech_manifest, tmp_path):
    fake = fake_hailo()
    runtime = HailoRuntime(speech_manifest, tmp_path)
    fake.speech_load_error = RuntimeError("HAILO_OUT_OF_PHYSICAL_DEVICES")
    with pytest.raises(DeviceError, match="Restart TraceBrief"):
        runtime.speech("whisper_small")
    fake.speech_load_error = None
    with pytest.raises(DeviceError, match="HAILO_OUT_OF_PHYSICAL_DEVICES"):
        runtime.speech("whisper_small")
    assert fake.speeches == [] and server.voice_health(runtime)["available"] is False


def test_under_the_guard_closing_the_runtime_keeps_whisper(fake_hailo, speech_manifest, tmp_path, monkeypatch):
    monkeypatch.setenv("TRACEBRIEF_DEVICE_GUARD", "on")
    monkeypatch.setattr(device_guard, "EXIT", lambda code: None)
    monkeypatch.setattr(device_guard, "handle_signals", lambda: None)
    device_guard.reset()
    try:
        fake = fake_hailo()
        runtime = HailoRuntime(speech_manifest, tmp_path)
        model = runtime.speech("whisper_small")
        runtime.close()
        assert not fake.speeches[0].released and ("release", "speech") not in fake.genai
        assert any(item is model.s2t for item in device_guard.KEPT)
    finally:
        device_guard.reset()


def test_the_model_follows_the_language():
    assert voice_note.model_key("zh") == voice_note.model_key("auto") == voice_note.model_key("en") == "whisper_small"
    assert voice_note.model_key("en", {"TRACEBRIEF_VOICE_EN_MODEL": "base"}) == "whisper_base"
    assert voice_note.model_key("zh", {"TRACEBRIEF_VOICE_EN_MODEL": "base"}) == "whisper_small"
    with pytest.raises(ValueError):
        voice_note.model_key("fr")
    assert voice_note.detect_language(ZH) == "zh" and voice_note.detect_language(EN) == "en"
    assert voice_note.detect_language("堆高機 forklift 2 號") == "zh" and voice_note.detect_language(" ... ") is None


@pytest.mark.parametrize("kind, name, ok", [("audio/webm;codecs=opus", "", ".webm"), ("audio/ogg", "x", ".ogg"),
                                            ("application/octet-stream", "memo.m4a", ".m4a"), ("", "memo.WAV", ".wav"),
                                            ("video/mp4", "clip.mp4", ".mp4"), ("text/plain", "note.wav", None),
                                            ("application/octet-stream", "note.exe", None)])
def test_only_audio_is_kept(kind, name, ok):
    if ok:
        assert voice_note.extension(kind, name) == ok
    else:
        with pytest.raises(ValueError):
            voice_note.extension(kind, name)


# Through the server

def test_on_the_host_cpu_a_note_is_typed_not_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACEBRIEF_BACKEND", "cpu")
    monkeypatch.setattr(server, "RUNTIME", tmp_path / "runtime")
    server.write_json(server.job_path(JOB), {"id": JOB, "status": "completed", "result": make_result()})
    status, answer = send(b"RIFF....WAVE")
    assert status == 409 and answer["error"] == voice_note.CPU_MESSAGE
    assert not (tmp_path / "runtime" / "jobs" / JOB / "voice").exists()
    request = handler("/api/health", "GET")
    request.do_GET()
    assert request.responses[0][1]["voice_notes"] == {"available": False, "reason": voice_note.CPU_MESSAGE}
    status, answer = patch({"text": "Repaint the walkway at dock 3."})
    note = answer["event"]["supervisor_note"]
    assert status == 200 and note["source"] == "typed" and note["text"] == "Repaint the walkway at dock 3."
    assert "audio_sha256" not in note and "edited_by_supervisor" not in note
    assert record_chain.verify(server.export_record(server.read_job(JOB)["result"]))["ok"]
    assert "Typed by the supervisor" in near_miss.form_html(server.read_job(JOB)["result"], "en")


@needs_ffmpeg
def test_a_spoken_note_is_transcribed_on_the_device_then_saved_as_the_supervisor_edits_it(device, tmp_path):
    fake, runtime = device
    audio = tone(3.0)
    digest = hashlib.sha256(audio).hexdigest()
    status, answer = send(audio, "zh")
    assert status == 200 and answer["status"] == "done" and answer["transcript"] == ZH, answer
    assert answer["audio_sha256"] == digest and answer["audio_seconds"] == 3.0 and answer["language"] == "zh"
    assert answer["model"]["name"] == "Whisper-Small" and answer["model"]["sha256"] == runtime.speech_models["whisper_small"]["sha256"]
    assert fake.transcriptions == [{"path": str(tmp_path / "hefs" / "whisper_small.hef"), "language": "zh", "samples": 48000,
                                    "timeout_ms": 120000}]
    folder = tmp_path / "runtime" / "jobs" / JOB / "voice"
    assert sorted(p.name for p in folder.iterdir()) == sorted([f"{digest}.wav", f"{digest}.16k.wav", f"{digest}-zh.json"])
    assert (folder / f"{digest}.wav").read_bytes() == audio  # the recording as it was sent, beside what the device heard
    assert hashlib.sha256((folder / f"{digest}.16k.wav").read_bytes()).hexdigest() == answer["wav_sha256"]
    assert send(audio, "zh")[0] == 200 and len(fake.transcriptions) == 1  # the same recording is not transcribed twice
    request = handler(f"/api/jobs/{JOB}/voice/{digest}-zh", "GET")
    request.do_GET()
    assert request.responses[0][1]["transcript"] == ZH

    edited = "堆高機在充電區離揀貨員不到一公尺。沒有人受傷。週一前重畫人行通道。"
    status, answer = patch({"text": edited, "audio_sha256": digest, "language": "zh"})
    note = answer["event"]["supervisor_note"]
    assert status == 200 and note["source"] == "voice" and note["text"] == edited and note["transcript"] == ZH
    assert note["edited_by_supervisor"] is True and note["audio_sha256"] == digest and note["language"] == "zh"
    assert note["model"]["file"] == "whisper_small.hef" and note["audio_seconds"] == 3.0
    job = server.read_job(JOB)
    event = job["result"]["events"][0]
    assert event["history"][-1]["changes"]["supervisor_note"]["after"]["text"] == edited
    entries = record_chain.entries(job["result"])
    assert entries[-1]["action"] == "reviewer-edit" and entries[-1]["events"]["event-001"] == record_chain.event_sha256(event)
    assert record_chain.verify(server.export_record(job["result"]))["ok"]

    # Saving the review again leaves the note as it was; the record still verifies, and a changed note does not.
    assert patch({"text": edited, "audio_sha256": digest, "language": "zh"})[1]["event"]["supervisor_note"] == note
    tampered = server.export_record(server.read_job(JOB)["result"])
    tampered["events"][0]["supervisor_note"]["edited_by_supervisor"] = False
    assert not record_chain.verify(tampered)["ok"]

    form = server.export_form(server.read_job(JOB)["result"], "zh")
    assert "主管備註" in form and "週一前重畫人行通道" in form and "主管已修改轉寫文字" in form and "Whisper-Small" in form
    english = server.export_form(server.read_job(JOB)["result"], "en")
    assert "Supervisor note" in english and "edited by the supervisor" in english and digest[:16] in english
    report = server.export_html(server.present(server.read_job(JOB)["result"]))
    assert "<h3>Supervisor note</h3>" in report and "週一前重畫人行通道" in report


@needs_ffmpeg
def test_a_note_left_as_transcribed_is_not_marked_edited_and_auto_detects_the_language(device):
    fake, _ = device
    audio = tone(2.0)
    status, answer = send(audio, "auto", "audio/webm", "note.webm")  # a WAV under a browser's type still converts
    assert status == 200 and answer["language"] == "en" and answer["language_source"] == "script of the transcript"
    assert fake.transcriptions[-1]["language"] is None
    note = patch({"text": EN, "audio_sha256": answer["audio_sha256"], "language": "auto"})[1]["event"]["supervisor_note"]
    assert note["edited_by_supervisor"] is False and note["language_requested"] == "auto"


@needs_ffmpeg
def test_english_can_use_whisper_base(device, monkeypatch):
    fake, _ = device
    monkeypatch.setenv("TRACEBRIEF_VOICE_EN_MODEL", "base")
    status, answer = send(tone(1.0), "en")
    assert status == 200 and answer["model"]["name"] == "Whisper-Base" and fake.transcriptions[-1]["path"].endswith("whisper_base.hef")


@needs_ffmpeg
def test_a_note_over_a_minute_or_not_audio_is_refused_and_nothing_stays(device, tmp_path):
    folder = tmp_path / "runtime" / "jobs" / JOB / "voice"
    status, answer = send(tone(61.0, rate=4000, channels=1))
    assert status == 400 and "longer than 60 seconds" in answer["error"]
    status, answer = send(b"this is not audio at all" * 10)
    assert status == 400 and "could not be read as audio" in answer["error"]
    assert not folder.exists() or list(folder.iterdir()) == []
    assert send(b"hello", content_type="text/plain")[0] == 415
    assert send(tone(1.0), language="fr")[0] == 400


def test_the_machine_fields_come_from_the_stored_transcript_not_the_request(device):
    status, answer = patch({"text": "Note", "audio_sha256": "b" * 64, "language": "zh", "transcript": "forged"})
    assert status == 400 and "no transcript on record" in answer["error"]
    assert "supervisor_note" not in server.read_job(JOB)["result"]["events"][0]


@needs_ffmpeg
def test_a_note_queued_behind_a_job_is_answered_later_and_an_interrupted_one_says_so(device, monkeypatch):
    pool = SyncPool(held=True)
    monkeypatch.setattr(server, "POOL", pool)
    monkeypatch.setattr(server, "VOICE_WAIT_S", 0)
    status, answer = send(tone(1.0), "en")
    assert status == 202 and answer["status"] == "queued"
    request = handler(f"/api/jobs/{JOB}/voice/{answer['name']}", "GET")
    request.do_GET()
    assert request.responses[0][1]["status"] == "queued"
    pool.run()
    request = handler(f"/api/jobs/{JOB}/voice/{answer['name']}", "GET")
    request.do_GET()
    assert request.responses[0][1]["status"] == "done" and request.responses[0][1]["transcript"] == EN
    # A record an earlier process left queued has no transcription running in this one.
    path = server.voice_record_path(JOB, f"{'c' * 64}-zh")
    server.write_json(path, {"status": "queued"})
    request = handler(f"/api/jobs/{JOB}/voice/{'c' * 64}-zh", "GET")
    request.do_GET()
    assert request.responses[0][1]["status"] == "interrupted"


@needs_ffmpeg
def test_characters_the_device_could_not_decode_are_counted_for_the_supervisor(device):
    fake, _ = device
    fake.transcript = lambda audio, language: "夜班檢討，2號\ufffd倫\ufffd。沒有損\ufffd"  # as HailoRT 5.3.2 decoded the 22 s test note
    status, answer = send(tone(1.0), "zh")
    assert status == 200 and answer["unreadable_characters"] == 3
    note = patch({"text": "夜班檢討，2號倉庫。沒有損壞", "audio_sha256": answer["audio_sha256"], "language": "zh"})[1]["event"]["supervisor_note"]
    assert note["unreadable_characters"] == 3 and note["edited_by_supervisor"] is True and "\ufffd" not in note["text"]


@needs_ffmpeg
@pytest.mark.parametrize("stage", ["load", "transcribe"])
def test_voice_failures_on_the_device_take_the_device_fault_path(device, stage):
    fake, runtime = device
    failure = RuntimeError("libhailort failed with error: 98 (HAILO_LIBUSB_FAILURE)")
    if stage == "load":
        fake.speech_load_error = failure
    else:
        def fail_transcription(audio, language):
            raise failure
        fake.transcript = fail_transcription
    status, answer = send(tone(1.0), "zh")
    assert status == 503 and answer["status"] == "failed" and str(failure) in answer["error"]
    assert "replug the USB-C cable" in answer["error"]
    if stage == "transcribe":
        assert answer["error"].startswith("UGen300 transcription failed: RuntimeError: ")
    assert server.device_health()["last_fault"]["message"] == answer["error"]  # the badge shows the fault
    assert server.DEVICE["runtime"] is None and fake.vdevices[0].released  # unguarded: the next note reloads


@needs_ffmpeg
@pytest.mark.parametrize("repaired", ["hef", "manifest"])
def test_a_whisper_hash_mismatch_marks_voice_unavailable_until_repaired(device, tmp_path, speech_manifest, repaired):
    fake, runtime = device
    hef = tmp_path / "hefs" / "whisper_small.hef"
    original = hef.read_bytes()
    hef.write_bytes(b"wrong build")
    status, answer = send(tone(1.0), "zh")
    assert status == 503 and "SHA-256 mismatch" in answer["error"]
    assert not fake.speeches and server.DEVICE["runtime"] is runtime
    health = server.device_health()
    assert health["last_fault"] is None
    assert not health["voice_notes"]["available"] and health["voice_notes"]["reason"] == answer["error"]
    if repaired == "hef":
        hef.write_bytes(original)
    else:
        value = json.loads(speech_manifest.read_text(encoding="utf-8"))
        value["models"]["whisper_small"]["sha256"] = hashlib.sha256(hef.read_bytes()).hexdigest()
        speech_manifest.write_text(json.dumps(value), encoding="utf-8")
    assert server.device_health()["voice_notes"]["available"]


@needs_ffmpeg
def test_unreadable_whisper_hef_is_cached_until_the_file_changes(device, tmp_path, monkeypatch):
    fake, runtime = device
    hef = tmp_path / "hefs" / "whisper_small.hef"

    def open_hef(path, *args, **kwargs):
        if path == hef:
            raise PermissionError("Whisper file cannot be read")
        return open(path, *args, **kwargs)

    assert server.device_health()["voice_notes"]["available"]
    with monkeypatch.context() as patch:
        patch.setattr(hailo_backend, "open", open_hef, raising=False)
        status, answer = send(tone(1.0), "zh")
    assert status == 503 and "Whisper file cannot be read" in answer["error"]
    health = server.device_health()
    assert not health["voice_notes"]["available"] and health["voice_notes"]["reason"] == answer["error"]
    assert health["last_fault"] is None and server.DEVICE["runtime"] is runtime and not fake.speeches
    replacement = hef.with_suffix(".new")
    replacement.write_bytes(hef.read_bytes())
    replacement.replace(hef)
    assert server.device_health()["voice_notes"]["available"]


def test_a_record_made_before_voice_notes_verifies_and_a_removed_note_leaves_no_trace(device):
    job = server.read_job(JOB)
    assert "supervisor_note" not in job["result"]["events"][0]
    assert record_chain.verify(server.export_record(job["result"]))["ok"]
    patch({"text": "Check camera 2."})
    status, answer = patch({"text": "   "})
    assert status == 200 and "supervisor_note" not in answer["event"]
    job = server.read_job(JOB)
    assert "supervisor_note" not in job["result"]["events"][0]
    assert record_chain.verify(server.export_record(job["result"]))["ok"]
    assert len(record_chain.entries(job["result"])) == 3
    assert "None recorded." in server.supervisor_note_html(job["result"]["events"][0])
    assert "<th>Supervisor note</th><td>—</td>" in near_miss.form_html(job["result"], "en")


def test_health_on_the_device_reports_voice_notes(device):
    device  # noqa: B018 (the fixture sets up the runtime)
    health = server.device_health()
    assert health["voice_notes"]["available"] is True and health["voice_notes"]["loaded"] == []
    assert health["voice_notes"]["pinned"] == ["whisper_small", "whisper_base"] and health["voice_notes"]["reason"] is None


def test_health_reports_voice_notes_unavailable_when_the_pinned_hef_is_missing(device, tmp_path):
    (tmp_path / "hefs" / "whisper_small.hef").unlink()
    health = server.device_health()["voice_notes"]
    assert health["available"] is False and health["pinned"] == ["whisper_base"]
    assert "whisper_small" in health["reason"] and "missing" in health["reason"]


@pytest.mark.parametrize("problem", ["path", "hash", "probe"])
def test_health_reports_voice_notes_unavailable_when_whisper_cannot_be_probed(device, speech_manifest, monkeypatch, problem):
    value = json.loads(speech_manifest.read_text(encoding="utf-8"))
    entry = value["models"]["whisper_small"]
    if problem == "path":
        entry["file"] = ["whisper.hef"]
    elif problem == "hash":
        entry["sha256"] = "z" * 64
    else:
        is_file = Path.is_file

        def probe(path):
            if path.name == "whisper_small.hef":
                raise PermissionError(path)
            return is_file(path)

        monkeypatch.setattr(Path, "is_file", probe)
    speech_manifest.write_text(json.dumps(value), encoding="utf-8")

    health = server.device_health()["voice_notes"]
    assert not health["available"] and health["pinned"] == ["whisper_base"]
    assert "whisper_small" in health["reason"]


@needs_ffmpeg
def test_a_replaced_or_deleted_recording_of_a_saved_note_fails_verification(device, tmp_path, monkeypatch):
    audio = tone(2.0)
    digest = hashlib.sha256(audio).hexdigest()
    assert send(audio, "zh")[0] == 200
    assert patch({"text": ZH, "audio_sha256": digest, "language": "zh"})[0] == 200
    record = server.export_record(server.read_job(JOB)["result"])
    report = record_chain.verify(record)
    assert report["ok"] and report["audio_checked"] == 2, report["problems"]
    folder = tmp_path / "runtime" / "jobs" / JOB / "voice"
    (folder / f"{digest}.wav").write_bytes(tone(2.5))  # another recording under the same name
    report = record_chain.verify(record)
    assert not report["ok"] and "differs from the one its note names" in report["broken"]["reason"]
    (folder / f"{digest}.wav").unlink()
    (folder / f"{digest}.16k.wav").unlink()
    reasons = " ".join(p["reason"] for p in record_chain.verify(record)["problems"])
    assert reasons.count("is missing") == 2
    empty_runtime = tmp_path / "empty-runtime"
    empty_runtime.mkdir()
    monkeypatch.setattr(server, "RUNTIME", empty_runtime)
    report = record_chain.verify(record)
    assert report["ok"] is True and report["audio_checked"] == 0


def get_json(path):
    request = handler(path, "GET")
    request.do_GET()
    [(status, body)] = request.responses
    assert status == 200, body
    return body


def download(job_id, format):
    request = handler(f"/api/jobs/{job_id}/export?format={format}&lang=en", "GET")
    request.do_GET()
    assert ("status", 200) in request.sent, request.responses
    return request.wfile.getvalue()


@pytest.fixture
def scanned_candidate(tmp_path, fake_hailo, speech_manifest, monkeypatch):
    from test_scan import hailo_scan

    runtime = tmp_path / "runtime"
    monkeypatch.setattr(server, "RUNTIME", runtime)
    monkeypatch.setattr(server, "POOL", SyncPool())
    files = ("CAM01_20261104_221500.mp4", "CAM02_20261104_230000.mp4")
    _, _, _, scanner = hailo_scan(tmp_path, runtime, fake_hailo, speech_manifest, monkeypatch, files)
    monkeypatch.setattr(server, "SCAN", {"scanner": scanner})
    try:
        while scanner.run_once():
            pass
        rows = scanner.rows()
        assert len(rows) == 2 and all(row["state"] == "done" for row in rows), rows
        morning = get_json("/api/scan/candidates")
        assert len(morning["events"]) == 2
        link = parse_qs(urlsplit(morning["events"][0]["url"]).query)
        job_id, event_id = link["review"][0], link["candidate"][0]
        job = get_json(f"/api/jobs/{job_id}")
        assert job["status"] == "completed" and any(event["id"] == event_id for event in job["result"]["events"])
        yield job_id, event_id, Path(job["scan"]["path"])
    finally:
        server.close_device()


@pytest.fixture
def scanned_note(scanned_candidate):
    job_id, event_id, video = scanned_candidate
    status, voice = send(tone(1.0), "en", job_id=job_id, event_id=event_id)
    assert status == 200 and voice["transcript"] == EN, voice
    edited = "Repaint the pedestrian lane before the next shift."
    status, saved = patch({"text": edited, "audio_sha256": voice["audio_sha256"], "language": "en"},
                          job_id=job_id, event_id=event_id)
    assert status == 200 and saved["event"]["supervisor_note"]["edited_by_supervisor"] is True, saved
    return job_id, event_id, video, edited


@needs_ffmpeg
def test_a_morning_review_exports_and_verifies_the_edited_voice_note(scanned_note, monkeypatch):
    job_id, event_id, _, edited = scanned_note
    printed = []
    pdf = b"%PDF-1.4\n"
    monkeypatch.setattr(server.pdf, "print_pdf", lambda document: printed.append(document) or pdf)

    form = download(job_id, "form").decode("utf-8")
    record = json.loads(download(job_id, "json"))
    report = get_json(f"/api/jobs/{job_id}/verify")
    candidate = next(event for event in record["events"] if event["id"] == event_id)
    assert candidate["supervisor_note"]["text"] == edited
    assert candidate["supervisor_note"]["transcript"] == EN
    assert report["ok"] is True and report["audio_checked"] == 2, report
    head = record["record_head"]["sha256"]
    assert head == report["head"] and re.fullmatch(r"[0-9a-f]{64}", head)
    assert f"<code>{head}</code>" in form and edited in form
    assert report.get("supervisor_notes") == {event_id: edited}
    assert download(job_id, "form-pdf") == pdf
    assert f"<code>{head}</code>" in printed[0] and edited in printed[0]


@needs_ffmpeg
def test_the_verifier_checks_the_files_and_chain_head_from_the_form(scanned_note, tmp_path):
    from test_record_chain import verify_cli

    job_id, event_id, video, edited = scanned_note
    form = download(job_id, "form").decode("utf-8")
    footer = form[form.rindex("<footer>"):]  # the document's hashes; each candidate's page prints the same two
    video_hash, head = re.findall(r"<code>([0-9a-f]{64})</code>", footer)
    assert set(re.findall(r"<code>([0-9a-f]{64})</code>", form)) == {video_hash, head}
    assert hashlib.sha256(video.read_bytes()).hexdigest() == video_hash
    frames = server.job_path(job_id).parent / "frames"
    embedded = re.search(r"src='data:image/jpeg;base64,([^']+)'", form)
    assert embedded and any(path.read_bytes() == base64.b64decode(embedded[1]) for path in frames.glob("*.jpg"))
    exported = tmp_path / "record.json"
    exported.write_bytes(download(job_id, "json"))
    args = ("--video", str(video), "--frames", str(frames))

    verified = verify_cli(exported, *args, "--head", head)
    assert verified.returncode == 0, verified.stdout + verified.stderr
    assert "The head matches" in verified.stdout and "evidence images match" in verified.stdout
    record = json.loads(exported.read_bytes())
    note = next(event["supervisor_note"] for event in record["events"] if event["id"] == event_id)
    assert note["text"] == edited
    note["text"] = "Leave the lane as it is."
    exported.write_text(json.dumps(record), encoding="utf-8")
    changed = verify_cli(exported, *args, "--head", head)
    assert changed.returncode == 1 and "differs from its last recorded state" in changed.stdout

    record_chain.start(record, server.now())
    record = server.present(record)
    exported.write_text(json.dumps(record), encoding="utf-8")
    rebuilt = verify_cli(exported, *args, "--head", head)
    assert rebuilt.returncode == 1 and "is not the expected head" in rebuilt.stdout
    assert "also:" not in rebuilt.stdout, rebuilt.stdout


@needs_ffmpeg
def test_a_scanned_record_reports_a_replaced_source_and_skips_a_missing_one(scanned_candidate):
    job_id, _, video = scanned_candidate
    url = f"/api/jobs/{job_id}/verify?video=1"
    original = get_json(url)
    assert original["video_checked"] is True and original["ok"] is True, original

    video.write_bytes(b"a replacement recording")
    changed = get_json(url)
    assert changed["video_checked"] is True and changed["ok"] is False
    assert "is not the anchored source" in changed["broken"]["reason"]

    video.unlink()
    missing = get_json(url)
    assert missing["video_checked"] is False and missing["ok"] is True
    assert missing["head"] == original["head"] and missing["problems"] == []
