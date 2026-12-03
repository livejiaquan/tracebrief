"""Supervisor voice notes: a short spoken note per candidate, transcribed on the UGen300 and kept as editable text.

The review workspace records a note in the browser (MediaRecorder) or takes an audio file. The server keeps the
upload under the job's voice/ folder, converts it with ffmpeg to 16 kHz mono PCM (at most MAX_SECONDS) and has a
Whisper HEF transcribe it on the UGen300 (hailo_backend.HailoSpeech, loaded on first use). The transcript is only a
draft: the supervisor edits it in the candidate's "Supervisor note" field and saves it with the review, and the
candidate then carries the note as edited, with the audio's SHA-256, the model, the language and whether the
supervisor changed the machine transcript. The note is part of the candidate, so the record's hash chain covers it
(record_chain); a record made before voice notes has none and verifies as before.

Known limit: with HailoRT 5.3.2 a Chinese transcript can contain U+FFFD where the decoder split a character across
tokens (UNREADABLE); the workspace counts them and asks the supervisor to correct them. Whisper may also write some
Simplified characters; the supervisor corrects those like any other error.

Model choice. Whisper-Small for Chinese and for automatic language detection; English uses Small too, or Whisper-Base
with TRACEBRIEF_VOICE_EN_MODEL=base. On the UGen300 (2026-11-13, synthetic notes) Small wrote correct English and
usable Chinese drafts at a real-time factor of about 0.3; Base was about three times faster but garbled Chinese and
wrote "foreclift" for forklift.

The host CPU has no speech model: in CPU mode a note can be typed, not recorded (CPU_MESSAGE). Nothing is sent to a
cloud service.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import wave

from . import media

LANGUAGES = ("auto", "zh", "en")
SAMPLE_RATE = 16000
MAX_SECONDS = 60.0
MIN_SECONDS = 0.3
MAX_BYTES = 16 * 1024 * 1024  # a minute of browser Opus is well under 1 MB; an uncompressed WAV minute is about 11 MB
MAX_TEXT = 10000
# HailoRT 5.3.2's Whisper decoder turns a Chinese character whose bytes span two tokens into U+FFFD, in
# generate_all_text and generate_all_segments alike (UGen300, 2026-11-14: 5 in the 22 s test note, e.g. 倉庫 is 4 tokens).
# The transcript keeps them, so the supervisor sees where a character is missing and types it.
UNREADABLE = "\ufffd"
# Audio a browser records (MediaRecorder: WebM/Opus in Chromium and Edge, Ogg in Firefox, MP4 in Safari) or a phone saves.
TYPES = {"audio/webm": ".webm", "video/webm": ".webm", "audio/ogg": ".ogg", "audio/opus": ".opus", "audio/wav": ".wav",
         "audio/x-wav": ".wav", "audio/wave": ".wav", "audio/vnd.wave": ".wav", "audio/mpeg": ".mp3", "audio/mp3": ".mp3",
         "audio/mp4": ".m4a", "audio/x-m4a": ".m4a", "video/mp4": ".mp4", "audio/aac": ".aac", "audio/flac": ".flac",
         "audio/x-flac": ".flac", "audio/3gpp": ".3gp"}
EXTENSIONS = set(TYPES.values()) | {".oga"}
SHA256 = re.compile(r"[0-9a-f]{64}")
MODELS = {"zh": "whisper_small", "auto": "whisper_small", "en": "whisper_small"}
CPU_MESSAGE = ("Voice notes need the UGen300: they are transcribed on the device (TRACEBRIEF_BACKEND=hailo), and the host "
               "CPU has no speech model. Type the supervisor note instead.")
# What a stored note copies from its transcription record (voice/<audio>-<language>.json).
MACHINE_KEYS = ("audio_sha256", "audio_file", "audio_seconds", "wav_sha256", "language_requested", "language",
                "language_source", "transcript", "unreadable_characters", "model", "transcription_seconds", "real_time_factor", "transcribed_at")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def model_key(language: str, environ=None) -> str:
    """The manifest key of the Whisper HEF for a language: Small, or Base for English with TRACEBRIEF_VOICE_EN_MODEL=base."""
    if language not in LANGUAGES:
        raise ValueError("The note language must be auto, zh or en")
    environ = os.environ if environ is None else environ
    if language == "en" and environ.get("TRACEBRIEF_VOICE_EN_MODEL", "").strip().lower() == "base":
        return "whisper_base"
    return MODELS[language]


def extension(content_type: str | None, filename: str | None) -> str:
    """The file extension to keep an upload under, from its type or its name; anything else is refused."""
    kind = (content_type or "").split(";")[0].strip().lower()
    if kind in TYPES:
        return TYPES[kind]
    suffix = Path(filename or "").suffix.lower()
    if kind in ("", "application/octet-stream") and suffix in EXTENSIONS:
        return suffix
    raise ValueError("Send the note as audio (WebM, Ogg, WAV, MP3, M4A, AAC or FLAC)")


def key(audio_sha256: str, language: str) -> str:
    """The name of a transcription record: one per recording and requested language."""
    if not isinstance(audio_sha256, str) or not SHA256.fullmatch(audio_sha256):
        raise ValueError("Invalid audio SHA-256")
    if language not in LANGUAGES:
        raise ValueError("The note language must be auto, zh or en")
    return f"{audio_sha256}-{language}"


def wav_name(audio_sha256: str) -> str:
    """The converted copy of a recording, beside the original (which may itself be a WAV)."""
    return f"{audio_sha256}.16k.wav"


def convert(source: Path, target: Path) -> float:
    """The note as 16 kHz mono 16-bit WAV (ffmpeg); returns its length in seconds.

    A file ffmpeg cannot read, with no sound, shorter than MIN_SECONDS or longer than MAX_SECONDS is a ValueError and
    leaves no WAV behind. The length is counted from the decoded samples: a browser's WebM recording often has no
    duration in its header.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        process = subprocess.run([media.ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(source), "-vn",
                                  "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le",
                                  "-t", str(MAX_SECONDS + 1), "-f", "wav", "-y", str(target)],
                                 capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        target.unlink(missing_ok=True)
        raise ValueError(f"The audio could not be converted: {exc}") from exc
    if process.returncode != 0 or not target.is_file():
        target.unlink(missing_ok=True)
        detail = (process.stderr or "").strip().splitlines()
        raise ValueError("This file could not be read as audio" + (f" ({detail[-1]})" if detail else "") + "; record the note again")
    seconds = wav_seconds(target)
    if seconds > MAX_SECONDS + 0.05:
        target.unlink(missing_ok=True)
        raise ValueError(f"The note is longer than {MAX_SECONDS:g} seconds; keep it to one minute")
    if seconds < MIN_SECONDS:
        target.unlink(missing_ok=True)
        raise ValueError("The recording is empty or too short to transcribe")
    return round(seconds, 3)


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / float(handle.getframerate() or SAMPLE_RATE)


def samples(path: Path):
    """The WAV's samples as float32 in [-1, 1), what Speech2Text takes."""
    import numpy as np
    with wave.open(str(path), "rb") as handle:
        if handle.getframerate() != SAMPLE_RATE or handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise ValueError("The converted note is not 16 kHz mono 16-bit PCM")
        pcm = handle.readframes(handle.getnframes())
    return np.ascontiguousarray((np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0).astype("<f4"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_language(text: str) -> str | None:
    """zh when most letters of the transcript are CJK characters, en when most are Latin; None for no letters."""
    cjk = len(re.findall(r"[㐀-鿿豈-﫿]", text or ""))
    latin = len(re.findall(r"[A-Za-z]", text or ""))
    if not cjk and not latin:
        return None
    return "zh" if cjk * 3 >= latin else "en"  # a CJK character carries about as much as a short English word


def transcribe(runtime, wav: Path, language: str, upload: dict) -> dict:
    """Transcribe one converted note on the UGen300; returns the transcription record kept as voice/<key>.json.

    runtime is the process's HailoRuntime (runtime.speech loads the Whisper HEF on first use). upload: the stored
    audio's sha256, file name and seconds, and the WAV's sha256. A device failure propagates (DeviceError).
    """
    name = model_key(language)
    model = runtime.speech(name)
    result = model.transcribe(samples(wav), None if language == "auto" else language)
    detected = detect_language(result["text"]) if language == "auto" else language
    seconds = float(upload["audio_seconds"])
    return {"status": "done", **upload, "language_requested": language, "language": detected,
            "language_source": "requested" if language != "auto" else "script of the transcript",
            "transcript": result["text"], "unreadable_characters": result["text"].count(UNREADABLE),
            "segments": result.get("segments", []), "model": runtime.speech_record(name),
            "transcription_seconds": result["seconds"],
            "real_time_factor": round(result["seconds"] / seconds, 3) if seconds else None, "transcribed_at": now()}


def note_from_edit(value, folder: Path, before: dict | None, stamp: str) -> dict | None:
    """The candidate's supervisor note after a save: value is {"text", "audio_sha256"?, "language"?} from the workspace.

    Empty text removes the note. With audio_sha256 the note is that recording's transcript as the supervisor left it:
    the machine fields come from its transcription record (never from the request) and edited_by_supervisor says
    whether the text differs from the transcript. Without it the note was typed. An unchanged note is returned as it
    was, so saving the review again changes nothing.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("Invalid supervisor note")
    text = value.get("text", "")
    if not isinstance(text, str) or len(text) > MAX_TEXT:
        raise ValueError("Invalid supervisor note")
    if not text.strip():
        return None
    audio = value.get("audio_sha256")
    before = before if isinstance(before, dict) else None
    if not audio:
        if before and before.get("source") == "typed" and before.get("text") == text:
            return before
        return {"source": "typed", "text": text, "written_at": stamp}
    language = value.get("language", "auto")
    name = key(audio, language)
    if before and before.get("source") == "voice" and (before.get("audio_sha256"), before.get("language_requested")) == (audio, language):
        if before.get("text") == text:
            return before
        machine = {k: before[k] for k in MACHINE_KEYS if k in before}
    else:
        path = Path(folder) / "voice" / f"{name}.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise ValueError("This voice note has no transcript on record; record or upload it again") from None
        if record.get("status") != "done":
            raise ValueError("This voice note has not been transcribed yet; wait for the transcript or record it again")
        machine = {k: record[k] for k in MACHINE_KEYS if k in record}
    transcript = machine.get("transcript") or ""
    return {"source": "voice", "text": text, **machine,
            "edited_by_supervisor": text.strip() != transcript.strip(), "written_at": stamp}


LANGUAGE_NAMES = {"zh": {"zh": "中文", "en": "英文"}, "en": {"zh": "Chinese", "en": "English"}}


def provenance(note: dict, lang: str = "en") -> str:
    """One line on where a note came from, for the exports and the near-miss form (plain text, not escaped)."""
    if not isinstance(note, dict) or not note.get("text"):
        return ""
    zh = lang == "zh"
    if note.get("source") != "voice":
        return "主管輸入" if zh else "Typed by the supervisor"
    model = (note.get("model") or {}).get("name") or "Whisper"
    spoken = LANGUAGE_NAMES["zh" if zh else "en"].get(note.get("language"), note.get("language") or ("未知" if zh else "unknown"))
    audio = str(note.get("audio_sha256", ""))[:16]
    seconds = note.get("audio_seconds")
    if zh:
        edited = "主管已修改轉寫文字" if note.get("edited_by_supervisor") else "轉寫文字未經修改"
        length = f"{seconds:.0f} 秒錄音，" if isinstance(seconds, (int, float)) else ""
        return f"主管語音備註：{length}由 UGen300 上的 {model} 轉寫（{spoken}）；{edited}。錄音 SHA-256 {audio}…"
    edited = "edited by the supervisor" if note.get("edited_by_supervisor") else "transcript not edited"
    length = f"{seconds:.0f} s spoken note" if isinstance(seconds, (int, float)) else "Spoken note"
    return f"{length}, transcribed on the UGen300 by {model} ({spoken}); {edited}. Audio SHA-256 {audio}…"

