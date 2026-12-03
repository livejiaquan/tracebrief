"""Frame sampling for the overnight scan: stream timestamps, keyframe-only decoding, optional hardware decode.

The single-clip path (compact_vision.analyze_video, frozen) decodes every frame with OpenCV and times
each kept frame as index / fps. A night of footage is mostly decoding, so the scan reads frames from
ffmpeg instead, in one of two modes:

- keyframes: when the stream's keyframes are no further apart than the sampling interval, the
  decoder skips all other frames (-skip_frame nokey) and the first keyframe at or after each
  sampling time is kept;
- all: otherwise every frame is decoded and the first one at or after each sampling time is kept.

Either way a kept frame is timed by its presentation timestamp (pts x time base, from the stream
start), so a variable-frame-rate export keeps true times, and its decoded bytes are handed over so
evidence images and crops come from the pixels the detector saw. Within a scan the detector, the
evidence frames and the crops all use these same decoded pixels. They are not guaranteed to equal the
pixels of the single-clip path: ffmpeg's bgr24 output matched OpenCV's FFmpeg backend on the bundled
samples on Linux, but OpenCV's Windows wheels ship their own FFmpeg build (and may use another backend),
so colour conversion can differ slightly there and a scan and a single-clip run of the same file need
not give identical detections.
Hardware decoding (vaapi, qsv, d3d11va) is used only after a test decode of the file succeeds;
otherwise frames are decoded in software and the reason is recorded.

The decoder is chosen per recording (choose_decoder), from the codec and keyframe gap already probed:
H.264 whose keyframes are at most one sampling interval apart is decoded keyframes-only in software,
the cheapest path for it; anything else (H.265, other codecs, longer keyframe gaps) goes to the
system's hardware decoder (d3d11va on Windows, vaapi elsewhere) when a test second decodes, else to
software. Decoding every frame on the hardware decoder, the select filter runs before hwdownload, so
only the kept frames are copied back to system memory. QSV is never chosen automatically: as wired it
ignores -skip_frame and decodes every frame. The site's "hwaccel" (a method, or "off") and "decode"
("keyframes", "all") settings force a path instead. decode_path() names the path a file used.

Only the standard library is imported at module level; numpy is needed to iterate frames.
"""
from __future__ import annotations

from collections import deque
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time

from . import media

EPSILON = 0.001  # a timestamp this close below a sampling time counts as on it (pts x 1/30 can round below)
KEYFRAME_PROBE_SECONDS = 120
RESUME_WINDOWS = (10, 60, 600)  # seconds before a resume point searched, in turn, for a real keyframe
# Per method: the decoder options before -i, and the filters that bring frames back to system memory.
HWACCEL = {
    "vaapi": (["-hwaccel", "vaapi", "-hwaccel_output_format", "vaapi"], "hwdownload,format=nv12"),
    "qsv": (["-hwaccel", "qsv", "-hwaccel_output_format", "qsv"], "hwdownload,format=nv12"),
    "d3d11va": (["-hwaccel", "d3d11va", "-hwaccel_output_format", "d3d11"], "hwdownload,format=nv12"),
}
AUTO_ORDER = {"nt": ("d3d11va",), "posix": ("vaapi",)}  # never qsv: it ignores -skip_frame and decodes every frame
# What ffmpeg prints when a hardware decoder could not start or quietly went back to software.
HW_FAILURE = re.compile(r"fail|error|not supported|unsupported|impossible|no device|cannot", re.I)
SHOWINFO = re.compile(r"\bn:\s*(\d+)\s+pts:\s*(\S+)\s+pts_time:\S+.*?\bs:(\d+)x(\d+)")
TIME_BASE = re.compile(r"config in time_base:\s*(\d+)/(\d+)")
DECODE_ERROR = re.compile(r"Error (?:submitting packet to decoder|while decoding)|Decoder thread returned error", re.I)
CACHE: dict = {}


class SamplingError(RuntimeError):
    """ffmpeg stopped or sent a frame the sampler cannot place; message says which file and why."""


def _run(command, timeout=60):
    return subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)


def _number(value):
    try:
        number = float(Fraction(str(value))) if "/" in str(value) else float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return number if math.isfinite(number) else None


def probe(video) -> dict:
    """The facts of the first video stream the sampler needs, from ffprobe; ValueError when there is none."""
    entries = ("stream=codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,time_base,start_pts,start_time,duration:"
               "stream_tags=creation_time:format=duration,start_time:format_tags=creation_time")
    try:
        process = _run([media.ffprobe(), "-v", "error", "-select_streams", "v:0", "-show_entries", entries,
                        "-of", "json", str(video)])
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"ffprobe could not run: {exc}") from exc
    data = json.loads(process.stdout or "{}") if process.returncode == 0 else {}
    streams = data.get("streams") or []
    if not streams:
        error = (process.stderr.strip().splitlines() or ["no video stream"])[-1]
        raise ValueError(f"{Path(video).name} has no readable video stream: {error}")
    stream, container = streams[0], data.get("format") or {}
    time_base = str(stream.get("time_base") or "1/90000")
    start_pts = stream.get("start_pts")
    start = _number(stream.get("start_time")) if start_pts is None else float(int(start_pts) * Fraction(time_base))
    average, nominal = _number(stream.get("avg_frame_rate")), _number(stream.get("r_frame_rate"))
    tags = {**(container.get("tags") or {}), **(stream.get("tags") or {})}
    stream_duration, container_duration = _number(stream.get("duration")), _number(container.get("duration"))
    # Video timestamps are relative to the stream start; some container durations include a leading offset.
    decode_duration = stream_duration or (container_duration - max(0.0, start or 0.0) if container_duration else None)
    return {"codec": stream.get("codec_name"), "pix_fmt": stream.get("pix_fmt"), "width": int(stream["width"]), "height": int(stream["height"]),
            "fps": average or nominal, "nominal_fps": nominal, "time_base": time_base,
            "start_pts": int(start_pts) if start_pts is not None else round((start or 0) / Fraction(time_base)),
            "start_time": start or 0.0,
            "duration": container_duration or stream_duration, "decode_duration": decode_duration,
            "creation_time": tags.get("creation_time"),
            # avg != r_frame_rate is ffprobe's sign of a variable frame rate
            "variable_rate": bool(average and nominal and abs(average - nominal) > 0.01)}


def keyframes(video, seconds=KEYFRAME_PROBE_SECONDS) -> list[float]:
    """Keyframe times in the first seconds of the stream, from packet flags (nothing is decoded)."""
    try:
        process = _run([media.ffprobe(), "-v", "error", "-select_streams", "v:0", "-read_intervals", f"%+{seconds}",
                        "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", str(video)], timeout=120)
    except (OSError, subprocess.SubprocessError):
        return []
    times = []
    for line in process.stdout.splitlines():
        fields = line.strip().split(",")
        if len(fields) >= 2 and "K" in fields[1] and _number(fields[0]) is not None:
            times.append(_number(fields[0]))
    return sorted(times)


def plan(info: dict, keyframe_times: list[float], sample_fps: float, decode: str = "auto") -> dict:
    """Keyframes-only when keyframes are at most one sampling interval apart (or the site asks); else every frame."""
    interval = 1 / float(sample_fps)
    gaps = [b - a for a, b in zip(keyframe_times, keyframe_times[1:])]
    gap = round(max(gaps), 4) if gaps else None
    tolerance = 0.5 / info["fps"] if info.get("fps") else 0.0
    if decode == "keyframes":
        mode, reason = "keyframes", "keyframe-only decoding is set in the site file"
    elif decode == "all":
        mode, reason = "all", "decoding every frame is set in the site file"
    elif gap is None:
        mode, reason = "all", f"fewer than two keyframes in the first {KEYFRAME_PROBE_SECONDS} s"
    elif gap <= interval + tolerance + EPSILON:
        mode, reason = "keyframes", f"keyframes at most {gap:g} s apart, within the {interval:g} s sampling interval"
    else:
        mode, reason = "all", f"keyframes up to {gap:g} s apart, more than the {interval:g} s sampling interval"
    return {"mode": mode, "reason": reason, "sample_fps": float(sample_fps), "interval_s": interval,
            "keyframe_gap_s": gap, "keyframes_probed": len(keyframe_times)}


def next_time(time_s: float, sample_fps: float) -> float:
    """The sampling time after a kept frame at time_s: the select filter's st(0, ...) below."""
    return (math.floor((time_s + EPSILON) * sample_fps) + 1) / sample_fps


def select(sample_fps: float, start_offset: float, resume_at: float = 0.0) -> str:
    """Keep the first frame at or after each multiple of the interval from the stream start (and resume_at)."""
    rate, t = f"{float(sample_fps):.12g}", f"(t-{start_offset:.9f}+{EPSILON})"
    return f"select='if(gte({t},max(ld(0),{resume_at:.9f})),st(0,(floor({t}*{rate})+1)/{rate})+1,0)'"


def passthrough() -> list[str]:
    """-fps_mode passthrough (ffmpeg 5.1+), or -vsync passthrough on older builds: one output per kept frame."""
    key = ("fps_mode", media.ffmpeg())
    if key not in CACHE:
        try:
            text = _run([media.ffmpeg(), "-hide_banner", "-h", "long"]).stdout
        except (OSError, subprocess.SubprocessError):
            text = ""
        CACHE[key] = ["-fps_mode", "passthrough"] if "-fps_mode" in text else ["-vsync", "passthrough"]
    return CACHE[key]


def hwaccels() -> list[str]:
    """The hardware decoders this ffmpeg build was compiled with."""
    key = ("hwaccels", media.ffmpeg())
    if key not in CACHE:
        try:
            lines = _run([media.ffmpeg(), "-hide_banner", "-hwaccels"]).stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            lines = []
        CACHE[key] = [line.strip() for line in lines[1:] if line.strip() and ":" not in line]
    return CACHE[key]


def check_hwaccel(video, method: str) -> str | None:
    """Decode one second of the file with the method; None when it worked, else the reason it did not."""
    options, download = HWACCEL[method]
    try:
        process = _run([media.ffmpeg(), "-hide_banner", "-nostats", "-loglevel", "warning", *options, "-t", "1",
                        "-i", str(video), "-map", "0:v:0", "-vf", download, "-f", "null", "-"])
    except (OSError, subprocess.SubprocessError) as exc:
        return f"{type(exc).__name__}: {exc}"
    complaints = [line.strip() for line in process.stderr.splitlines() if HW_FAILURE.search(line)]
    if process.returncode == 0 and not complaints:
        return None
    return (complaints or process.stderr.strip().splitlines() or [f"exit code {process.returncode}"])[-1][:200]


def choose_hwaccel(video, requested: str = "auto", codec: str | None = None) -> tuple[str | None, str]:
    """A hardware decoder that decoded a test second of this file, or None and why software decoding is used.

    The result for a codec is kept for the life of the process; a failure later in a file sends that
    file back to software decoding (Sampler callers do this) without trying the method again.
    """
    if requested == "off":
        return None, "hardware decoding is off in the site file"
    key = ("hwaccel", media.ffmpeg(), requested, codec)
    if key in CACHE:
        return CACHE[key]
    methods = AUTO_ORDER.get(os.name, ()) if requested == "auto" else (requested,)
    compiled, reasons = hwaccels(), []
    for method in methods:
        failure = "not in this ffmpeg build" if method not in compiled else check_hwaccel(video, method)
        if failure is None:
            CACHE[key] = method, f"{method} decoded a test second of this file"
            return CACHE[key]
        reasons.append(f"{method}: {failure}")
    CACHE[key] = None, "software decoding; " + ("; ".join(reasons) or "no hardware decoder for this system")
    print(f"TraceBrief scan: {CACHE[key][1]}", file=sys.stderr, flush=True)
    return CACHE[key]


def choose_decoder(video, info: dict, decode_plan: dict, requested: str = "auto") -> tuple[str | None, str]:
    """The hardware decoder for this file (None for software) and why, from its codec and the decoding mode.

    With requested "auto", H.264 decoded keyframes-only stays in software: the keyframes are all it
    decodes, and the hardware decoder's copy back to system memory costs more CPU than it saves.
    """
    if requested == "auto" and decode_plan["mode"] == "keyframes" and info.get("codec") == "h264":
        return None, "software keyframe-only decoding, the cheapest path for H.264 with keyframes within the sampling interval"
    return choose_hwaccel(video, requested, info.get("codec"))


def decode_path(mode: str, hwaccel: str | None) -> str:
    """A short name for how a file's frames were decoded, for the scan status and the record."""
    if hwaccel is None:
        return "software, keyframes only" if mode == "keyframes" else "software, every frame"
    return f"{hwaccel}, keyframes only" if mode == "keyframes" else f"{hwaccel}, every frame, select before download"


def forget_hwaccel(method: str):
    """After a mid-file failure: later files decode in software instead of trying the method again."""
    for key, value in list(CACHE.items()):
        if key[0] == "hwaccel" and value[0] == method:
            CACHE[key] = None, f"software decoding; {method} failed during a scan"


def resume_point(video, info: dict, decode_plan: dict, resume_at: float) -> float | None:
    """Where decoding starts when a file resumes at resume_at (seconds from the stream start): the -ss value, or None.

    A seek can land on a frame that is not a real keyframe: on fragmented MP4s that flag every frame
    as a sync sample (the S9 exports) decoding then starts at the next real keyframe. In
    keyframes mode that is the next frame kept anyway, so the seek is 1 s early. In every-frame mode
    the frames before it would be lost, so the seek goes to just before the last real keyframe at or
    before resume_at, read from the packets' keyframe flags in the RESUME_WINDOWS seconds before it;
    with none found the file is decoded from the start (None).
    """
    if decode_plan["mode"] == "keyframes":
        return max(0.0, resume_at - 1)
    start = float(info.get("start_time") or 0.0)
    for window in RESUME_WINDOWS:
        begin = max(0.0, resume_at - window)
        try:
            process = _run([media.ffprobe(), "-v", "error", "-select_streams", "v:0", "-read_intervals",
                            f"{start + begin:.6f}%{start + resume_at + EPSILON:.6f}", "-show_entries", "packet=pts_time,flags",
                            "-of", "csv=p=0", str(video)], timeout=120)
        except (OSError, subprocess.SubprocessError):
            return None
        keys = [_number(line.split(",")[0]) for line in process.stdout.splitlines() if "K" in line.partition(",")[2]]
        keys = [t - start for t in keys if t is not None and t - start <= resume_at + EPSILON]
        if keys:
            return max(0.0, max(keys) - 0.001)
        if begin == 0.0:
            break
    return None


def command(video, info: dict, decode_plan: dict, resume_at: float = 0.0, threads: int = 2, hwaccel: str | None = None) -> list[str]:
    """The ffmpeg command that writes the kept frames as raw bgr24 to stdout and their timestamps to stderr."""
    options, download = HWACCEL[hwaccel] if hwaccel else ([], None)
    args = [media.ffmpeg(), "-hide_banner", "-nostats", "-loglevel", "info", "-threads", str(int(threads)), *options]
    if decode_plan["mode"] == "keyframes":
        args += ["-skip_frame", "nokey"]
    if resume_at > 0:  # seek early; the select filter keeps exactly the frames from resume_at on
        begin = resume_point(video, info, decode_plan, resume_at)
        if begin is not None:
            args += ["-ss", f"{begin:.3f}"]
    chosen = select(decode_plan["sample_fps"], info["start_time"], resume_at)
    if not download:
        filters = [chosen, "showinfo"]
    elif decode_plan["mode"] == "all":  # select on the hardware frames: only the kept ones are copied back
        filters = [chosen, download, "showinfo"]
    else:  # keyframes only: every decoded frame is a candidate anyway (I1: as fast or faster download-first)
        filters = [download, chosen, "showinfo"]
    return args + ["-copyts", "-i", str(video), "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", ",".join(filters),
                   *passthrough(), "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]


def _wait(process) -> tuple[int, float | None]:
    """Wait for ffmpeg; on POSIX also its CPU seconds (user + system) from wait4."""
    if hasattr(os, "wait4"):
        try:
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
            return process.returncode, usage.ru_utime + usage.ru_stime
        except ChildProcessError:
            pass
    return process.wait(), None


class Sampler:
    """The kept frames of one file, in order: {"pts", "time" (seconds from the stream start), "image"}.

    image is a writable HxWx3 uint8 BGR array. stats holds the frame count, the seconds spent
    waiting for decoded frames, and ffmpeg's CPU seconds (POSIX; None elsewhere).
    """

    def __init__(self, video, info: dict, decode_plan: dict, resume_at: float = 0.0, threads: int = 2, hwaccel: str | None = None):
        self.video, self.info = Path(video), info
        self.resume_at = resume_at
        self.command = command(video, info, decode_plan, resume_at, threads, hwaccel)
        self.stats = {"frames": 0, "decode_wait_s": 0.0, "decode_cpu_s": None, "decode_error": None}

    def _read_log(self, stream, lines, tail, errors):
        """stderr: each showinfo line becomes (pts, width, height, time base) in order; the rest is kept for errors."""
        time_base = Fraction(self.info["time_base"])
        try:
            for raw in stream:
                text = raw.decode("utf-8", "replace").rstrip()
                base = TIME_BASE.search(text)
                if base:
                    time_base = Fraction(int(base[1]), int(base[2]))
                    continue
                match = SHOWINFO.search(text) if "showinfo" in text.lower() else None
                if match:
                    lines.put((match[2], int(match[3]), int(match[4]), time_base))
                elif text and "showinfo" not in text.lower():
                    tail.append(text)
                    if DECODE_ERROR.search(text):
                        errors.append(text)
        except (OSError, ValueError):
            pass
        finally:
            lines.put(None)

    def __iter__(self):
        import numpy as np
        width, height = self.info["width"], self.info["height"]
        size = width * height * 3
        try:
            process = subprocess.Popen(self.command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as exc:
            raise SamplingError(f"ffmpeg could not run: {exc}") from exc
        lines, tail, errors = queue.Queue(), deque(maxlen=12), deque(maxlen=1)
        reader = threading.Thread(target=self._read_log, args=(process.stderr, lines, tail, errors),
                                  daemon=True, name="tracebrief-sampler-log")
        reader.start()
        try:
            while True:
                buffer = bytearray(size)
                view, got, tick = memoryview(buffer), 0, time.monotonic()
                while got < size:
                    count = process.stdout.readinto(view[got:])
                    if not count:
                        break
                    got += count
                self.stats["decode_wait_s"] += time.monotonic() - tick
                if got == 0:
                    break
                if got < size:
                    raise SamplingError(f"ffmpeg ended inside a frame of {self.video.name}")
                try:
                    entry = lines.get(timeout=60)
                except queue.Empty:
                    entry = None
                if entry is None:
                    raise SamplingError(f"A frame of {self.video.name} came without its timestamp")
                pts, w, h, time_base = entry
                if (w, h) != (width, height):
                    raise SamplingError(f"{self.video.name} changes size to {w}x{h} at a sampled frame; expected {width}x{height}")
                if not re.fullmatch(r"-?\d+", pts):
                    raise SamplingError(f"A sampled frame of {self.video.name} has no timestamp ({pts})")
                self.stats["frames"] += 1
                last_time = float((int(pts) - self.info["start_pts"]) * time_base)
                yield {"pts": int(pts), "time": last_time,
                       "image": np.frombuffer(buffer, dtype=np.uint8).reshape(height, width, 3)}
            code, cpu = _wait(process)
            self.stats["decode_cpu_s"] = round(cpu, 3) if cpu is not None else None
            reader.join(timeout=5)
            if errors:  # damaged packets are common in recorder exports; the frames that did decode are still used
                self.stats["decode_error"] = errors[-1]
            if code:
                raise SamplingError(f"ffmpeg exited with code {code} on {self.video.name}: {' / '.join(list(tail)[-3:])}")
            if not self.stats["frames"] and self.resume_at <= 0:
                raise SamplingError(f"No video frames were decoded from {self.video.name}")
        finally:
            if process.poll() is None:
                process.kill()
                _wait(process)
            process.stdout.close()
            reader.join(timeout=5)
