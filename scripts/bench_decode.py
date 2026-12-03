#!/usr/bin/env python3
"""Decode throughput of the overnight scan's sampler against the single-clip path, at 1 sampled frame per second.

For each video: OpenCV decoding every frame (compact_vision.analyze_video's loop), ffmpeg decoding
every frame and keeping the sampled ones, ffmpeg decoding keyframes only (when the keyframes are
close enough for the sampling rate), and the same with each hardware decoder that decodes a test
second of the file. Times are wall seconds (median of --repeat runs) and decoder CPU seconds; the
sampled frames of each ffmpeg mode are checked against OpenCV's for the same times, pixel for pixel.

    python scripts/bench_decode.py [VIDEO ...] [--long-minutes 2] [--threads 4] [--repeat 3] [--out bench.json]

Without videos it uses the bundled samples plus two longer clips built from them in a temporary
folder: the samples joined (keyframes every second) and the same re-encoded with a keyframe every
2 s, as many NVRs export. Decode only: no detector runs.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tracebrief import media, sampling  # noqa: E402


def opencv_all(video, sample_fps, threads):
    """The frozen single-clip decode: every frame grabbed, every stride-th retrieved, timed as index / fps."""
    import cv2
    started, cpu = time.monotonic(), time.process_time()
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, threads])
    fps = capture.get(cv2.CAP_PROP_FPS)
    stride, index, frames = max(1, round(fps / sample_fps)), 0, {}
    while capture.grab():
        if index % stride == 0:
            frames[round(index / fps, 3)] = capture.retrieve()[1]
        index += 1
    capture.release()
    return time.monotonic() - started, time.process_time() - cpu, frames


def ffmpeg_mode(video, info, plan, threads, hwaccel=None):
    started = time.monotonic()
    sampler = sampling.Sampler(video, info, plan, threads=threads, hwaccel=hwaccel)
    frames = {round(frame["time"], 3): frame["image"] for frame in sampler}
    return time.monotonic() - started, sampler.stats["decode_cpu_s"], frames


def same(frames, reference) -> bool | None:
    """True when every sampled frame equals OpenCV's frame at that time; None when the times differ."""
    if sorted(frames) != sorted(reference):
        return None
    return all((frames[t] == reference[t]).all() for t in frames)


def measure(label, run, repeat, footage):
    walls, cpus, frames = [], [], None
    for _ in range(repeat):
        wall, cpu, frames = run()
        walls.append(wall); cpus.append(cpu)
    wall = statistics.median(walls)
    cpu = statistics.median(c for c in cpus) if all(c is not None for c in cpus) else None
    return {"mode": label, "wall_s": round(wall, 3), "cpu_s": round(cpu, 3) if cpu is not None else None,
            "sampled_frames": len(frames), "realtime_factor": round(footage / wall, 1) if wall else None,
            "wall_s_per_footage_hour": round(wall * 3600 / footage, 1) if footage else None}, frames


def build_long(folder: Path, minutes: float, threads: int) -> list[Path]:
    samples = sorted((ROOT / "data" / "samples").glob("warehouse-*.mp4"))
    count = max(1, round(minutes * 60 / 10))
    listing = folder / "list.txt"
    listing.write_text("".join(f"file '{samples[i % len(samples)].as_posix()}'\n" for i in range(count)), encoding="utf-8")
    joined, gop2 = folder / f"joined-{count * 10}s.mp4", folder / f"joined-{count * 10}s-gop2.mp4"
    run = lambda *args: subprocess.run([media.ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *args], check=True)
    run("-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(joined))
    run("-threads", str(threads), "-i", str(joined), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-g", "60",
        "-keyint_min", "60", "-sc_threshold", "0", "-threads", str(threads), "-an", str(gop2))
    return [joined, gop2]


def bench(video: Path, threads: int, repeat: int, sample_fps: float = 1.0) -> dict:
    info = sampling.probe(video)
    footage = info["duration"] or 0.0
    keys = sampling.keyframes(video)
    chosen = {**sampling.plan(info, keys, sample_fps), "info": info}
    row = {"video": video.name, "duration_s": footage, "size": f"{info['width']}x{info['height']}", "fps": info["fps"],
           "codec": info["codec"], "keyframe_gap_s": chosen["keyframe_gap_s"], "scan_mode": chosen["mode"], "modes": []}
    result, reference = measure("opencv-all (single-clip path)", lambda: opencv_all(video, sample_fps, threads), repeat, footage)
    row["modes"].append(result)
    candidates = [("ffmpeg-all", {**chosen, "mode": "all"}, None)]
    if chosen["mode"] == "keyframes":
        candidates.append(("ffmpeg-keyframes", chosen, None))
    hardware = {}
    for method in sampling.HWACCEL:
        failure = "not in this ffmpeg build" if method not in sampling.hwaccels() else sampling.check_hwaccel(video, method)
        hardware[method] = failure or "available"
        if failure is None:
            candidates += [(f"ffmpeg-all+{method}", {**chosen, "mode": "all"}, method)]
            if chosen["mode"] == "keyframes":
                candidates.append((f"ffmpeg-keyframes+{method}", chosen, method))
    for label, plan, method in candidates:
        result, frames = measure(label, lambda: ffmpeg_mode(video, info, plan, threads, method), repeat, footage)
        result["frames_equal_opencv"] = same(frames, reference)
        row["modes"].append(result)
    row["hardware"] = hardware
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description="Decode throughput of the scan sampler")
    parser.add_argument("videos", nargs="*", type=Path)
    parser.add_argument("--threads", type=int, default=4, help="decoder threads (OpenCV and ffmpeg)")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--long-minutes", type=float, default=2.0, help="length of the joined clips built from the samples")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as scratch:
        videos = args.videos or sorted((ROOT / "data" / "samples").glob("warehouse-*.mp4")) + build_long(Path(scratch), args.long_minutes, min(args.threads, 4))
        rows = [bench(video, args.threads, args.repeat) for video in videos]
    report = {"host": {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
                       "cpu_count": os.cpu_count(), "ffmpeg": subprocess.run([media.ffmpeg(), "-version"], capture_output=True, text=True).stdout.split("\n")[0],
                       "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None},
              "threads": args.threads, "repeat": args.repeat, "sample_fps": 1.0, "videos": rows}
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
