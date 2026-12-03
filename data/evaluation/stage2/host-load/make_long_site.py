#!/usr/bin/env python3
"""Build a long synthetic NVR export from the bundled sample clips, for the host-load measurement.

Each camera gets one recording of --minutes minutes, named like scripts/make_demo_site.py's first
scheme (CAM01_20261104_220000.mp4), all starting at --start on the night of --night. A recording is
the three bundled 10-second clips (1080p H.264, 30 fps, about 13 Mbit/s) looped in a camera-specific
rotation and joined without re-encoding, so its bitrate is the samples' and its keyframes are 1 s apart.
With --gop 2 each clip is first re-encoded once (libx264, 13 Mbit/s target, a keyframe every 2 s, no
scene-cut keyframes) and the re-encoded clips are looped instead: the 2 s keyframe interval many NVRs
use, which makes the scan decode every frame at 1 sampled frame per second.

The footage is synthetic and repeats every 30 s: a real site's candidate density is far lower.

    python make_long_site.py --out DIR [--cameras 16] [--minutes 60] [--gop 1|2] [--watch PATH]

DIR gets nvr-export/ and site.json. --watch writes site.json only, with that watch folder (to point
a copy of the export on another file system at the same files).
"""
import argparse
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[4]
SAMPLES = ["warehouse-1", "warehouse-2", "warehouse-3"]
CLIP_S = 10.0


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def site_file(out: Path, watch: str, cameras: int, gop: int) -> Path:
    site = {"id": f"host-load-g{gop}", "name": f"Host-load night ({cameras} cameras, synthetic sample footage, keyframes {gop} s)",
            "watch": watch, "utc_offset": "+08:00",
            "cameras": {f"CAM{i:02d}": {"name": f"Camera {i:02d}", "zone": "Synthetic"} for i in range(1, cameras + 1)},
            "window": {"start": "18:00", "end": "07:00"}, "sample_fps": 1.0, "search_profile": "fast", "drafts": "overnight",
            "stable_seconds": 2, "poll_seconds": 2, "decode": "auto", "hwaccel": "auto", "decode_threads": 2}
    path = out / "site.json"
    path.write_text(json.dumps(site, indent=2) + "\n", encoding="utf-8")
    return path


def build(out: Path, cameras: int, minutes: float, gop: int, night: date, start: str) -> list[str]:
    export = out / "nvr-export"
    export.mkdir(parents=True, exist_ok=True)
    samples = [ROOT / "data" / "samples" / f"{name}.mp4" for name in SAMPLES]
    loops = int(round(minutes * 60 / CLIP_S))
    began = datetime.combine(night, datetime.strptime(start, "%H:%M").time())
    names = []
    with tempfile.TemporaryDirectory() as scratch:
        if gop == 2:
            encoded = []
            for sample in samples:
                target = Path(scratch) / f"{sample.stem}-g2.mp4"
                ffmpeg("-i", str(sample), "-an", "-c:v", "libx264", "-preset", "medium", "-b:v", "13000k", "-maxrate", "16000k",
                       "-bufsize", "26000k", "-g", "60", "-keyint_min", "60", "-sc_threshold", "0", "-pix_fmt", "yuv420p",
                       "-map_metadata", "-1", str(target))
                encoded.append(target)
            samples = encoded
        for camera in range(1, cameras + 1):
            name = f"CAM{camera:02d}_{began:%Y%m%d}_{began:%H%M%S}.mp4"
            listing = Path(scratch) / f"list-{camera}.txt"
            listing.write_text("".join(f"file '{samples[(camera + k) % len(samples)].as_posix()}'\n" for k in range(loops)),
                               encoding="utf-8")
            target = export / name
            ffmpeg("-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", "-map_metadata", "-1", str(target))
            end = began + timedelta(seconds=loops * CLIP_S)
            import os
            os.utime(target, (end.timestamp(), end.timestamp()))
            names.append(name)
            print(f"{name}: {target.stat().st_size / 1e9:.2f} GB", file=sys.stderr, flush=True)
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cameras", type=int, default=16)
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--gop", type=int, choices=(1, 2), default=1)
    parser.add_argument("--night", type=date.fromisoformat, default=date(2026, 11, 4))
    parser.add_argument("--start", default="22:00")
    parser.add_argument("--watch", help="write site.json only, with this watch folder")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.watch:
        print(site_file(args.out, args.watch, args.cameras, args.gop))
        return 0
    names = build(args.out.resolve(), args.cameras, args.minutes, args.gop, args.night, args.start)
    print(json.dumps({"site": str(site_file(args.out, "nvr-export", args.cameras, args.gop)), "files": names}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
