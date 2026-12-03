#!/usr/bin/env python3
"""Build a small fake NVR export from the bundled sample clips, with a site file, for an end-to-end scan demo.

The output folder gets nvr-export/ (four cameras, recordings spread over one night, three naming
schemes, one recording outside the scan window) and site.json for it. Recordings are the 10-second
synthetic sample clips joined without re-encoding, except two re-encoded on purpose: one with a
keyframe every 2 s (so the scan decodes every frame) and one with a variable frame rate (frames
dropped in its second half, so only stream timestamps give true times). It is the same synthetic
footage under NVR-style names, not a real site.

    python scripts/make_demo_site.py --out .runtime/demo-site [--night 2026-11-04] [--drafts overnight]

Then either run the server with the scan (python scripts/run_tracebrief.py --set TRACEBRIEF_SITE=...)
and open /?view=overnight, or scan without it: python -m tracebrief.scan --site .../site.json --until-idle.
"""
import argparse
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tracebrief import media  # noqa: E402  (TRACEBRIEF_FFMPEG / TRACEBRIEF_FFPROBE)

ZONE = timezone(timedelta(hours=8))
CAMERAS = {"CAM01": {"name": "Dock 1 east", "zone": "Loading dock"}, "CAM02": {"name": "Aisle 3 crossing", "zone": "Racking"},
           "CAM03": {"name": "Racking north", "zone": "Racking"}, "CAM04": {"name": "Yard gate", "zone": "Yard"}}
# (file under nvr-export, sample clips joined in order, day after the night (0 or 1), start time, how it is made)
RECORDINGS = [
    ("CAM01_{d0}_194000.mp4", ["warehouse-1", "warehouse-2"], 0, "19:40:00", "copy"),
    ("CAM01_{d1}_021500.mp4", ["warehouse-3"], 1, "02:15:00", "copy"),
    ("CAM02_{d0}_221000.mp4", ["warehouse-2"], 0, "22:10:00", "copy"),
    ("CAM02_{d1}_043000.mp4", ["warehouse-1"], 1, "04:30:00", "gop2"),
    ("CAM03/{d0}/231500.mp4", ["warehouse-3", "warehouse-1"], 0, "23:15:00", "copy"),
    ("CAM03/{d1}/051000.mp4", ["warehouse-2"], 1, "05:10:00", "vfr"),
    ("CAM04/export-0001.mp4", ["warehouse-1"], 1, "00:20:00", "creation_time"),
    ("CAM04/export-0002.mp4", ["warehouse-3"], 1, "06:30:00", "mtime"),
    ("CAM01_{d0}_123000.mp4", ["warehouse-2"], 0, "12:30:00", "copy"),  # midday: outside the 18:00-07:00 window
]


def ffmpeg(*args):
    subprocess.run([media.ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def encoder():
    listed = subprocess.run([media.ffmpeg(), "-hide_banner", "-encoders"], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"] if "libx264" in listed else ["-c:v", "mpeg4", "-q:v", "3"]


def build(out: Path, night: date, drafts: str, threads: int) -> Path:
    export = out / "nvr-export"
    if threads < 0:
        raise ValueError("--threads must not be negative")
    samples = {s["id"]: ROOT / "data" / "samples" / s["path"]
               for s in json.loads((ROOT / "data" / "samples" / "manifest.json").read_text(encoding="utf-8"))["samples"]}
    concat = {}
    for clip in sorted({clip for _, clips, *_ in RECORDINGS for clip in clips}):
        path = samples.get(clip)
        if path is None or not path.is_file():
            raise FileNotFoundError(f"Missing sample clip {clip}: {path or 'no manifest entry'}")
        name = path.as_posix()
        if "\n" in name or "\r" in name:
            raise ValueError(f"Sample clip path contains a line break: {name!r}")
        concat[clip] = "file '" + name.replace("'", r"'\''") + "'\n"
    days = {"d0": night.strftime("%Y%m%d"), "d1": (night + timedelta(days=1)).strftime("%Y%m%d")}
    codec = encoder() + ["-threads", str(threads), "-pix_fmt", "yuv420p", "-an"]
    with tempfile.TemporaryDirectory() as scratch:
        if export.exists():
            shutil.rmtree(export)
        for index, (name, clips, day, start, kind) in enumerate(RECORDINGS):
            target = export / name.format(**days)
            target.parent.mkdir(parents=True, exist_ok=True)
            listing = Path(scratch) / f"list-{index}.txt"
            listing.write_text("".join(concat[c] for c in clips), encoding="utf-8")
            began = datetime.combine(night + timedelta(days=day), datetime.strptime(start, "%H:%M:%S").time(), ZONE)
            source = ["-f", "concat", "-safe", "0", "-i", str(listing)]
            stamp = ["-metadata", f"creation_time={began.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.000000Z')}"] \
                if kind == "creation_time" else []
            if kind == "gop2":  # a keyframe every 2 s: more than the 1 s sampling interval
                ffmpeg(*source, *codec, "-g", "60", "-keyint_min", "60", "-sc_threshold", "0", "-map_metadata", "-1", str(target))
            elif kind == "vfr":  # every other frame dropped after 5 s, original timestamps kept; a keyframe every second
                ffmpeg(*source, "-vf", "select='lt(n,150)+not(mod(n,2))'", *media_fps_mode(), *codec,
                       "-force_key_frames", "expr:gte(t,n_forced*1)", "-map_metadata", "-1", str(target))
            else:
                ffmpeg(*source, "-c", "copy", "-map_metadata", "-1", *stamp, str(target))
            seconds = 10.0 * len(clips)
            # An export is finished writing when its recording ends; the mtime fallback reads it that way.
            os.utime(target, (began.timestamp() + seconds, began.timestamp() + seconds))
    site = {"id": "demo-warehouse", "name": "Demo warehouse (synthetic sample footage)", "watch": "nvr-export",
            "utc_offset": "+08:00", "cameras": CAMERAS, "window": {"start": "18:00", "end": "07:00"}, "sample_fps": 1.0,
            "drafts": drafts, "stable_seconds": 2, "poll_seconds": 2, "decode": "auto", "hwaccel": "auto", "decode_threads": threads}
    path = out / "site.json"
    path.write_text(json.dumps(site, indent=2) + "\n", encoding="utf-8")
    return path


def media_fps_mode():
    """Keep the dropped frames dropped: -fps_mode vfr (ffmpeg 5.1+) or -vsync vfr."""
    from tracebrief import sampling
    return ["-fps_mode", "vfr"] if sampling.passthrough()[0] == "-fps_mode" else ["-vsync", "vfr"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build a fake NVR export from the sample clips for a scan demo")
    parser.add_argument("--out", type=Path, default=ROOT / ".runtime" / "demo-site")
    parser.add_argument("--night", type=date.fromisoformat, default=date(2026, 11, 4), help="the date the night starts")
    parser.add_argument("--drafts", choices=("on-open", "overnight"), default="on-open")
    parser.add_argument("--threads", type=int, default=2, help="encoder and decoder threads")
    args = parser.parse_args(argv)
    path = build(args.out.resolve(), args.night, args.drafts, args.threads)
    files = sorted(p.relative_to(path.parent).as_posix() for p in (path.parent / "nvr-export").rglob("*.mp4"))
    print(json.dumps({"site": str(path), "files": files}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
