"""Fixed time-block split of LOCO subset 3 (the held-out real site) for the recall-up study (PREREG.md section 3).

Uses only the LOCO annotation file (image paths, sizes, human GT boxes) and the time stamps in the file
names. No detector output is read.

- Clock: fixed cameras Cam1-3 of session 2019-12-17_10 are named by Unix seconds; RealSense frames of
  sessions 2019-12-17_5 ... _9 by Unix milliseconds (decimal comma). Kinect frames are named by a device
  clock that cannot be aligned with the others, so the 45 Kinect frames are excluded from both sides.
- T0 = earliest clocked frame. Adaptation side A: t < T0 + 32 min. Buffer (excluded): T0 + 32 min <= t <
  T0 + 34 min. Held-out side H: t >= T0 + 34 min. Every camera is cut on the same clock, so no moment of
  the site is on both sides; the minutes around the cut (30-37) contain no GT forklift on any camera.
- Calibration pool of an arm = A minus that arm's training frames (threshold choice only).
- Draws: for seed s, the A keys sorted by key are shuffled with random.Random(20261209 + s); the first N
  are the labelled training frames, so N = 50 is inside N = 100, which is inside N = 200 (nested).

Usage: split.py --out meta/split.json
"""
from __future__ import annotations

import argparse
import json
import random
import os
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["TB_HOME"] + "/stage2/detector-v5/code")
import splits  # noqa: E402  (read-only import of the v4/v5 LOCO split code)

A_END_MIN = 32.0
H_START_MIN = 34.0
SEED_BASE = 20261209
SEEDS = (1, 2, 3)
NS = (50, 100, 200)


def clock(path: str):
    parts = path.split("/")
    cam = "/".join(parts[4:-1])
    stem = parts[-1].rsplit(".", 1)[0].replace(",", ".")
    if cam.startswith("Kinect"):
        return None
    t = float(stem)
    return t / 1000.0 if cam.startswith("RealSense") else t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ims = [r for r in splits.loco_images() if r["role"] == "test"]
    gt = splits.loco_gt()
    raw = json.loads((splits.LOCO / "ann" / splits.LOCO_TEST_SUBSET).read_text())
    path_of = {f"loco:{splits.LOCO_TEST_SUBSET}:{im['id']}": im["path"] for im in raw["images"]}
    times = {r["key"]: clock(path_of[r["key"]]) for r in ims}
    t0 = min(t for t in times.values() if t is not None)
    side, stats = {}, {k: Counter() for k in ("A", "buffer", "H", "excluded_kinect")}
    for r in ims:
        t = times[r["key"]]
        if t is None:
            s = "excluded_kinect"
        else:
            m = (t - t0) / 60.0
            s = "A" if m < A_END_MIN else ("buffer" if m < H_START_MIN else "H")
        side[r["key"]] = s
        nf = sum(1 for c, b in gt[r["key"]] if c == "forklift")
        stats[s]["images"] += 1
        stats[s]["forklift_boxes"] += nf
        stats[s]["images_with_forklift"] += nf > 0
        stats[s]["pallet_truck_boxes"] += sum(1 for c, b in gt[r["key"]] if c == "pallet_truck")
        stats[s]["stillage_boxes"] += sum(1 for c, b in gt[r["key"]] if c == "stillage")
    a_keys = sorted(k for k, s in side.items() if s == "A")
    h_keys = sorted(k for k, s in side.items() if s == "H")
    draws = {}
    for seed in SEEDS:
        order = list(a_keys)
        random.Random(SEED_BASE + seed).shuffle(order)
        draws[str(seed)] = {str(n): order[:n] for n in NS}
        for n in NS:
            pick = order[:n]
            draws[str(seed)][f"{n}_forklift_images"] = sum(1 for k in pick if any(c == "forklift" for c, b in gt[k]))
            draws[str(seed)][f"{n}_forklift_boxes"] = sum(1 for k in pick for c, b in gt[k] if c == "forklift")
    out = {"rule": {"clock_origin_unix_s": t0, "A_before_min": A_END_MIN, "buffer_min": [A_END_MIN, H_START_MIN],
                    "H_from_min": H_START_MIN, "kinect": "excluded (no common clock)", "seed_base": SEED_BASE,
                    "seeds": list(SEEDS), "N": list(NS), "draw": "shuffle sorted A keys with random.Random(seed_base + seed); first N"},
           "stats": {k: dict(v) for k, v in stats.items()},
           "time_min": {k: (None if times[k] is None else round((times[k] - t0) / 60.0, 4)) for k in sorted(times)},
           "A": a_keys, "H": h_keys, "draws": draws}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["stats"], indent=1))
    print(json.dumps({s: {k: v for k, v in d.items() if not isinstance(v, list)} for s, d in draws.items()}, indent=1))


if __name__ == "__main__":
    main()
