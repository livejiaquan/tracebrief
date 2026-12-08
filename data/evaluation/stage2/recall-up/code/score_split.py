"""Score a detection cache on the held-out side H of LOCO subset 3 and pick the threshold on the
adaptation side (PREREG.md sections 3 and 5).

The LOCO scorer behind v5.loco (detector-v5/code/score_images.py, imported unchanged) is applied with
its GT and detection sets restricted to the H keys (results) or to the calibration keys (threshold rule).
- Threshold rule: grid 0.05..0.40; the lowest threshold with calibration forklift precision >= 0.75 and
  >= 10 forklift detections; otherwise 0.40.
- Calibration keys: A minus the arm's training keys (all of A for v5 and the N = 0 control).
- Block bootstrap on H (secondary): 2-minute clock blocks, 2,000 resamples, seed 20261209, arm minus
  reference on the same resampled blocks, for forklift AP50 and recall / precision at 0.40.

Usage: score_split.py --dets out/B100_s1/loco_test_dets.jsonl --name B100_s1 --n 100 --seed 1
                      --ref-dets out/v5/loco_test_dets.jsonl --out out/B100_s1/loco_split_results.json
       score_split.py --dets out/v5/loco_test_dets.jsonl --name v5 --n 0 --out out/v5/loco_split_results.json
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, os.environ["TB_HOME"] + "/stage2/detector-v5/code")
import numpy as np  # noqa: E402
import score_images as si  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
CAL_PRECISION = 0.75
CAL_MIN_DETS = 10
REPS = 2000
SEED = 20261209
BLOCK_MIN = 2.0


def table(gt, dets, keys, conf):
    sub = {k: gt[k] for k in keys}
    recs = si.per_image("loco_test", sub, dets, conf)
    s = si.summary("loco_test", recs)
    f = s["forklift"]
    row = {"confidence": conf, "images": s["images"], "gt": f["gt"], "tp": f["tp"], "fp": f["fp"], "ap50": f["ap50"],
           "recall": f["recall"], "precision": f["precision"], "pallet_truck_rate": s["false_forklift_rate"]["pallet_truck"],
           "stillage_rate": s["false_forklift_rate"]["stillage"], "pallet_truck_hits": s["false_forklift_hits"]["pallet_truck"],
           "stillage_hits": s["false_forklift_hits"]["stillage"], "class_totals": s["class_totals"],
           "person_detections_at_conf": s["person_detections_at_conf"], "fp_confusion": s["fp_confusion"],
           "large_recall": s["large_recall"], "small_recall": s["small_recall"], "large_gt": s["large_gt"], "small_gt": s["small_gt"]}
    return row, recs


def choose(cal_rows):
    for r in sorted(cal_rows, key=lambda r: r["confidence"]):
        if r["tp"] + r["fp"] >= CAL_MIN_DETS and (r["precision"] or 0) >= CAL_PRECISION:
            return r["confidence"]
    return 0.40


def block_boot(recs, ref, blocks):
    """recs / ref: lists in the same key order; blocks: block id per position."""
    by_block = defaultdict(list)
    for i, b in enumerate(blocks):
        by_block[b].append(i)
    ids = sorted(by_block)
    rng = random.Random(SEED)
    diffs, vals = defaultdict(list), defaultdict(list)
    for _ in range(REPS):
        idx = [i for b in (rng.choice(ids) for _ in ids) for i in by_block[b]]
        a = si.summary("loco_test", [recs[i] for i in idx])["forklift"]
        r = si.summary("loco_test", [ref[i] for i in idx])["forklift"]
        for k in ("ap50", "recall", "precision"):
            if a[k] is not None:
                vals[k].append(a[k])
            if a[k] is not None and r[k] is not None:
                diffs[k].append(a[k] - r[k])
    ci = lambda xs: [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))] if xs else None
    return {"blocks": len(ids), "reps": REPS, "seed": SEED, "block_min": BLOCK_MIN,
            "arm_ci95_at_0.40": {k: ci(v) for k, v in vals.items()}, "diff_vs_ref_ci95_at_0.40": {k: ci(v) for k, v in diffs.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--ref-dets", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    split = json.loads((BASE / "meta/split.json").read_text())
    gt = si.load_gt("loco_test")
    dets = si.load_dets(a.dets)
    if set(dets) != set(gt):
        raise SystemExit("cache does not cover LOCO subset 3")
    train = split["draws"][str(a.seed)][str(a.n)] if a.n else []
    assert not set(train) & set(split["H"])
    cal = [k for k in split["A"] if k not in set(train)]
    H = split["H"]
    cal_rows = [table(gt, dets, cal, t)[0] for t in GRID]
    chosen = choose(cal_rows)
    h_rows = [table(gt, dets, H, t)[0] for t in GRID]
    res = {"name": a.name, "dets": str(a.dets), "n": a.n, "seed": a.seed, "train_keys": len(train), "calibration_images": len(cal),
           "rule": {"grid": GRID, "precision_floor": CAL_PRECISION, "min_detections": CAL_MIN_DETS},
           "chosen_threshold": chosen, "calibration_sweep": cal_rows, "H_sweep": h_rows,
           "H_at_0.40": next(r for r in h_rows if r["confidence"] == 0.40),
           "H_at_chosen": next(r for r in h_rows if r["confidence"] == chosen)}
    if a.ref_dets:
        ref = si.load_dets(a.ref_dets)
        ref_cal = [table(gt, ref, split["A"], t)[0] for t in GRID]
        ref_chosen = choose(ref_cal)
        _, recs = table(gt, dets, H, 0.40)
        _, rrecs = table(gt, ref, H, 0.40)
        keys = [r["key"] for r in recs]
        assert keys == [r["key"] for r in rrecs]
        blocks = [int(split["time_min"][k] // BLOCK_MIN) for k in keys]
        res["reference"] = {"dets": str(a.ref_dets), "chosen_threshold_on_all_A": ref_chosen,
                            "H_at_0.40": table(gt, ref, H, 0.40)[0], "H_at_chosen": table(gt, ref, H, ref_chosen)[0]}
        res["block_bootstrap_H"] = block_boot(recs, rrecs, blocks)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=lambda o: sorted(o) if isinstance(o, set) else dict(o)))
    h4, hc = res["H_at_0.40"], res["H_at_chosen"]
    print(json.dumps({"name": a.name, "H_ap50": h4["ap50"], "H_0.40": [h4["recall"], h4["precision"], h4["tp"], h4["fp"]],
                      "chosen": chosen, "H_chosen": [hc["recall"], hc["precision"], hc["tp"], hc["fp"]]}))


if __name__ == "__main__":
    main()
