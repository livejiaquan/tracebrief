#!/usr/bin/env python3
"""Cameras per UGen300 per night from m1_summary.json (12 h recordings, 10 h window, 31.8 s review per candidate).

Scan rate at a candidate density d (candidates per camera-hour) is interpolated between the two measured densities of the
same footage and K: 0 (whole-frame ignore zone, "z" runs) and the synthetic density (240 / cam-h), linearly in
wall-seconds per camera-hour: 1/R(d) = 1/R0 + (1/Rs - 1/R0) * d / ds. This interpolation is an extrapolation, not a measurement.
"""
import json
import sys
from pathlib import Path

S = json.loads(Path(sys.argv[1]).read_text())
REVIEW_S, HOURS, WINDOW = 31.8, 12.0, 10.0
DS = 240.0


def rate(g, k, d):
    r0, rs = S.get(f"{g}z-k{k}"), S.get(f"{g}-k{k}")
    if not r0 or not rs:
        return None
    ds = rs["candidates"] / rs["footage_h"]
    return 1 / (1 / r0["cam_h_per_h"] + (1 / rs["cam_h_per_h"] - 1 / r0["cam_h_per_h"]) * d / ds)


def cameras(R, per_night):
    n = 0
    while (n + 1) * HOURS / R + (n + 1) * per_night * REVIEW_S / 3600 <= WINDOW:
        n += 1
    return n, n * HOURS / R, n * per_night * REVIEW_S / 3600


for g in ("g1", "g2"):
    for per_night in (5, 10, 24, 50, 360):
        d = per_night / HOURS
        row = []
        for k in (1, 2, 4, 6, 8):
            R = rate(g, k, d)
            if R is None:
                row.append("-")
                continue
            n, det, rev = cameras(R, per_night)
            row.append(f"K{k}: R={R:.1f} N={n} ({det:.1f}+{rev:.1f} h)")
        print(g, per_night, " | ".join(row))
