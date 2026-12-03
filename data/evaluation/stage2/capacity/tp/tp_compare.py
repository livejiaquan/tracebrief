#!/usr/bin/env python3
"""Throughput fix: before (M1 runs, m1-raw/m1_summary.json) against after (tp-raw/m1_summary.json, same analysis).

    python3 tp_compare.py      # run from anywhere; prints a table and writes tp-raw/tp_compare.json
"""
import json
from pathlib import Path

here = Path(__file__).resolve().parent
before = json.loads((here.parent / "m1-raw" / "m1_summary.json").read_text(encoding="utf-8"))
after = json.loads((here / "tp_summary.json").read_text(encoding="utf-8"))
rows = {}
for name, a in after.items():
    b = before.get(name)
    if not b:
        continue
    same_events = set(a["events_by_file"]) == set(b["events_by_file"]) and all(a["events_by_file"][k] == v for k, v in b["events_by_file"].items())
    same_obs = all(a["observations_by_file"].get(k) == v for k, v in b["observations_by_file"].items())
    rows[name] = {"before_cam_h_per_h": b["cam_h_per_h"], "after_cam_h_per_h": a["cam_h_per_h"],
                  "speedup": round(a["cam_h_per_h"] / b["cam_h_per_h"], 2),
                  "before_wall_s": b["detection_wall_s"], "after_wall_s": a["detection_wall_s"],
                  "before_busy_cpus": b["busy_cpus_avg"], "after_busy_cpus": a["busy_cpus_avg"],
                  "before_system_cpu_s": b["system_cpu_s"], "after_system_cpu_s": a["system_cpu_s"],
                  "before_hash_s_mean": b["hash_s_mean"], "after_hash_s_mean": a["hash_s_mean"],
                  "before_decoder": [b["hwaccel"], b["mode"]], "after_decoder": [a["hwaccel"], a["mode"]],
                  "candidates": [b["candidates"], a["candidates"]], "same_candidates": same_events, "same_observations": same_obs,
                  "gpu_videodecode_pct_avg": [b.get("gpu_videodecode_pct_avg"), a.get("gpu_videodecode_pct_avg")]}
(here / "tp_compare.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
for name, r in rows.items():
    print(name, json.dumps(r))
