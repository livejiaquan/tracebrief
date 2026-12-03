#!/usr/bin/env python3
"""M1 summary: per run (g1-k1 ... g2-k8) the detection phase's wall time, throughput, host CPU, chip load and
whether every file's candidates equal the K=1 run's.

    python3 m1_analyze.py RAW_DIR        # RAW_DIR/<run>/{run.json,samples.ndjson,extract.json}, RAW_DIR/gpu.csv
"""
import csv
import json
from pathlib import Path
import sys

CHIP_FPS = 480.0  # run2 b8 detector throughput on this UGen300 (CAPACITY.md)
raw = Path(sys.argv[1])


def samples(run):
    lines = [json.loads(l) for l in (run / "samples.ndjson").read_text(encoding="utf-8").splitlines() if l.strip()]
    return lines[0], lines[1:]


def window(rows, start, end):
    return [s for s in rows if start <= s["t"] <= end]


def tree_at(rows, t):
    before = [s for s in rows if s["t"] <= t and "tree" in s]
    return before[-1]["tree"] if before else None


gpu = []
for name in ("gpu.csv", "gpu2.csv"):
  if (raw / name).is_file():
    with open(raw / name, encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            try:
                gpu.append((float(row["t"]), row["luid"], row["engtype"], float(row["util"])))
            except (ValueError, KeyError):
                pass

results = {}
for run in sorted(p for p in raw.iterdir() if (p / "run.json").is_file() and (p / "extract.json").is_file()):
    record = json.loads((run / "run.json").read_text(encoding="utf-8"))
    extract = json.loads((run / "extract.json").read_text(encoding="utf-8"))
    phases = {p["phase"]: p for p in record["phases"]}
    det, base = phases["detection"], phases["baseline"]
    header, rows = samples(run)
    cpus = header["logical_cpus"]
    wall = det["end"] - det["start"]
    base_busy = [s["busy"] for s in window(rows, base["start"] + 2, base["end"])]
    base_busy = sum(base_busy) / len(base_busy) if base_busy else 0.0
    inside = window(rows, det["start"], det["end"])
    busy = sum(s["busy"] for s in inside) / len(inside) if inside else None
    first, last = tree_at(rows, det["start"]), tree_at(rows, det["end"])
    by_kind = {k: round(last["cpu_s_by_kind"].get(k, 0) - (first or {}).get("cpu_s_by_kind", {}).get(k, 0), 1)
               for k in last["cpu_s_by_kind"] if k != "sampler"} if last else {}
    files = extract["files"]
    footage_h = sum((f.get("timing") or {}).get("sampled_frames", 0) for f in files) / 3600  # 1 frame/s
    frames = sum(f.get("observations") or 0 for f in files)
    vd_by_adapter = {}
    for t, luid, e, u in gpu:
        if det["start"] <= t <= det["end"] and e.lower() == "videodecode":
            vd_by_adapter.setdefault(luid, []).append(u)
    vd = max(vd_by_adapter.values(), key=lambda v: sum(v), default=[])  # the adapter that decoded (Iris Xe)
    per_file_wall = [f["timing"]["wall_s"] for f in files if f.get("timing")]
    results[run.name] = {
        "files": len(files), "states": sorted({f["state"] for f in files}), "candidates": sum(f.get("events", 0) for f in files),
        "hwaccel": sorted({str((f.get("sampling") or {}).get("hwaccel")) for f in files}),
        "mode": sorted({str((f.get("sampling") or {}).get("mode")) for f in files}),
        "detection_wall_s": round(wall, 1), "footage_h": round(footage_h, 2),
        "cam_h_per_h": round(footage_h / (wall / 3600), 2), "frames": frames, "chip_fps": round(frames / wall, 1),
        "chip_pct": round(100 * frames / wall / CHIP_FPS, 1),
        "busy_cpus_avg": round(busy * cpus, 2) if busy is not None else None,
        "baseline_busy_cpus": round(base_busy * cpus, 2),
        "system_cpu_s": round((busy - base_busy) * cpus * wall, 0) if busy is not None else None,
        "tree_cpu_s_by_kind": by_kind,
        "tree_cpu_s": round(sum(by_kind.values()), 1),
        "per_file_wall_s_mean": round(sum(per_file_wall) / len(per_file_wall), 1) if per_file_wall else None,
        "hash_s_mean": round(sum(f["timing"]["hash_s"] for f in files if f.get("timing")) / max(1, len(per_file_wall)), 1),
        "inference_s_sum": round(sum(f["timing"]["inference_s"] for f in files if f.get("timing")), 1),
        "gpu_videodecode_pct_avg": round(sum(vd) / len(vd), 1) if vd else None,
        "events_by_file": {Path(f["path"]).name: f.get("events_sha256") for f in files},
        "observations_by_file": {Path(f["path"]).name: f.get("observations_gz_sha256") for f in files},
    }

for name, r in results.items():
    ref = results.get(name.split("-")[0] + "-k1")
    if ref and ref is not r:
        r["same_candidates_as_k1"] = all(r["events_by_file"].get(k) == v for k, v in ref["events_by_file"].items()) \
            and set(r["events_by_file"]) == set(ref["events_by_file"])
        r["same_observations_as_k1"] = all(r["observations_by_file"].get(k) == v for k, v in ref["observations_by_file"].items())
(raw / "m1_summary.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
cols = ["detection_wall_s", "cam_h_per_h", "chip_fps", "chip_pct", "busy_cpus_avg", "system_cpu_s", "tree_cpu_s", "per_file_wall_s_mean",
        "hash_s_mean", "gpu_videodecode_pct_avg", "candidates", "same_candidates_as_k1", "same_observations_as_k1"]
print("run", *cols, sep="\t")
for name, r in results.items():
    print(name, *[r.get(c) for c in cols], sep="\t")
