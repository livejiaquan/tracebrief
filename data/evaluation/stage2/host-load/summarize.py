#!/usr/bin/env python3
"""Turn the host-load runs into per-hour and per-candidate rates and night totals: summary.json.

    python summarize.py            # reads runs/*/run.json, samples.ndjson, analysis.json; writes summary.json

Measured: each run's phases (analyze.py), and for the 16-camera runs also the first 8 recordings
alone (from the detection phase's start to the end of the eighth recording's detection, which the
scan takes one at a time). Extrapolated: the visual checks and drafts of every candidate of a night,
from the per-candidate wall time and CPU-seconds of the 24 measured, and nights longer than the
1 h per camera recorded, from the measured per-hour rates; summary.json labels each figure.
"""
import json
from pathlib import Path

import analyze

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
DECODE = ("ffmpeg", "ffprobe")


def window(run_dir: Path, start: float, end: float) -> dict:
    header, samples = analyze.load(run_dir / "samples.ndjson")
    host_path = run_dir / "host-samples.ndjson"
    host = analyze.load(host_path) if host_path.is_file() else None
    return analyze.phase_metrics({"phase": "window", "start": start, "end": end}, header, samples, host)


def split(metrics: dict) -> dict:
    """Detection-phase CPU-seconds as decoding (ffmpeg, ffprobe) and the rest (frames, detector, evidence)."""
    kinds = metrics["cpu_s_by_kind"]
    decode = sum(v for k, v in kinds.items() if k in DECODE)
    return {"decode_cpu_s": round(decode, 1), "detect_cpu_s": round(metrics["cpu_s"] - decode, 1)}


def run_summary(name: str) -> dict:
    run_dir = RUNS / name
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    analysis = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
    phases = {p["phase"]: p for p in analysis["phases"]}
    hours = analysis["footage_s"] / 3600
    detection = phases["detection"]
    out = {"run": name, "backend": analysis["backend"], "cameras": analysis["cameras"], "footage_h": round(hours, 3),
           "decode": analysis["decode"], "candidates": analysis["candidates_detected"],
           "candidates_per_camera_hour": round(analysis["candidates_detected"] / hours, 1),
           "phases": phases, "detection_split": split(detection),
           "per_camera_hour": {"detection_wall_s": round(detection["wall_s"] / hours, 1),
                               "detection_cpu_s": round(detection["cpu_s"] / hours, 1),
                               **{k: round(v / hours, 1) for k, v in split(detection).items()}}}
    if analysis["cameras"] >= 16 and len(run["files"]) >= 8:
        files = sorted(run["files"], key=lambda f: f["start"])
        eight = window(run_dir, detection_start(run), files[7]["end"])
        out["first_8_cameras"] = {**{k: eight[k] for k in ("wall_s", "cpu_s", "avg_cores", "peak_cores", "rss_peak_mb")},
                                  "host_free_cpus_avg": eight.get("host_free_cpus_avg"),
                                  "host_free_cpus_min": eight.get("host_free_cpus_min"),
                                  **split(eight), "candidates": sum(f["candidates"] for f in files[:8])}
    for step in ("visual_check", "draft"):
        p = phases.get(step)
        if p and p.get("candidates"):
            out[f"per_candidate_{step}"] = {"wall_s": round(p["wall_s"] / p["candidates"], 2),
                                            "cpu_s": round(p["cpu_s"] / p["candidates"], 2), "measured_candidates": p["candidates"]}
    return out


def detection_start(run: dict) -> float:
    return next(p["start"] for p in run["phases"] if p["phase"] == "detection")


def night(summary: dict, cameras: int, hours_per_camera: float) -> dict:
    """One night: detection measured (1 h per camera, 8 or 16 cameras) or scaled; review of every candidate scaled."""
    measured = hours_per_camera == 1 and (cameras == summary["cameras"] or (cameras == 8 and "first_8_cameras" in summary))
    if measured:
        block = summary["phases"]["detection"] if cameras == summary["cameras"] else summary["first_8_cameras"]
        det_wall, det_cpu, candidates = block["wall_s"], block["cpu_s"], (
            summary["candidates"] if cameras == summary["cameras"] else block["candidates"])
    else:
        rate = summary["per_camera_hour"]
        det_wall, det_cpu = rate["detection_wall_s"] * cameras * hours_per_camera, rate["detection_cpu_s"] * cameras * hours_per_camera
        candidates = summary["candidates_per_camera_hour"] * cameras * hours_per_camera
    check, draft = summary["per_candidate_visual_check"], summary["per_candidate_draft"]
    return {"cameras": cameras, "hours_per_camera": hours_per_camera,
            "detection": {"wall_s": round(det_wall), "cpu_s": round(det_cpu),
                          "basis": "measured" if measured else "extrapolated from measured per-hour rates"},
            "candidates": round(candidates), "candidates_basis": "measured (synthetic footage)" if measured else
            "extrapolated from the measured candidates per camera-hour (synthetic footage)",
            "visual_check": {"wall_s": round(candidates * check["wall_s"]), "cpu_s": round(candidates * check["cpu_s"])},
            "draft": {"wall_s": round(candidates * draft["wall_s"]), "cpu_s": round(candidates * draft["cpu_s"])},
            "review_basis": f"extrapolated from {check['measured_candidates']} measured candidates",
            "per_100_candidates": {"wall_s": round(100 * (check["wall_s"] + draft["wall_s"])),
                                   "cpu_s": round(100 * (check["cpu_s"] + draft["cpu_s"]))}}


def main():
    runs = sorted(p.name for p in RUNS.iterdir() if (p / "analysis.json").is_file())
    summaries = {name: run_summary(name) for name in runs}
    nights = {}
    for name, summary in summaries.items():
        if "per_candidate_draft" in summary:
            nights[name] = [night(summary, c, h) for c in (8, 16) for h in (1, 12)]
    out = {"note": "Synthetic footage: the bundled clips looped, about 240 candidates per camera-hour; a real site has far "
                   "fewer, so the review totals at this density are an upper bound, and per_100_candidates is the rate to "
                   "scale by a site's own count. UGen300 at 0.9 A (reduced-performance mode).",
           "runs": summaries, "nights": nights}
    (HERE / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for name, summary in summaries.items():
        print(name, summary["per_camera_hour"], {k: summary.get(k) for k in ("per_candidate_visual_check", "per_candidate_draft")})


if __name__ == "__main__":
    main()
