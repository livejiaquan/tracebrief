#!/usr/bin/env python3
"""Throughput of an overnight scan, per stage, from the records the scan wrote; with a labelled site-scale extrapolation.

Reads the site's queue (<runtime>/scan/<site id>/queue.sqlite3) and the review job of every scanned
file, and reports per backend: footage, wall time per stage (detection: decoding, inference,
evidence images, hashing; then the visual check and the draft of each candidate), candidates per
hour of footage and real-time factor. Everything is measured, from the records, except the
"extrapolation" block, which scales measured costs to --cameras x --hours of footage in files of
--file-minutes, processed one file at a time, and says so: a fixed cost per file (worker start,
model load, probing), a cost per hour of footage (decoding, detector, hashing; from
--detection-record, a long file's record, when given) and a cost per candidate (evidence images,
visual check, draft). A scan run with
TRACEBRIEF_BACKEND=hailo is reported the same way, with the device that ran it; nothing about the
UGen300 is estimated here.

    python scripts/scan_report.py --site site.json [--night 2026-11-04] [--cameras 16 --hours 12 --file-minutes 60]
                                  [--detection-record long/vision-output.json] [--json out.json]
"""
import argparse
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tracebrief import site_config  # noqa: E402

# The detection stage: waiting for decoded frames, the detector (letterbox, model, box decoding), evidence images,
# the source hash and the model load; the rest is starting the worker, probing and writing records.
DETECTION_PARTS = ("decode_wait_s", "detector_s", "evidence_s", "hash_s", "model_load_s")


def median(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 3) if values else None


def total(values):
    return round(sum(v for v in values if v is not None), 3)


def summarize(rows: list[dict], jobs: dict, cameras: int = 16, hours: float = 12.0, file_minutes: float = 60.0,
              detection_record: dict | None = None) -> dict:
    """rows: queue rows (state done, with stats); jobs: job_id -> job record. Returns the report, per backend."""
    report = {}
    for row in rows:
        job = jobs.get(row["job_id"]) or {}
        result = job.get("result") or {}
        stats = json.loads(row["stats"]) if isinstance(row.get("stats"), str) else (row.get("stats") or {})
        backend = stats.get("backend") or result.get("backend") or "cpu"
        group = report.setdefault(backend, {"hardware": set(), "files": 0, "footage_s": 0.0, "processing_s": 0.0, "candidates": 0,
                                            "sampled_frames": 0, "detection_s": 0.0, "parts": {k: 0.0 for k in DETECTION_PARTS},
                                            "decode_cpu_s": 0.0, "inference_s": 0.0, "overhead": [], "visual": [], "draft_overnight": [], "draft_on_open": [],
                                            "modes": {}, "hwaccel": {}, "paths": {}, "verdicts": {}})
        group["hardware"].add(result.get("hardware_label") or backend)
        group["files"] += 1
        group["footage_s"] += row.get("duration") or 0.0
        group["processing_s"] += row.get("processing_s") or 0.0
        group["candidates"] += row.get("candidates") or 0
        group["sampled_frames"] += stats.get("sampled_frames") or 0
        group["detection_s"] += stats.get("detection_s") or 0.0
        for key in DETECTION_PARTS:
            group["parts"][key] += stats.get(key) or 0.0
        group["decode_cpu_s"] += stats.get("decode_cpu_s") or 0.0
        group["inference_s"] += stats.get("inference_s") or 0.0
        group["overhead"].append((stats.get("detection_s") or 0.0) - sum(stats.get(k) or 0.0 for k in DETECTION_PARTS if k != "model_load_s"))
        for step in stats.get("candidates") or []:
            if "visual_check_s" in step:
                group["visual"].append(step["visual_check_s"])
            if "draft_s" in step:
                group["draft_overnight"].append(step["draft_s"])
        group["draft_on_open"] += [t["draft_s"] for t in (job.get("drafting") or {}).get("timings", []) if "draft_s" in t]
        sampling = stats.get("sampling") or {}
        mode = sampling.get("mode") or "unknown"
        group["modes"][mode] = group["modes"].get(mode, 0) + 1
        hw = sampling.get("hwaccel") or "software"
        group["hwaccel"][hw] = group["hwaccel"].get(hw, 0) + 1
        if sampling.get("decode_path"):
            group["paths"][sampling["decode_path"]] = group["paths"].get(sampling["decode_path"], 0) + 1
        for key, count in (stats.get("verdicts") or {}).items():
            group["verdicts"][key] = group["verdicts"].get(key, 0) + count
    out = {}
    for backend, g in report.items():
        footage_h = g["footage_s"] / 3600
        drafts = g["draft_overnight"] + g["draft_on_open"]
        other = g["detection_s"] - sum(g["parts"].values())
        measured = {
            "hardware": sorted(g["hardware"]), "files": g["files"], "footage_s": round(g["footage_s"], 1),
            "sampled_frames": g["sampled_frames"], "candidates": g["candidates"], "verdicts": g["verdicts"],
            "processing_s": round(g["processing_s"], 1),
            "realtime_factor": round(g["footage_s"] / g["processing_s"], 2) if g["processing_s"] else None,
            "candidates_per_footage_hour": round(g["candidates"] / footage_h, 1) if footage_h else None,
            "sampling_modes": g["modes"], "decoders": g["hwaccel"], **({"decode_paths": g["paths"]} if g["paths"] else {}),
            "stages_s": {"detection": round(g["detection_s"], 1),
                         **{f"detection.{k[:-2]}": round(v, 1) for k, v in g["parts"].items()},
                         "detection.other (worker start, probing, records)": round(other, 1),
                         "of which model inference": round(g["inference_s"], 1),
                         "visual_check": total(g["visual"]), "draft": total(drafts)},
            "decoder_cpu_s": round(g["decode_cpu_s"], 1),
            "per_candidate_s": {"visual_check_median": median(g["visual"]), "draft_median": median(drafts),
                                "drafts_overnight": len(g["draft_overnight"]), "drafts_on_open": len(g["draft_on_open"])},
            "detection_s_per_footage_hour": round(g["detection_s"] / footage_h, 1) if footage_h else None,
            "per_file_overhead_s_median": median(g["overhead"]),
            "scaling_s_per_footage_hour": round((g["parts"]["decode_wait_s"] + g["parts"]["detector_s"] + g["parts"]["hash_s"]) / footage_h, 1)
            if footage_h else None,
            "evidence_s_per_candidate": round(g["parts"]["evidence_s"] / g["candidates"], 3) if g["candidates"] else None,
        }
        out[backend] = {"measured": measured, "extrapolation": extrapolate(measured, cameras, hours, file_minutes, detection_record)}
    return out


def long_file_rate(record: dict) -> dict:
    """Decoding, detector and hash seconds per hour of footage from one scan record (vision-output.json) of a long file."""
    timing, duration = record["timing"], record["video"]["duration_s"]
    seconds = (timing.get("decode_wait_s") or 0) + (timing.get("detector_s") or 0) + (timing.get("hash_s") or 0)
    return {"file": Path(record["video"]["path"]).name, "duration_s": duration, "mode": record.get("sampling", {}).get("mode"),
            "s_per_footage_hour": round(seconds * 3600 / duration, 1), "decode_cpu_s": timing.get("decode_cpu_s"),
            "wall_s": timing.get("wall_s")}


def extrapolate(measured: dict, cameras: int, hours: float, file_minutes: float = 60.0, detection_record: dict | None = None) -> dict:
    """Measured costs scaled to cameras x hours of footage in files of file_minutes, one file at a time.

    An extrapolation, not a measurement: it assumes the costs scale linearly and the host is as loaded
    as during the measured run.
    """
    if not measured["footage_s"]:
        return {"label": "EXTRAPOLATION: nothing measured"}
    footage_h = cameras * hours
    files = cameras * math.ceil(hours * 60 / file_minutes)
    rate = long_file_rate(detection_record) if detection_record else None
    per_hour = rate["s_per_footage_hour"] if rate else measured["scaling_s_per_footage_hour"]
    overhead = measured["per_file_overhead_s_median"] or 0.0
    per_candidate = {"evidence": measured["evidence_s_per_candidate"] or 0.0,
                     "visual_check": measured["per_candidate_s"]["visual_check_median"] or 0.0,
                     "draft": measured["per_candidate_s"]["draft_median"] or 0.0}
    cases = []
    for label, candidates_per_hour in (("at the demo's candidate rate (synthetic clips, dense)", measured["candidates_per_footage_hour"]),
                                       ("at 1 candidate per camera-hour", 1.0), ("at 5 candidates per camera-hour", 5.0),
                                       ("at 20 candidates per camera-hour", 20.0)):
        candidates = footage_h * (candidates_per_hour or 0)
        detection = files * overhead + footage_h * per_hour + candidates * per_candidate["evidence"]
        checks, drafts = candidates * per_candidate["visual_check"], candidates * per_candidate["draft"]
        cases.append({"case": label, "candidates_per_camera_hour": candidates_per_hour, "candidates": round(candidates),
                      "detection_h": round(detection / 3600, 2), "visual_check_h": round(checks / 3600, 2),
                      "draft_overnight_h": round(drafts / 3600, 2), "total_with_drafts_h": round((detection + checks + drafts) / 3600, 2),
                      "total_drafts_on_open_h": round((detection + checks) / 3600, 2)})
    return {"label": f"EXTRAPOLATION, not a measurement: {cameras} cameras x {hours:g} h ({footage_h:g} camera-hours) in "
                     f"{files} files of {file_minutes:g} min, one file at a time on the same host",
            "camera_hours": footage_h, "files": files, "per_file_overhead_s": overhead, "detection_s_per_footage_hour": per_hour,
            "detection_rate_from": rate or "the scanned files themselves", "per_candidate_s": per_candidate, "cases": cases}


def markdown(report: dict, night: str | None) -> str:
    lines = [f"# Overnight scan throughput{f' · night of {night}' if night else ''}", ""]
    for backend, part in report.items():
        m = part["measured"]
        lines += [f"## {backend} · {', '.join(m['hardware'])}", "",
                  f"Measured: {m['files']} files, {m['footage_s']:g} s of footage, {m['sampled_frames']} sampled frames, "
                  f"{m['candidates']} candidates ({m['candidates_per_footage_hour']} per hour of footage), "
                  f"{m['processing_s']:g} s processing ({m['realtime_factor']}x real time). Sampling: {m['sampling_modes']}; decoders: {m['decoders']}.", "",
                  "| stage | seconds |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in m["stages_s"].items()]
        lines += [f"| per candidate: visual check (median) | {m['per_candidate_s']['visual_check_median']} |",
                  f"| per candidate: draft (median) | {m['per_candidate_s']['draft_median']} |", ""]
        e = part["extrapolation"]
        lines += [f"**{e['label']}**", ""]
        if e.get("cases"):
            lines += [f"Per file {e['per_file_overhead_s']} s; per hour of footage {e['detection_s_per_footage_hour']} s "
                      f"(from {e['detection_rate_from'] if isinstance(e['detection_rate_from'], str) else e['detection_rate_from']['file']}); "
                      f"per candidate {e['per_candidate_s']}.", ""]
        if e.get("cases"):
            lines += ["| case | candidates | detection h | visual check h | drafts h | total h (drafts overnight) | total h (drafts on open) |",
                      "|---|---|---|---|---|---|---|"]
            lines += [f"| {c['case']} | {c['candidates']} | {c['detection_h']} | {c['visual_check_h']} | {c['draft_overnight_h']} | "
                      f"{c['total_with_drafts_h']} | {c['total_drafts_on_open_h']} |" for c in e["cases"]]
        lines.append("")
    if "hailo" not in report:
        lines += ["UGen300: not measured. Run the same scan with TRACEBRIEF_BACKEND=hailo on the device and this script reports it.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Per-stage throughput of an overnight scan")
    parser.add_argument("--site", required=True, type=Path)
    parser.add_argument("--night", help="only this night (default: every night in the queue)")
    parser.add_argument("--runtime", type=Path, default=Path(os.environ.get("TRACEBRIEF_RUNTIME", ROOT / ".runtime")))
    parser.add_argument("--cameras", type=int, default=16)
    parser.add_argument("--hours", type=float, default=12.0)
    parser.add_argument("--file-minutes", type=float, default=60.0, help="length of one NVR file, for the per-file cost")
    parser.add_argument("--detection-record", type=Path, help="vision-output.json of a long scanned file, for the per-hour rate")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    site = site_config.load(args.site)
    database = args.runtime.resolve() / "scan" / site["id"] / "queue.sqlite3"
    with sqlite3.connect(database) as db:
        db.row_factory = sqlite3.Row
        query, values = "SELECT * FROM files WHERE state = 'done'", []
        if args.night:
            query, values = query + " AND night = ?", [args.night]
        rows = [dict(r) for r in db.execute(query, values)]
    jobs = {}
    for row in rows:
        path = args.runtime.resolve() / "jobs" / row["job_id"] / "job.json"
        if path.is_file():
            jobs[row["job_id"]] = json.loads(path.read_text(encoding="utf-8"))
    record = json.loads(args.detection_record.read_text(encoding="utf-8")) if args.detection_record else None
    report = summarize(rows, jobs, args.cameras, args.hours, args.file_minutes, record)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(markdown(report, args.night))
    return 0


if __name__ == "__main__":
    sys.exit(main())
