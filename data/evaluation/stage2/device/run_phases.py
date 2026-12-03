#!/usr/bin/env python3
"""Run TraceBrief's UGen300 mode end to end and record each phase's timing: one sample clip, then a demo night.

Runs on the device host with TRACEBRIEF_BACKEND=hailo (set here). Run from a local folder; the
HailoRT log goes to the working directory.

    python run_phases.py clip  --manifest hailo-manifest.local.json --runtime RUNTIME --out OUT [--sample warehouse-1]
    python run_phases.py night --manifest hailo-manifest.local.json --runtime RUNTIME --out OUT --site demo-site/site.json

clip: starts the server's HTTP handler in this process, loads the device as the server does at
start-up, submits the sample as a Fast search job using the default device profile through POST /api/jobs and polls the job until it
completes, keeping every change of phase and message. night: scans the site's NVR folder as
`python -m tracebrief.scan --until-idle` does, with each phase of each file timed. Both write JSON
records to OUT. The process is held to four CPUs (Windows: the affinity mask also covers ffmpeg).
"""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
import urllib.request

SRC = Path(__file__).resolve().parents[4] / "src"
CONDITIONS = "UGen300 over USB at 0.9 A (reduced-performance mode)"


def limit_cpus(count=4):
    os.environ.update(OMP_NUM_THREADS=str(count), OPENBLAS_NUM_THREADS=str(count))
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), (1 << count) - 1)
    elif hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(range(count)))


def setup(args):
    os.environ.update(TRACEBRIEF_BACKEND="hailo", TRACEBRIEF_HAILO_MANIFEST=str(Path(args.manifest).resolve()),
                      TRACEBRIEF_RUNTIME=str(Path(args.runtime).resolve()), PYTHONUTF8="1")
    sys.path.insert(0, str(SRC))
    from tracebrief import server
    import cv2
    cv2.setNumThreads(4)
    server.RUNTIME.mkdir(parents=True, exist_ok=True)
    return server


def save(out: Path, name: str, value):
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def warm(server) -> dict:
    tick = time.perf_counter()
    server.warm_device()
    health = server.device_health()
    if health["state"] != "ready":
        raise SystemExit(f"run_phases: the UGen300 is not ready: {health['error']}")
    return {"warm_up_s": round(time.perf_counter() - tick, 3), "health": health}


def clip(args):
    server = setup(args)
    from http.server import ThreadingHTTPServer
    started = datetime.now(timezone.utc).isoformat()
    loaded = warm(server)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, body=None):
        request = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())
    profiles = call("/api/search-profiles")
    job = call("/api/jobs", {"sample_id": args.sample, "search_profile": profiles["default"]})
    tick, trace, last, polls = time.perf_counter(), [], None, {}
    while job["status"] not in ("completed", "failed"):
        time.sleep(0.25)
        asked = time.perf_counter()
        job = call(f"/api/jobs/{job['id']}")
        # The poll runs in this process, so its answer waits while the VLM's token read holds the GIL.
        polls.setdefault(job.get("phase") or job["status"], []).append(time.perf_counter() - asked)
        seen = (job.get("phase"), job.get("status"), job.get("message", "").split(" · ")[0])
        if seen != last:
            trace.append({"t_s": round(time.perf_counter() - tick, 2), "status": job["status"], "phase": job.get("phase"),
                          "progress": job.get("progress"), "message": job.get("message")})
            last = seen
    wall = round(time.perf_counter() - tick, 3)
    latency = {phase: {"polls": len(values), "median_s": round(sorted(values)[len(values) // 2], 3), "max_s": round(max(values), 3)}
               for phase, values in polls.items()}
    httpd.shutdown()
    runtime = server.DEVICE["runtime"]
    switches = runtime.turns.switches if runtime else None
    server.close_device()
    if job["status"] != "completed":
        raise SystemExit(f"run_phases: the job failed: {job.get('error')}")
    result = job["result"]
    events = result["events"]
    summary = {"conditions": CONDITIONS, "started_at": started, "sample": args.sample, "job": job["id"],
               "device_load": {"warm_up_s": loaded["warm_up_s"], **loaded["health"]["device"]["load_seconds"]},
               "hardware": result["hardware_label"], "hefs": result["device"]["hefs"],
               "submitted_to_completed_s": wall, "analysis_seconds": result["analysis_seconds"],
               "schedule": result["schedule"], "model_switches_in_job": switches,
               "detector": {"sampled_frames": result["vision_timing"]["sampled_frames"],
                            "inference_s": result["vision_timing"]["inference_s"],
                            "inference_ms_per_frame": result["vision_timing"]["inference_ms_per_frame"],
                            "frames_per_submission": result["device"]["detector"]["frames_per_submission"]},
               "candidates": [{"id": e["id"], "start": e["start"], "end": e["end"], "visual_check": e["visual_check"].get("status"),
                               "visual_check_s": e["visual_check"].get("seconds"), "ttft_s": e["visual_check"].get("ttft_s"),
                               "tokens_per_s": e["visual_check"].get("tokens_per_s"), "draft_method": e.get("generation_method"),
                               "draft_tokens_per_s": ((e.get("generation_provenance") or {}).get("raw_model_output") or {}).get("tokens_per_s"),
                               "draft_s": ((e.get("generation_provenance") or {}).get("raw_model_output") or {}).get("generation_seconds")}
                              for e in events],
               "trace": trace, "trace_note": "Polled from this process: during generation the answers are late (see poll_latency), "
                                             "so use schedule.phases for the phase times.",
               "poll_latency": latency}
    out = Path(args.out)
    save(out, "clip-summary.json", summary)
    save(out, "clip-job.json", job)
    print(json.dumps({k: summary[k] for k in ("submitted_to_completed_s", "schedule")}, indent=2))


def night(args):
    server = setup(args)
    from tracebrief import scan, site_config
    started = datetime.now(timezone.utc).isoformat()
    loaded = warm(server)
    site = site_config.load(args.site)
    t0, log = time.perf_counter(), []

    def timed(name, function):
        def run(job_id, row, site):
            tick = time.perf_counter()
            outcome = "error"
            try:
                summary = function(job_id, row, site)
                outcome = summary.get("phase", "done")
                return summary
            finally:
                log.append({"phase": name, "file": row["path"], "job": job_id, "start_s": round(tick - t0, 3),
                            "end_s": round(time.perf_counter() - t0, 3), "next": outcome})
        return run
    scanner = scan.Scanner(site, server.RUNTIME, device_state=server.device_health,
                           phases={name: timed(name, function) for name, function in scan.DEVICE_PHASES.items()})
    code = scanner.until_idle()
    wall = round(time.perf_counter() - t0, 3)
    runtime = server.DEVICE["runtime"]
    switches = runtime.turns.switches if runtime else None
    status = scanner.status()
    rows = scanner.rows("state = 'done'")
    jobs = {row["job_id"]: server.read_job(row["job_id"]) for row in rows}
    server.close_device()
    spec = importlib.util.spec_from_file_location("scan_report", SRC.parent / "scripts" / "scan_report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    phases = {}
    for entry in log:
        total = phases.setdefault(entry["phase"], {"steps": 0, "seconds": 0.0, "first_start_s": entry["start_s"], "last_end_s": 0.0})
        total["steps"] += 1
        total["seconds"] = round(total["seconds"] + entry["end_s"] - entry["start_s"], 3)
        total["last_end_s"] = max(total["last_end_s"], entry["end_s"])
    order = [entry["phase"] for entry in log]
    summary = {"conditions": CONDITIONS, "started_at": started, "site": site["id"], "drafts": site["drafts"], "exit_code": code,
               "device_load": {"warm_up_s": loaded["warm_up_s"], **loaded["health"]["device"]["load_seconds"]},
               "hardware": loaded["health"]["hardware"], "files_done": len(rows), "files": len(scanner.rows()),
               "wall_s": wall, "model_switches": switches,
               "phases_never_interleaved": order == sorted(order, key=list(server.PHASES).index),
               "phase_totals": phases, "steps": log, "schedule": status["schedule"],
               "footage_s": round(sum(r["duration"] or 0 for r in rows), 3),
               "candidates": sum(r["candidates"] or 0 for r in rows),
               "verdicts": scan.verdict_counts([e for job in jobs.values() for e in job["result"]["events"]]),
               "draft_methods": sorted({e.get("generation_method") for job in jobs.values() for e in job["result"]["events"]} - {None}),
               "scan_report": report.summarize(rows, jobs)}
    out = Path(args.out)
    save(out, "night-summary.json", summary)
    save(out, "night-status.json", status)
    save(out, "night-files.json", [{k: (json.loads(v) if k == "stats" and v else v) for k, v in row.items()} for row in rows])
    print(json.dumps({k: summary[k] for k in ("wall_s", "files_done", "candidates", "phases_never_interleaved", "phase_totals")}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("clip", "night"))
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sample", default="warehouse-1")
    parser.add_argument("--site")
    args = parser.parse_args(argv)
    limit_cpus()
    (clip if args.mode == "clip" else night)(args)


if __name__ == "__main__":
    main()
