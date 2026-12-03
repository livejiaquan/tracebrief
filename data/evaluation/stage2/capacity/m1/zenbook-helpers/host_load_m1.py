#!/usr/bin/env python3
"""Run TraceBrief's overnight scan on a long synthetic NVR export and record the host load of each phase.

    python host_load.py --backend cpu|hailo --site SITE --runtime RUNTIME --out OUT [--cameras K] [--review N]
                        [--manifest hailo-manifest.local.json] [--hwaccel auto|off] [--baseline 30]

The phases, in order, each with its start and end time (time.time()) in OUT/phases.json:

1. baseline: the run waits --baseline seconds with nothing loaded, to record what the host does without it.
2. load: hailo: the server's start-up load of both UGen300 models. cpu: one warm-up candidate (its
   visual check and draft start and hash the resident llama.cpp workers); it is not counted below.
3. detection: the overnight scan (scan.Scanner.until_idle, the code `python -m tracebrief.scan
   --until-idle` runs) over the first K recordings of the site, with the visual checks and drafts
   left out (server.review_candidates is replaced by a no-op for this phase only). Decoding (ffmpeg,
   started by the scan) runs alongside the detector; the sampler tells their CPU apart by process.
4. visual_check: server.review_candidates on N of the night's candidates, taken in turn from each
   recording, visual checks only (cpu: draft=False; hailo: steps=("visual_check",)).
5. draft: the same N candidates' drafts.

A sampler process (sampler.py) records the host's CPU and memory and the process tree of this run
every second into OUT/samples.ndjson; analyze.py joins the two. The host's other processes are not
stopped: the baseline phase shows their load.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
SRC = Path(r"tracebrief\repo\src")  # M1 copy: the kit tree
PHASES = []


class phase:
    def __init__(self, name, **extra):
        self.name, self.extra = name, extra

    def __enter__(self):
        self.start = time.time()
        print(f"host_load: {self.name} started", file=sys.stderr, flush=True)
        return self.extra

    def __exit__(self, *exc):
        PHASES.append({"phase": self.name, "start": round(self.start, 3), "end": round(time.time(), 3), **self.extra})
        print(f"host_load: {self.name} {time.time() - self.start:.1f} s", file=sys.stderr, flush=True)


def subset(site: dict, runtime: Path, cameras: int | None) -> dict:
    """The site with only its first K recordings: a watch folder of hard links to them (same size and mtime)."""
    files = sorted(p for p in Path(site["watch"]).rglob("*.mp4"))
    if cameras is None or cameras >= len(files):
        return site, files
    watch = runtime / f"watch-{cameras}"
    if watch.exists():
        shutil.rmtree(watch)
    watch.mkdir(parents=True)
    for path in files[:cameras]:
        os.link(path, watch / path.name)
    return {**site, "watch": str(watch)}, files[:cameras]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("cpu", "hailo"), required=True)
    parser.add_argument("--site", required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cameras", type=int)
    parser.add_argument("--review", type=int, default=24, help="candidates given a visual check and a draft")
    parser.add_argument("--manifest")
    parser.add_argument("--hwaccel", choices=("auto", "off", "d3d11va", "qsv"), default="auto")
    parser.add_argument("--baseline", type=float, default=30)
    args = parser.parse_args(argv)
    args.runtime = args.runtime.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.update(TRACEBRIEF_BACKEND=args.backend, TRACEBRIEF_RUNTIME=str(args.runtime), PYTHONUTF8="1")
    if args.manifest:
        os.environ["TRACEBRIEF_HAILO_MANIFEST"] = str(Path(args.manifest).resolve())
    sys.path.insert(0, str(SRC))
    sampler = subprocess.Popen([sys.executable, str(HERE / "sampler.py"), "--out", str(args.out / "samples.ndjson"),
                                "--pid", str(os.getpid())])
    started = datetime.now(timezone.utc).isoformat()
    from tracebrief import scan, server, site_config, sampling
    server.RUNTIME.mkdir(parents=True, exist_ok=True)
    site = site_config.load(args.site)
    site["hwaccel"] = args.hwaccel
    site, files = subset(site, args.runtime, args.cameras)
    device, record = None, {}
    try:
        with phase("baseline"):
            time.sleep(args.baseline)

        def candidate_jobs(scanner):
            rows = scanner.rows("state = 'done'")
            jobs = []
            for row in rows:
                directory = server.job_path(row["job_id"]).parent
                raw = server.load_json(directory / "vision-output.json")
                events = server.load_json(directory / "scan-events.json")["events"]
                jobs.append((row, directory, raw, events))
            return rows, jobs

        def review(chosen, step, all_timings):
            for row, directory, raw, events in chosen:
                timings = []  # per recording: candidate ids repeat across recordings
                video = raw.get("video", {})
                size = (int(video.get("width", 0)), int(video.get("height", 0)))
                path = Path(site["watch"]) / row["path"]
                if device is None:
                    server.review_candidates(row["job_id"], events, path, size, directory, None, crop=scan.decoded_crop(raw),
                                             draft=(step == "draft"), timings=timings)
                else:
                    server.review_candidates(row["job_id"], events, path, size, directory, device, crop=scan.decoded_crop(raw),
                                             steps=(step,), timings=timings)
                all_timings.extend({"job": row["job_id"], **t} for t in timings)

        real_review = server.review_candidates
        if args.backend == "hailo":
            with phase("load") as entry:
                server.warm_device()
                health = server.device_health()
                if health["state"] != "ready":
                    raise SystemExit(f"host_load: the UGen300 is not ready: {health['error']}")
                device = server.DEVICE["runtime"]
                entry["load_seconds"] = health["device"]["load_seconds"]
            record["device"] = {"hardware": health["hardware"], "hailort": health["hailort_version"], "hefs": health["device"].get("hefs")}
        scanner = scan.Scanner(site, server.RUNTIME, device_state=server.device_health if device else None)
        per_file = []
        real_detect = scan.detect

        def timed_detect(job_id, path, *rest, **options):  # M1: scan.detect takes ignore= now
            tick = time.time()
            raw = real_detect(job_id, path, *rest, **options)
            per_file.append({"file": Path(path).name, "start": round(tick, 3), "end": round(time.time(), 3),
                             "candidates": len(raw.get("events", [])), "timing": raw.get("timing"), "sampling": raw.get("sampling"),
                             "video": {k: raw.get("video", {}).get(k) for k in ("duration_s", "width", "height", "fps", "frame_count")}})
            return raw
        scan.detect = timed_detect
        server.review_candidates = lambda *a, **k: None
        try:
            with phase("detection", files=len(files)) as entry:
                code = scanner.until_idle()
                entry["exit_code"] = code
        finally:
            server.review_candidates = real_review
            scan.detect = real_detect
        rows, jobs = candidate_jobs(scanner)
        record["files"] = per_file
        record["candidates_detected"] = sum(len(j[3]) for j in jobs)
        record["files_done"] = len(rows)
        record["footage_s"] = round(sum(r["duration"] or 0 for r in rows), 3)
        # N candidates, one from each recording in turn; on the CPU one more first, to start the workers.
        queue = [[(job, event) for event in job[3]] for job in jobs]
        picked, index = [], 0
        while len(picked) < args.review + (1 if device is None and args.review else 0) and any(queue):
            if queue[index % len(queue)]:
                picked.append(queue[index % len(queue)].pop(0))
            index += 1

        def grouped(pairs):
            out = {}
            for job, event in pairs:
                out.setdefault(job[0]["job_id"], (job[0], job[1], job[2], []))[3].append(event)
            return list(out.values())
        if device is None and picked:
            warm, picked = picked[:1], picked[1:]
            with phase("load") as entry:
                timings = []
                review(grouped(warm), "visual_check", timings)
                review(grouped(warm), "draft", timings)
                entry["warm_up_candidate"] = timings
        chosen = grouped(picked)
        record["candidate_timings"] = []
        for step in ("visual_check", "draft"):
            timings = []
            with phase(step, candidates=len(picked)):
                review(chosen, step, timings)
            record["candidate_timings"].append({"step": step, "timings": timings})
        record["review_outcomes"] = [{"id": e["id"], "visual_check": (e.get("visual_check") or {}).get("status"),
                                      "visual_check_s": (e.get("visual_check") or {}).get("seconds"),
                                      "draft_method": e.get("generation_method")} for _, e in picked]
    finally:
        if device is not None:
            server.close_device()
        time.sleep(2)
        sampler.terminate()
        try:
            sampler.wait(timeout=10)
        except subprocess.TimeoutExpired:
            sampler.kill()
    summary = {"backend": args.backend, "started_at": started, "site": site["id"], "cameras": len(files),
               "hwaccel_requested": args.hwaccel, "review_requested": args.review,
               "host": {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
                        "logical_cpus": os.cpu_count()},
               "settings": {k: site.get(k) for k in ("sample_fps", "decode", "decode_threads", "decode_workers", "drafts", "search_profile")},
               "env": {k: os.environ.get(k) for k in ("TRACEBRIEF_VLM_THREADS", "TRACEBRIEF_CPU_WORKERS", "TRACEBRIEF_VLM_MODEL",
                                                     "TRACEBRIEF_VLM_PROJECTOR", "TRACEBRIEF_LLM_MODEL", "TRACEBRIEF_FFMPEG")},
               "phases": PHASES, **record}
    (args.out / "run.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"phases": [(p["phase"], round(p["end"] - p["start"], 1)) for p in PHASES],
                      "candidates_detected": record.get("candidates_detected")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
