#!/usr/bin/env python3
"""Sample host CPU and memory once a second while a measured run works (psutil; Windows or Linux).

    python sampler.py --out samples.ndjson [--pid PID] [--interval 1] [--stop-file PATH]

Each line: the time (time.time()), the busy fraction of every logical CPU of this operating system
over the last interval and its mean, memory in use, and, with --pid, the process tree under PID:
its cumulative CPU-seconds (user + system of every process seen in the tree, including processes
that have since exited, counted up to their last sample), its resident memory now, and both per
kind of process (ffmpeg, the scan worker, the visual-check and drafting workers, the measured
process itself, this sampler, other; analyze.py leaves the sampler out), and the --top busiest
processes outside the tree, in logical CPUs. Stops when PID exits, when the stop file appears, or on
SIGTERM / Ctrl+C.

A process that starts and exits between two samples is not seen, and the CPU a process uses after
its last sample is not counted; at one sample a second both are a fraction of a second per process.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

import psutil

STOP = False


def kind(process: psutil.Process, root: int) -> str:
    if process.pid == root:
        return "measured"
    try:
        name = process.name().lower()
        line = " ".join(process.cmdline()).lower()
    except (psutil.Error, OSError):
        return "other"
    for key in ("ffprobe", "ffmpeg"):
        if name.startswith(key):
            return key
    if "sampler.py" in line:
        return "sampler"
    for key in ("scan_worker", "look_worker", "draft_worker", "look_local", "generate_local", "vision_worker"):
        if key in line:
            return key
    return "other:" + name


def busy(before, after) -> float:
    total = sum(after) - sum(before)
    idle = (after.idle - before.idle) + (getattr(after, "iowait", 0) - getattr(before, "iowait", 0))
    return max(0.0, min(1.0, 1 - idle / total)) if total > 0 else 0.0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pid", type=int)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--top", type=int, default=5, help="also record the N busiest processes outside the tree")
    args = parser.parse_args(argv)

    def stop(*_):
        global STOP
        STOP = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    root = psutil.Process(args.pid) if args.pid else None
    seen = {}  # pid -> [kind, cpu_s at last sample, cpu_s counted when first seen, create_time]
    counted = {}  # kind -> cumulative cpu_s
    per_cpu = psutil.cpu_times(percpu=True)
    started = time.time()
    watched = {}  # pid -> psutil.Process, for the busiest processes outside the tree
    with args.out.open("w", encoding="utf-8") as out:
        out.write(json.dumps({"start": started, "logical_cpus": psutil.cpu_count(), "physical_cores": psutil.cpu_count(logical=False),
                              "memory_total_gb": round(psutil.virtual_memory().total / 2**30, 2), "os": sys.platform,
                              "root_pid": args.pid}) + "\n")
        while not STOP:
            time.sleep(args.interval)
            now_cpu = psutil.cpu_times(percpu=True)
            fractions = [busy(a, b) for a, b in zip(per_cpu, now_cpu)]
            per_cpu = now_cpu
            line = {"t": round(time.time(), 3), "busy": round(sum(fractions) / len(fractions), 4),
                    "percpu": [round(f, 3) for f in fractions], "mem_used_gb": round(psutil.virtual_memory().used / 2**30, 3)}
            processes = []
            if root is not None:
                try:
                    processes = [root] + root.children(recursive=True)
                except psutil.NoSuchProcess:
                    break
                rss, rss_kind, live = 0, {}, {}
                for process in processes:
                    try:
                        with process.oneshot():
                            # Keyed by pid; create_time is checked loosely (inside WSL it follows a boot time that moves).
                            created = process.create_time()
                            key = process.pid
                            if key in seen and abs(seen[key][3] - created) > 30:
                                del seen[key]  # the pid was reused
                            times = process.cpu_times()
                            memory = process.memory_info().rss
                    except (psutil.Error, OSError):
                        continue
                    cpu = times.user + times.system
                    if key not in seen:
                        # A process already running when sampling began counts from here; a new one from its start.
                        seen[key] = [kind(process, args.pid), cpu, 0.0 if created < started else cpu, created]
                        counted[seen[key][0]] = counted.get(seen[key][0], 0.0) + seen[key][2]
                    else:
                        delta = max(0.0, cpu - seen[key][1])
                        seen[key][1] = cpu
                        counted[seen[key][0]] = counted.get(seen[key][0], 0.0) + delta
                    name = seen[key][0]
                    rss += memory
                    rss_kind[name] = rss_kind.get(name, 0) + memory
                    live[name] = live.get(name, 0) + 1
                line["tree"] = {"cpu_s": round(sum(counted.values()), 3), "rss_mb": round(rss / 2**20, 1),
                                "cpu_s_by_kind": {k: round(v, 3) for k, v in counted.items()},
                                "rss_mb_by_kind": {k: round(v / 2**20, 1) for k, v in rss_kind.items()}, "processes": live}
            if args.top:
                tree_pids = {p.pid for p in processes} if root is not None else set()
                current = {}
                for process in psutil.process_iter():
                    if process.pid in tree_pids or process.pid == 0:
                        continue
                    known = watched.get(process.pid)
                    current[process.pid] = known if known is not None and known.is_running() else process
                    try:
                        value = current[process.pid].cpu_percent(None)
                    except (psutil.Error, OSError):
                        continue
                    current[process.pid]._last = value
                watched = current
                ranked = sorted(((getattr(p, "_last", 0.0), p) for p in current.values()), key=lambda x: -x[0])[:args.top]
                names = []
                for value, process in ranked:
                    try:
                        names.append([process.name(), round(value / 100, 2)])
                    except (psutil.Error, OSError):
                        pass
                line["top_cores"] = names
            out.write(json.dumps(line) + "\n")
            out.flush()
            if args.stop_file and args.stop_file.exists():
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
