#!/usr/bin/env python3
"""Join a host_load.py run's phases with its one-second samples: wall time, CPU-seconds, cores and memory per phase.

    python analyze.py RUN_DIR [--host-samples HOST.ndjson]        # writes RUN_DIR/analysis.json

From RUN_DIR/run.json (phase start and end times) and RUN_DIR/samples.ndjson (sampler.py, with the
run's process tree), for each phase:

- wall_s: end minus start.
- cpu_s: CPU-seconds (user + system) of the run's processes in the phase, the sampler left out, from
  the cumulative counter at the last sample at or before each end; cpu_s_by_kind splits it (ffmpeg:
  decoding; scan_worker on the CPU, or the measured process on the UGen300: frame handling, the
  detector and its evidence images; look_worker / draft_worker: the CPU visual check and drafts).
- avg_cores (cpu_s / wall_s) and peak_cores (the largest one-second value): logical CPUs kept busy.
- rss_peak_mb: the largest resident memory of the run's processes in one sample.
- free_cpus_avg / free_cpus_min: logical CPUs of the operating system the run ran in that were idle,
  on average and in the busiest second (logical CPUs x (1 - busy fraction)), every process counted.
- host_free_cpus_avg / host_free_cpus_min: the same for the Windows host: from --host-samples, a
  sampler without --pid on Windows, which also sees the WSL virtual machine (for a run inside WSL),
  or from the run's own samples when it ran on Windows.
- top_outside: the processes outside the run that used the most CPU in the phase (Windows host).
"""
import argparse
import json
from pathlib import Path

LEFT_OUT = {"sampler"}


def load(path: Path):
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    header, samples = lines[0], lines[1:]
    header["corrections"] = repair(samples, header["logical_cpus"])
    return header, samples


def repair(samples, cpus: int) -> list:
    """Undo double counts in the cumulative CPU-seconds per kind; returns what was corrected.

    The first sampler keyed a process by (pid, create_time). Inside WSL psutil derives create_time
    from the boot time, which moved during a run, so a running process could be taken for a new one
    and its whole CPU time counted again. One kind cannot use more than every logical CPU for the
    interval, so a step above that is such a double count; it is replaced by the step before it.
    """
    corrections, previous, offset, last_step = [], None, {}, {}
    for sample in samples:
        tree = sample.get("tree")
        if not tree:
            continue
        current = tree["cpu_s_by_kind"]
        fixed = {}
        for kind, value in current.items():
            raw_before = previous[0].get(kind, 0.0) if previous else 0.0
            step = value - raw_before
            dt = sample["t"] - previous[1] if previous else 1.0
            if previous and step > cpus * dt + 1:
                replacement = last_step.get(kind, 0.0)
                offset[kind] = offset.get(kind, 0.0) + step - replacement
                corrections.append({"t": sample["t"], "kind": kind, "step_s": round(step, 2), "kept_s": round(replacement, 2)})
                step = replacement
            last_step[kind] = step
            fixed[kind] = round(value - offset.get(kind, 0.0), 3)
        previous = (dict(current), sample["t"])
        tree["cpu_s_by_kind"] = fixed
        tree["cpu_s"] = round(sum(fixed.values()), 3)
    return corrections


def tree_cpu(sample) -> float:
    by_kind = (sample.get("tree") or {}).get("cpu_s_by_kind", {})
    return sum(v for k, v in by_kind.items() if k not in LEFT_OUT)


def tree_rss(sample) -> float:
    by_kind = (sample.get("tree") or {}).get("rss_mb_by_kind", {})
    return sum(v for k, v in by_kind.items() if k not in LEFT_OUT)


def at(samples, t):
    """The last sample at or before t (the first sample if none)."""
    chosen = samples[0]
    for sample in samples:
        if sample["t"] <= t:
            chosen = sample
        else:
            break
    return chosen


def kinds(sample):
    return {k: v for k, v in (sample.get("tree") or {}).get("cpu_s_by_kind", {}).items() if k not in LEFT_OUT}


def system(samples, start, end, cpus):
    inside = [s for s in samples if start < s["t"] <= end]
    if not inside:
        return {}
    busy = [s["busy"] for s in inside]
    return {"samples": len(inside), "busy_avg": round(sum(busy) / len(busy), 4),
            "free_cpus_avg": round(cpus * (1 - sum(busy) / len(busy)), 2), "free_cpus_min": round(cpus * (1 - max(busy)), 2)}


def phase_metrics(phase, header, samples, host=None):
    start, end = phase["start"], phase["end"]
    wall = end - start
    first, last = at(samples, start), at(samples, end)
    cpu = tree_cpu(last) - tree_cpu(first)
    before, after = kinds(first), kinds(last)
    by_kind = {k: round(after.get(k, 0) - before.get(k, 0), 2) for k in after if after.get(k, 0) - before.get(k, 0) > 0.005}
    inside = [s for s in samples if start < s["t"] <= end]
    peak, previous = 0.0, first
    for sample in inside:
        dt = sample["t"] - previous["t"]
        if dt > 0:
            peak = max(peak, (tree_cpu(sample) - tree_cpu(previous)) / dt)
        previous = sample
    rss = [tree_rss(s) for s in inside] or [tree_rss(last)]
    rss_kind = {}
    for sample in inside:
        for k, v in (sample.get("tree") or {}).get("rss_mb_by_kind", {}).items():
            if k not in LEFT_OUT:
                rss_kind[k] = max(rss_kind.get(k, 0), v)
    out = {"phase": phase["phase"], "wall_s": round(wall, 2), "cpu_s": round(cpu, 2), "cpu_s_by_kind": by_kind,
           "avg_cores": round(cpu / wall, 2) if wall > 0 else None, "peak_cores": round(peak, 2),
           "rss_peak_mb": round(max(rss), 1), "rss_peak_mb_by_kind": rss_kind,
           **{k if k == "samples" else k: v for k, v in system(samples, start, end, header["logical_cpus"]).items()}}
    if host or header["os"] == "win32":
        host_header, host_samples = host or (header, samples)  # a run on Windows: its own samples are the host's
        out.update({f"host_{k}": v for k, v in system(host_samples, start, end, host_header["logical_cpus"]).items()})
    source = (host[1] if host else samples) if (host or header["os"] == "win32") else []
    outside = {}
    for sample in source:
        if start < sample["t"] <= end:
            for name, cores in sample.get("top_cores", []):
                outside[name] = outside.get(name, 0.0) + cores
    if outside:
        seconds = max(1, len([s for s in source if start < s["t"] <= end]))
        out["top_outside_avg_cores"] = {k: round(v / seconds, 2) for k, v in sorted(outside.items(), key=lambda x: -x[1])[:5]}
    for key in ("files", "candidates", "exit_code", "load_seconds"):
        if key in phase:
            out[key] = phase[key]
    return out


def analyze(run_dir: Path, host_path: Path | None = None) -> dict:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    header, samples = load(run_dir / "samples.ndjson")
    host = load(host_path) if host_path else None
    phases = [phase_metrics(p, header, samples, host) for p in run["phases"]]
    result = {"backend": run["backend"], "site": run["site"], "cameras": run["cameras"], "hwaccel_requested": run["hwaccel_requested"],
              "footage_s": run.get("footage_s"), "files_done": run.get("files_done"),
              "candidates_detected": run.get("candidates_detected"), "logical_cpus": header["logical_cpus"],
              "physical_cores": header["physical_cores"], "sampler_os": header["os"],
              "cpu_double_counts_removed": header["corrections"],
              "host_sampler": str(host_path.name) if host_path else None, "phases": phases,
              "decode": sorted({(f.get("sampling") or {}).get("mode", "?") + " / " + str((f.get("sampling") or {}).get("hwaccel"))
                                for f in run.get("files", [])}),
              "candidate_steps": {entry["step"]: [t.get(f"{entry['step']}_s") for t in entry["timings"]]
                                  for entry in run.get("candidate_timings", [])},
              "review_outcomes": run.get("review_outcomes")}
    (run_dir / "analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--host-samples", type=Path)
    args = parser.parse_args(argv)
    result = analyze(args.run_dir, args.host_samples)
    for p in result["phases"]:
        if not p["wall_s"]:
            continue
        print(f"{p['phase']:>12}  wall {p['wall_s']:8.1f} s  cpu {p['cpu_s']:9.1f} s  avg {p['avg_cores']:5.2f}  peak {p['peak_cores']:5.2f}"
              f"  free {p.get('free_cpus_avg')}/{p.get('free_cpus_min')}  host free {p.get('host_free_cpus_avg')}/{p.get('host_free_cpus_min')}"
              f"  rss {p['rss_peak_mb']:.0f} MB  {p['cpu_s_by_kind']}")
    print("candidates", result["candidates_detected"], "footage_s", result["footage_s"], result["decode"])


if __name__ == "__main__":
    main()
