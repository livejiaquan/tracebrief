"""Detection CPU-seconds inside the per-recording detect() windows only (excludes the scan's per-file finalization:
the SHA-256 re-hash in scan.finish and, on the UGen300 path, the no-op review phases). Usage: file_windows.py ANALYZE_DIR RUN_DIR..."""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import analyze
for run in sys.argv[2:]:
    run = Path(run)
    r = json.loads((run / "run.json").read_text())
    header, samples = analyze.load(run / "samples.ndjson")
    host = analyze.load(run / "host-samples.ndjson") if (run / "host-samples.ndjson").is_file() else None
    tot, kinds, wall = 0.0, {}, 0.0
    for f in r["files"]:
        m = analyze.phase_metrics({"phase": "w", "start": f["start"], "end": f["end"]}, header, samples, host)
        tot += m["cpu_s"]; wall += m["wall_s"]
        for k, v in m["cpu_s_by_kind"].items():
            kinds[k] = kinds.get(k, 0) + v
    d = next(p for p in r["phases"] if p["phase"] == "detection")
    print(json.dumps({"run": str(run), "detection_phase_wall_s": round(d["end"] - d["start"], 1), "file_windows_wall_s": round(wall, 1),
                      "file_windows_cpu_s": round(tot, 1), "by_kind": {k: round(v, 1) for k, v in kinds.items()}}))
