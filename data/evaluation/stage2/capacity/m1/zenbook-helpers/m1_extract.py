"""Pull the candidates and per-file timing of one M1 scan out of its runtime folder (before the folder is removed).

    python m1_extract.py RUNTIME OUT.json
"""
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

rt, out = Path(sys.argv[1]), Path(sys.argv[2])
db = next(rt.glob("scan/*/queue.sqlite3"))
con = sqlite3.connect(db)
con.row_factory = sqlite3.Row
files = []
for row in con.execute("SELECT path, job_id, state, error, candidates, started_at, finished_at FROM files ORDER BY path"):
    entry = {k: row[k] for k in row.keys()}
    raw_path = rt / "jobs" / (row["job_id"] or "-") / "vision-output.json"
    if raw_path.is_file():
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        events = [{"start_s": e["start_s"], "end_s": e["end_s"], "peak_s": e["peak_s"],
                   "evidence": [[x["time_s"], x["pairs"]] for x in e["evidence"]]} for e in raw.get("events", [])]
        text = json.dumps(events, sort_keys=True)
        entry.update(events=len(events), events_sha256=hashlib.sha256(text.encode()).hexdigest(),
                     observations=raw.get("observations_count"), video_sha256=raw.get("video", {}).get("sha256"),
                     timing=raw.get("timing"), sampling={k: raw.get("sampling", {}).get(k) for k in ("mode", "hwaccel", "hwaccel_reason", "max_sample_gap_s")})
        obs = raw_path.parent / "vision" / "observations.ndjson.gz"
        if obs.is_file():
            entry["observations_gz_sha256"] = hashlib.sha256(gzip.decompress(obs.read_bytes())).hexdigest()  # content, not gzip headers
    files.append(entry)
out.write_text(json.dumps({"runtime": str(rt), "files": files}, indent=1), encoding="utf-8")
print(f"{len(files)} files, {sum(f.get('events', 0) for f in files)} candidates, states {sorted({f['state'] for f in files})}")
