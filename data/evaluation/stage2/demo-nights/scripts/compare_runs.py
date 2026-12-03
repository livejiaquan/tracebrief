"""Compare demo-night runs: per-file candidate counts, per-record events and rankings, verdicts, verification.
Usage: python3 compare_runs.py REF_OUT_DIR RUN_OUT_DIR [RUN_OUT_DIR ...]  (each an out/ folder of night_events)"""
import json, sys
from pathlib import Path


def fingerprint(d):
    d = Path(d)
    files = json.loads((d / "night-files.json").read_text(encoding="utf-8"))
    summ = json.loads((d / "night-summary.json").read_text(encoding="utf-8"))
    ver = json.loads((d / "verify.json").read_text(encoding="utf-8"))
    per_file = sorted((f["path"], f["candidates"], f["state"]) for f in files)
    per_rec = sorted((r["source"], r["counts"]["candidates"], r["counts"]["events"],
                      tuple((k["id"], k["severity"], k["forklift_moving"]) for k in r.get("rankings", []))) for r in ver["records"])
    return {"per_file": per_file, "per_record": per_rec, "verdicts": summ.get("verdicts")}, ver["totals"], summ


ref, _, _ = fingerprint(sys.argv[1])
for d in sys.argv[2:]:
    fp, tot, summ = fingerprint(d)
    diff = [k for k in fp if fp[k] != ref[k]]
    print(f"{d}: candidates {summ['candidates']} events {tot['events']} verified {tot['verified_ok']}/{tot['records']} "
          f"layer_problems {tot['layer_problems']} wall_s {summ['wall_s']} same_as_ref {not diff}{'' if not diff else ' DIFF ' + ','.join(diff)}")
