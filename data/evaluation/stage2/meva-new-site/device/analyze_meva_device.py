"""Zenbook side, after run_meva_device.cmd: per-file timing, the morning list with visual-check verdicts, end-to-end rate.
usage: analyze_meva_device.py RUNTIME_DIR LOG_FILE OUT_JSON"""
import json, os, re, sys
from pathlib import Path
runtime, log, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
os.environ["TRACEBRIEF_RUNTIME"] = str(runtime)
TB_HOME = Path(os.environ["TB_HOME"])  # the folder holding the release checkout and lab\meva
sys.path.insert(0, str(TB_HOME / "rel1204" / "src"))
from tracebrief import scan, site_config, server  # noqa: E402
site = site_config.load(str(TB_HOME / "lab" / "meva" / "site-meva.json"))
s = scan.Scanner(site, server.RUNTIME)
text = log.read_text(encoding="utf-8", errors="replace")
t0 = float(re.search(r"SCAN_START ([\d.]+)", text).group(1)); t1 = float(re.search(r"SCAN_END ([\d.]+)", text).group(1))
rc = re.search(r"SCAN_RC (\d+)", text)
files = [{k: r[k] for k in ("path", "camera", "state", "duration", "processing_s", "candidates", "error", "night")} for r in s.rows()]
lists = {}
for n in s.nights():
    got = s.candidates(night=n["night"], sort="severity")
    lists[n["night"]] = {"summary": got.get("summary"), "items": [{k: it.get(k) for k in ("camera", "time", "file", "verdict", "description", "detector_confidence", "job", "event")} for it in got.get("items", got.get("candidates", []))]}
st = s.status()
footage = sum(f["duration"] or 0 for f in files if f["state"] == "done")
res = {"wall_s": round(t1 - t0, 1), "scan_rc": int(rc.group(1)) if rc else None, "files": len(files),
       "done": sum(f["state"] == "done" for f in files), "failed": [f for f in files if f["state"] == "failed"],
       "footage_s": round(footage, 1), "camera_hours_per_wall_hour": round(footage / (t1 - t0), 2) if t1 > t0 else None,
       "candidates": sum(f["candidates"] or 0 for f in files), "status_scanned": st.get("scanned"), "session": st.get("session"),
       "backend": st.get("backend"), "per_file": files, "lists": lists}
out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps({k: res[k] for k in ("wall_s", "scan_rc", "files", "done", "footage_s", "camera_hours_per_wall_hour", "candidates")}))
