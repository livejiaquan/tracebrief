"""Isolated overnight-scan runner: one NVR file through the scan sampler and the compact detector.

Input/output JSON give the same auditable process boundary as vision_worker.py; the request also
carries the sampling plan the scanner chose (mode, hardware decoder, decoder threads) and the
camera's ignore zones from the site file.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tracebrief import sampling, scan_detect, workers

request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
result = scan_detect.analyze_file(request["path"], request["settings"], request["plan"], ignore=request.get("ignore"))
result["implementation"] = {"scan_sha256": workers.sha256(scan_detect.__file__), "sampling_sha256": workers.sha256(sampling.__file__)}
Path(sys.argv[2]).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
