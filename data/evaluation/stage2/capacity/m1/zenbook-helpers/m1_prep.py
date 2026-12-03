"""Site files and watch folders for M1: g1 (hostload3a footage, 16 cameras) and g2 (I1 footage, 8 hard links)."""
import json
import os
from pathlib import Path

L = Path(r"tracebrief\lab\m1")
g1 = json.loads(Path(r"tracebrief\lab\hostload3a\footage\g1\site.json").read_text(encoding="utf-8"))
src2 = Path(r"tracebrief\lab\i1\footage\g2\nvr-export")
watch2 = L / "g2-watch"
watch2.mkdir(parents=True, exist_ok=True)
cams = {}
for i in range(1, 9):
    name = f"CAM{i:02d}_20261104_220000.mp4"
    target = watch2 / name
    if not target.exists():
        os.link(src2 / f"CAM{(i - 1) % 2 + 1:02d}_20261104_220000.mp4", target)
    cams[f"CAM{i:02d}"] = {"name": f"Camera {i:02d}", "zone": "Synthetic"}
for k in (1, 2, 4, 6, 8):
    site = {**g1, "id": f"m1-g1-k{k}", "decode_workers": k}
    (L / f"site-g1-k{k}.json").write_text(json.dumps(site, indent=2), encoding="utf-8")
    site2 = {**g1, "id": f"m1-g2-k{k}", "name": "M1 g2 (8 cameras, keyframes 2 s)", "watch": str(watch2).replace("\\", "/"),
             "cameras": cams, "decode_workers": k}
    (L / f"site-g2-k{k}.json").write_text(json.dumps(site2, indent=2), encoding="utf-8")
print(sorted(p.name for p in L.glob("site-*.json")), sorted(p.name for p in watch2.iterdir()))
