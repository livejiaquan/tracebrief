"""Low-density variants of the M1 sites: one forklift ignore zone over the whole frame on every camera, so the
detector still runs on every sampled frame but no pair (and so no candidate or evidence image) is made."""
import json
from pathlib import Path

L = Path(r"tracebrief\lab\m1")
zone = [{"label": "M1 whole frame (no candidates)", "scope": "forklift", "image_size": [1920, 1080],
         "points": [[-0.5, -0.5], [1920.5, -0.5], [1920.5, 1080.5], [-0.5, 1080.5]]}]
for g in ("g1", "g2"):
    for k in (1, 2, 4, 6, 8):
        site = json.loads((L / f"site-{g}-k{k}.json").read_text(encoding="utf-8"))
        site["id"] = f"m1-{g}z-k{k}"
        for cam in site["cameras"].values():
            cam["ignore"] = zone
        (L / f"site-{g}z-k{k}.json").write_text(json.dumps(site, indent=2), encoding="utf-8")
print(sorted(p.name for p in L.glob("site-*z-*.json")))
