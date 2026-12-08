"""Store the adaptation-side (A) frames of LOCO subset 3 as training frames (PREREG.md section 3).

Only A keys from meta/split.json are read; no H, buffer or Kinect image is opened. Labels are LOCO's
human GT boxes only: forklift -> class 1. Every other LOCO class stays unlabelled. LOCO has no person
class and no model labels are used, so persons are unlabelled. Frames are stored 640 px wide (JPEG q95),
as detector-v4/code/prep_real.py stores LOCO training frames; nothing is grey-filled.

Usage: prep_site.py --split meta/split.json --out data/site_A
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["TB_HOME"] + "/stage2/detector-v5/code")
import cv2  # noqa: E402
import splits  # noqa: E402

STORE_W = 640


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sp = json.loads(a.split.read_text())
    a_keys = set(sp["A"])
    ims = {r["key"]: r for r in splits.loco_images() if r["key"] in a_keys}
    assert len(ims) == len(a_keys)
    gt = splits.loco_gt()
    (a.out / "frames").mkdir(parents=True, exist_ok=True)
    rows = []
    for key in sorted(a_keys):
        r = ims[key]
        img = cv2.imread(r["path"])
        if img is None or img.shape[:2] != (r["height"], r["width"]):
            raise ValueError(r["path"])
        k = STORE_W / r["width"]
        img = cv2.resize(img, (STORE_W, int(round(r["height"] * k))), interpolation=cv2.INTER_AREA)
        boxes = [[v * k for v in b] + [1] for c, b in gt[key] if c == "forklift"]
        rel = f"frames/sub3_{r['image_id']}.jpg"
        cv2.imwrite(str(a.out / rel), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"key": key, "file_name": rel, "width": img.shape[1], "height": img.shape[0], "boxes": boxes,
                     "ignore": [], "site": r["subset"], "session": r["session"]})
    p = a.out / "site_A.json"
    p.write_text(json.dumps({"pool": "site_A", "images": rows}))
    print(json.dumps({"images": len(rows), "forklift_boxes": sum(len(r["boxes"]) for r in rows),
                      "json_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
