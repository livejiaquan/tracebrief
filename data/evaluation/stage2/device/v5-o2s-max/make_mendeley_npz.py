"""Letterbox the 285 Mendeley test frames with the app's compact_vision.preprocess (as extract_testframes.py does)
into mendeley_test.npz (frames, ratio, width, height) and mendeley_test.json (keys in manifest order)."""
import json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, "src")
from tracebrief import compact_vision as cv_app
LT = Path("detector-v5/label-test")  # the label kit beside the study; frames listed in its manifest.js
m = LT.joinpath("manifest.js").read_text(); man = json.loads(m[m.find("{"):m.rfind("}") + 1])
frames, ratios, ws, hs, meta = [], [], [], [], []
for f in man["frames"]:
    img = cv2.imread(str(LT / f["file"])); assert img is not None and img.shape[:2] == (f["h"], f["w"])
    t, r = cv_app.preprocess(img, 416)
    frames.append(t[0].transpose(1, 2, 0).astype(np.uint8)); ratios.append(r); ws.append(f["w"]); hs.append(f["h"]); meta.append({"key": f["id"]})
np.savez("mendeley_test.npz", frames=np.stack(frames), ratio=np.array(ratios), width=np.array(ws), height=np.array(hs))
Path("mendeley_test.json").write_text(json.dumps(meta))
print(len(frames))
