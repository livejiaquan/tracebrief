"""Export a recall-up checkpoint to the app's ONNX format, exactly as detector-v5/code/freeze_export.py does
(opset 11, input "images" 1x3x416x416, output "raw_predictions" 1x3549x7, decode_in_inference=False), check
PyTorch / ONNX Runtime parity (atol = rtol = 1e-3) on 2 adaptation-side frames, and write a settings file
with v5's non-model values (confidence 0.40, NMS 0.45) for the unchanged runners.

Usage: export_onnx.py --ckpt runs/B100_s1/final.pth --out runs/B100_s1/onnx
       export_onnx.py --ckpt <v5 best.pth> --out <dir> --compare-onnx <v5 frozen onnx>   (export-path self-test)
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

warnings.filterwarnings("ignore")
V5 = Path(os.environ["TB_HOME"]) / "stage2" / "detector-v5"
sys.path.insert(0, str(V5 / "code"))
import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
import train_v5 as tv  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
V5_SETTINGS = V5 / "freeze/v5/vision-compact-v5.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compare-onnx", type=Path)
    a = ap.parse_args()
    torch.set_num_threads(4)
    a.out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = tv.model("S")
    net.load_state_dict(ck["model"])
    net.eval()
    net.head.decode_in_inference = False
    target = a.out / "model.onnx"
    torch.onnx.export(net, torch.zeros(1, 3, 416, 416), str(target), opset_version=11, dynamo=False,
                      input_names=["images"], output_names=["raw_predictions"])
    graph = onnx.load(str(target))
    onnx.checker.check_model(graph)
    io = {"inputs": {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in graph.graph.input},
          "outputs": {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in graph.graph.output},
          "opset": [o.version for o in graph.opset_import]}
    assert io["inputs"] == {"images": [1, 3, 416, 416]} and io["outputs"] == {"raw_predictions": [1, 3549, 7]}, io
    o = ort.SessionOptions()
    o.intra_op_num_threads = 4
    o.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(target), sess_options=o, providers=["CPUExecutionProvider"])
    split = json.loads((BASE / "meta/split.json").read_text())
    site = json.loads((BASE / "data/site_A/site_A.json").read_text())["images"]
    by_key = {r["key"]: r for r in site}
    picks = [by_key[split["A"][0]], by_key[split["A"][-1]]]
    val = tv.ValFrames([{"path": str(BASE / "data/site_A" / r["file_name"]), "boxes": r["boxes"], "ignore": []} for r in picks])
    parity = []
    ref_sess = None
    if a.compare_onnx:
        ref_sess = ort.InferenceSession(str(a.compare_onnx), sess_options=o, providers=["CPUExecutionProvider"])
    for i in range(len(val)):
        image = val[i][0].unsqueeze(0)
        with torch.inference_mode():
            ref = net(image).numpy()
        got = sess.run(None, {"images": image.numpy()})[0]
        np.testing.assert_allclose(got, ref, rtol=1e-3, atol=1e-3)
        row = {"key": picks[i]["key"], "max_abs_error_vs_torch": float(np.abs(got - ref).max())}
        if ref_sess is not None:
            row["max_abs_error_vs_compare_onnx"] = float(np.abs(got - ref_sess.run(None, {"images": image.numpy()})[0]).max())
        parity.append(row)
    cfg = json.loads(V5_SETTINGS.read_text())
    cfg.update({"model_path": str(target.resolve()), "model_sha256": sha(target), "model_id": f"recall-up-{a.ckpt.parent.name}",
                "model_revision": sha(a.ckpt)})
    assert cfg["confidence"] == 0.4 and cfg["nms_iou"] == 0.45 and cfg["input_size"] == 416
    (a.out / "settings.json").write_text(json.dumps(cfg, indent=2))
    rep = {"ckpt": str(a.ckpt), "ckpt_sha256": sha(a.ckpt), "onnx_sha256": cfg["model_sha256"], "io": io, "parity": parity}
    (a.out / "export.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
