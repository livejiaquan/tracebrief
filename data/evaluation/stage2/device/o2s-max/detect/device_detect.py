"""TraceBrief's HailoDetector on the UGen300 over the pre-letterboxed v4-S test frames.

The frames are the exact uint8 arrays the ONNX and emulator runs used (hef-build/data/testframes).
For every frame it records HailoRT's own HAILO_NMS_BY_CLASS conversion (get_buffer) as normalized
per-class boxes, checks that TraceBrief's raw-buffer parser agrees with it, and keeps the
source-pixel detections returned by HailoDetector.detect. A batch-8 pass over the same frames
checks that the batched ring-buffer path returns the same detections in the same order.
Usage: python device_detect.py --hef HEF --out DIR [--confidence 0.05] [--sets stage1 kb_test loco_test]
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "src"))
import numpy as np  # noqa: E402
from tracebrief import hailo_backend as hb  # noqa: E402

FRAMES = Path("testframes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hef", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--confidence", type=float, default=0.05)
    ap.add_argument("--sets", nargs="+", default=["stage1", "kb_test", "loco_test"])
    ap.add_argument("--skip-batch", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    hailo = hb.hailort()
    report = {"hailort_version": hailo.__version__, "identity": hb.identify(hailo), "hef": str(a.hef), "hef_sha256": hb.sha256(a.hef),
              "confidence": a.confidence, "nms_iou": 0.45, "power_note": "Zenbook Thunderbolt 4 USB-C (3 A), AC", "sets": {}}
    vdevice = hb.shared_vdevice(hailo)
    try:
        for set_name in a.sets:
            tick = time.perf_counter()
            z = np.load(FRAMES / f"{set_name}.npz")
            frames, width, height = z["frames"], z["width"], z["height"]
            load_s = time.perf_counter() - tick
            items = [(frames[i], int(width[i]), int(height[i])) for i in range(len(frames))]
            detector = hb.HailoDetector(vdevice, a.hef, a.confidence, 0.45, batch_size=1)
            counts, rows, detections, parser_mismatch = [], [], [], 0
            tick = time.perf_counter()
            for item in items:
                detections.append(detector.detect(*item))
                raw, converted = detector.last_buffers()
                per_class = hb.parse_nms(converted)
                mine = hb.parse_nms(raw)
                if len(mine) != len(per_class) or any(not np.allclose(np.asarray(m, float).reshape(-1, 5), np.asarray(p, float).reshape(-1, 5), atol=1e-6)
                                                      for m, p in zip(mine, per_class)):
                    parser_mismatch += 1
                counts.append([len(b) for b in per_class])
                rows.extend(per_class[0] + per_class[1])
            batch1_s = time.perf_counter() - tick
            detector.close()
            entry = {"frames": len(items), "npz_load_s": round(load_s, 2), "batch1_s": round(batch1_s, 2),
                     "batch1_fps_incl_host": round(len(items) / batch1_s, 2), "raw_parser_mismatching_frames": parser_mismatch,
                     "boxes": int(np.sum(counts))}
            np.savez(a.out / f"{set_name}_device.npz", counts=np.asarray(counts, dtype=np.int32),
                     boxes=np.asarray(rows, dtype=np.float64).reshape(-1, 5))
            (a.out / f"{set_name}_device_detections.json").write_text(json.dumps(detections))
            if not a.skip_batch:
                detector = hb.HailoDetector(vdevice, a.hef, a.confidence, 0.45, batch_size=8)
                tick = time.perf_counter()
                batched = detector.detect_batch(items)
                entry["batch8_s"] = round(time.perf_counter() - tick, 2)
                entry["batch8_frames_per_submission"] = detector.group
                entry["batch8_fps_incl_host"] = round(len(items) / entry["batch8_s"], 2)
                entry["batch8_equals_batch1"] = batched == detections
                entry["batch8_differing_frames"] = sum(b != d for b, d in zip(batched, detections))
                detector.close()
            report["sets"][set_name] = entry
            print(set_name, json.dumps(entry), flush=True)
    finally:
        vdevice.release()
    (a.out / "device_run.json").write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
