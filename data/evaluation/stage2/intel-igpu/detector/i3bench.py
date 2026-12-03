#!/usr/bin/env python3
"""TraceBrief detector (YOLOX-s v4, 416 input) on the Zenbook's Intel hardware: ONNX Runtime CPU and OpenVINO CPU/iGPU.

Subcommands (run with the i3-openvino venv on the Zenbook):
  prep     256 frames of warehouse-1 picked as scripts/hailo/bench_ugen300.py picks them, preprocessed with
           tracebrief.compact_vision.preprocess (BGR top-left letterbox to 416, fill 114); and 300 calibration
           frames from warehouse-2 and warehouse-3 (never from warehouse-1).
  quant    NNCF post-training INT8 quantization of the ONNX model on the calibration frames only.
  devices  OpenVINO device list and properties.
  run      one backend and mode in this process; writes runs/<backend>-<mode>.json with timing, process CPU time,
           system CPU load and the detections of the first pass.
  compare  output agreement against the ONNX Runtime reference and a summary table.

Timing covers inference plus tracebrief.compact_vision.decode (confidence 0.25, NMS IoU 0.45) on frames already
letterboxed, as the UGen300 figures cover HailoDetector with host NMS on frames already letterboxed.
"""
import argparse
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("TB_REPO", r"tracebrief\repo"))
sys.path.insert(0, str(REPO / "src"))
from tracebrief import compact_vision  # noqa: E402

MODEL = REPO / "weights" / "yolox-s-warehouse-v4.onnx"
INT8_XML = HERE / "models" / "yolox-s-warehouse-v4-int8.xml"
SIZE, CONF, NMS = 416, 0.25, 0.45
MIN_SECONDS = 20.0  # repeat the 256 frames until at least this long, for a steadier CPU reading


def video_frames(path, count):
    import cv2
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in range(count):
        index = i * total // count
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = cap.read()
        if ok:
            out.append((index, image))
    cap.release()
    return out


def cmd_prep(args):
    import numpy as np
    tensors, meta = [], []
    for index, image in video_frames(REPO / "data/samples/warehouse-1.mp4", 256):
        tensor, ratio = compact_vision.preprocess(image, SIZE)
        tensors.append(tensor[0]); meta.append((index, ratio, image.shape[1], image.shape[0]))
    np.savez(HERE / "frames.npz", x=np.stack(tensors), meta=np.array(meta, dtype=np.float64))
    calib = []
    for name in ("warehouse-2.mp4", "warehouse-3.mp4"):
        for _, image in video_frames(REPO / "data/samples" / name, 150):
            calib.append(compact_vision.preprocess(image, SIZE)[0][0])
    np.savez(HERE / "calib.npz", x=np.stack(calib))
    # one-off cost of the preprocessing itself, for the notes
    _, image = video_frames(REPO / "data/samples/warehouse-1.mp4", 1)[0]
    tick = time.perf_counter()
    for _ in range(200):
        compact_vision.preprocess(image, SIZE)
    print(json.dumps({"frames": len(tensors), "calibration_frames": len(calib),
                      "preprocess_ms": round(1000 * (time.perf_counter() - tick) / 200, 3)}))


def cmd_quant(args):
    import numpy as np
    import nncf
    import openvino as ov
    calib = np.load(HERE / "calib.npz")["x"]
    model = ov.convert_model(str(MODEL))
    tick = time.perf_counter()
    q = nncf.quantize(model, nncf.Dataset([c[None] for c in calib]), subset_size=len(calib))
    INT8_XML.parent.mkdir(exist_ok=True)
    ov.save_model(q, str(INT8_XML))
    print(json.dumps({"nncf": nncf.__version__, "openvino": ov.__version__, "calibration_frames": len(calib),
                      "quantize_s": round(time.perf_counter() - tick, 1), "xml": str(INT8_XML)}))


def cmd_devices(args):
    import openvino as ov
    core = ov.Core()
    info = {"openvino": ov.__version__, "available_devices": core.available_devices}
    for d in core.available_devices:
        props = {}
        for p in ("FULL_DEVICE_NAME", "OPTIMIZATION_CAPABILITIES", "GPU_EXECUTION_UNITS_COUNT", "DEVICE_ARCHITECTURE"):
            try:
                props[p] = str(core.get_property(d, p))
            except Exception:
                pass
        info[d] = props
    print(json.dumps(info, indent=1))


class Sampler(threading.Thread):
    """System-wide busy logical CPUs every 0.5 s (psutil)."""

    def __init__(self):
        super().__init__(daemon=True)
        import psutil
        self.psutil, self.values, self.stop = psutil, [], threading.Event()
        psutil.cpu_percent(percpu=True)

    def run(self):
        while not self.stop.is_set():
            self.values.append(sum(self.psutil.cpu_percent(interval=0.5, percpu=True)) / 100)


def make_runner(backend, batch):
    """Returns (infer(x) -> raw ndarray [n, anchors, 7], info dict, async_factory or None)."""
    import numpy as np
    info = {}
    if backend.startswith("ort"):
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = 4; o.inter_op_num_threads = 1  # scan_detect.OnnxDetector
        path = MODEL
        if batch > 1:
            path = HERE / "models" / f"yolox-s-warehouse-v4-b{batch}.onnx"
            if not path.exists():
                import onnx
                m = onnx.load(str(MODEL))
                for t in list(m.graph.input) + list(m.graph.output):
                    t.type.tensor_type.shape.dim[0].dim_value = batch
                path.parent.mkdir(exist_ok=True); onnx.save(m, str(path))
        tick = time.perf_counter()
        s = ort.InferenceSession(str(path), sess_options=o, providers=["CPUExecutionProvider"])
        info.update(load_s=round(time.perf_counter() - tick, 3), runtime=f"onnxruntime {ort.__version__}", threads=4)
        name = s.get_inputs()[0].name
        return (lambda x: s.run(None, {name: x})[0]), info, None
    import openvino as ov
    core = ov.Core()
    device = "GPU.0" if "gpu" in backend else "CPU"  # GPU.0 is the Iris Xe; GPU.1 is the discrete graphics adapter
    model = core.read_model(str(INT8_XML)) if "int8" in backend else core.read_model(str(MODEL))
    if batch > 1:
        model.reshape({model.inputs[0].any_name: [batch, 3, SIZE, SIZE]})
    cfg = {"PERFORMANCE_HINT": "THROUGHPUT" if batch == 0 else "LATENCY"}
    if "int8" not in backend:
        cfg["INFERENCE_PRECISION_HINT"] = "f16" if device.startswith("GPU") else "f32"
    if backend == "ov_cpu4":
        cfg["INFERENCE_NUM_THREADS"] = 4
    tick = time.perf_counter()
    compiled = core.compile_model(model, device, cfg)
    info.update(load_s=round(time.perf_counter() - tick, 3), runtime=f"openvino {ov.__version__}", device=device,
                config={k: str(v) for k, v in cfg.items()})
    for p in ("INFERENCE_PRECISION_HINT", "OPTIMAL_NUMBER_OF_INFER_REQUESTS", "INFERENCE_NUM_THREADS", "NUM_STREAMS"):
        try:
            info[p] = str(compiled.get_property(p))
        except Exception:
            pass
    if batch == 0:
        return None, info, compiled
    req = compiled.create_infer_request()
    return (lambda x: req.infer({0: x})[0].copy()), info, None


def decode(raw, m):
    return compact_vision.decode(raw, SIZE, float(m[1]), int(m[2]), int(m[3]), CONF, NMS)


def ms(values):
    values = sorted(values)
    return {"p50_ms": round(1000 * statistics.median(values), 3),
            "p95_ms": round(1000 * values[min(len(values) - 1, int(0.95 * len(values)))], 3), "samples": len(values)}


def cmd_run(args):
    import numpy as np
    import psutil
    data = np.load(HERE / "frames.npz"); X, meta = data["x"], data["meta"]
    n = len(X)
    batch = {"b1": 1, "b8": 8, "tput": 0}[args.mode]
    infer, info, compiled = make_runner(args.backend, batch)

    def one_pass(record):
        dets, lat, infer_s = [], [], 0.0
        if batch == 0:
            import openvino as ov
            outs = [None] * n
            q = ov.AsyncInferQueue(compiled)
            info["infer_requests"] = len(q)

            def done(r, i):
                outs[i] = r.get_output_tensor(0).data.copy()
            q.set_callback(done)
            for i in range(n):
                q.start_async({0: X[i:i + 1]}, i)
            q.wait_all()
            for i in range(n):
                dets.append(decode(outs[i], meta[i]))
            return dets, lat, None
        for start in range(0, n, batch):
            x = np.ascontiguousarray(X[start:start + batch])
            tick = time.perf_counter()
            raw = infer(x)
            t_inf = time.perf_counter()
            for j in range(len(x)):
                dets.append(decode(raw[j:j + 1], meta[start + j]))
            lat.append(time.perf_counter() - tick); infer_s += t_inf - tick
        return dets, lat, infer_s

    one_pass(False)  # warm-up (GPU kernels, caches)
    proc = psutil.Process()
    sampler = Sampler(); sampler.start()
    c0 = proc.cpu_times(); t_unix0 = time.time(); t0 = time.perf_counter()
    passes, lat_all, infer_total, first = 0, [], 0.0, None
    while True:
        dets, lat, infer_s = one_pass(True)
        passes += 1; lat_all += lat
        infer_total = None if infer_s is None else infer_total + infer_s
        first = first or dets
        if time.perf_counter() - t0 >= MIN_SECONDS:
            break
    wall = time.perf_counter() - t0; c1 = proc.cpu_times(); t_unix1 = time.time()
    sampler.stop.set(); sampler.join()
    cpu_s = (c1.user - c0.user) + (c1.system - c0.system)
    frames = passes * n
    out = {"backend": args.backend, "mode": args.mode, "batch": batch or "async-throughput", **info,
           "frames": frames, "passes": passes, "wall_s": round(wall, 3), "fps": round(frames / wall, 2),
           "infer_only_fps": round(frames / infer_total, 2) if infer_total else None,
           "latency_per_submission": ms(lat_all) if lat_all else None,
           "process_cpu_s": round(cpu_s, 3), "process_cpu_s_per_1000": round(1000 * cpu_s / frames, 2),
           "process_busy_cores": round(cpu_s / wall, 2),
           "system_busy_cores_mean": round(statistics.mean(sampler.values), 2) if sampler.values else None,
           "logical_cpus": psutil.cpu_count(), "t_unix": [t_unix0, t_unix1],
           "on_ac": bool(psutil.sensors_battery().power_plugged) if psutil.sensors_battery() else None,
           "detections_first_pass": sum(len(d) for d in first), "detections": first}
    (HERE / "runs").mkdir(exist_ok=True)
    (HERE / "runs" / f"{args.backend}-{args.mode}.json").write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k != "detections"}))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def agreement(ref, test):
    frames_same_count, ious, matched, ref_total, test_total = 0, [], 0, 0, 0
    for r, t in zip(ref, test):
        ref_total += len(r); test_total += len(t)
        frames_same_count += len(r) == len(t)
        used = set()
        for a in r:  # greedy best same-class match
            best, bj = 0.0, None
            for j, b in enumerate(t):
                if j in used or b["class_name"] != a["class_name"]:
                    continue
                v = iou(a["bbox_xyxy"], b["bbox_xyxy"])
                if v > best:
                    best, bj = v, j
            if bj is not None and best >= 0.5:
                used.add(bj); matched += 1; ious.append(best)
    return {"frames": len(ref), "frames_same_count": frames_same_count, "ref_boxes": ref_total, "test_boxes": test_total,
            "ref_boxes_matched_iou50": matched, "mean_iou_matched": round(statistics.mean(ious), 4) if ious else None}


def cmd_compare(args):
    runs = {p.stem: json.loads(p.read_text()) for p in sorted((HERE / "runs").glob("*.json"))}
    ref = runs["ort_cpu4-b1"]["detections"]
    rows = []
    for k, r in runs.items():
        a = agreement(ref, r["detections"])
        rows.append({"run": k, "fps": r["fps"], "infer_only_fps": r["infer_only_fps"],
                     "lat": r["latency_per_submission"], "wall_s_per_1000": round(1000 / r["fps"], 2),
                     "process_cpu_s_per_1000": r["process_cpu_s_per_1000"], "process_busy_cores": r["process_busy_cores"],
                     "system_busy_cores_mean": r["system_busy_cores_mean"], "t_unix": r["t_unix"],
                     "load_s": r.get("load_s"), "infer_requests": r.get("infer_requests"),
                     "precision": r.get("INFERENCE_PRECISION_HINT"), "streams": r.get("NUM_STREAMS"), "agreement": a})
    (HERE / "summary.json").write_text(json.dumps(rows, indent=1))
    for row in rows:
        a = row["agreement"]
        print(f"{row['run']:22s} fps {row['fps']:8.2f} cpu-s/1k {row['process_cpu_s_per_1000']:8.2f} "
              f"busy {row['process_busy_cores']:5.2f} sys {row['system_busy_cores_mean']} "
              f"same-count {a['frames_same_count']}/{a['frames']} boxes {a['test_boxes']}/{a['ref_boxes']} "
              f"matched {a['ref_boxes_matched_iou50']} mIoU {a['mean_iou_matched']} lat {row['lat']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep"); sub.add_parser("quant"); sub.add_parser("devices"); sub.add_parser("compare")
    r = sub.add_parser("run")
    r.add_argument("--backend", required=True,
                   choices=["ort_cpu4", "ov_cpu", "ov_cpu4", "ov_cpu_int8", "ov_gpu_fp16", "ov_gpu_int8"])
    r.add_argument("--mode", required=True, choices=["b1", "b8", "tput"])
    args = p.parse_args()
    {"prep": cmd_prep, "quant": cmd_quant, "devices": cmd_devices, "run": cmd_run, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
