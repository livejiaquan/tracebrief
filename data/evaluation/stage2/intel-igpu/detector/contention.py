#!/usr/bin/env python3
"""Does iGPU detector inference slow the iGPU decode (and the other way round)?

For each clip: TraceBrief's d3d11va sampling command (from lab/i1/i1_decode.py) alone, then the same command while a
second process runs OpenVINO INT8 inference on the iGPU in batches of 8 (the fastest iGPU setting in runs/), flat out
or held to a frame rate; the inference rate is read during the decode and for up to 30 s after it. Writes contention.jsonl and prints a table.

    python contention.py               (driver)
    python contention.py paced 25        (inference held to 25 frames/s)
    python contention.py infer STOP OUT [FPS]   (inference loop, internal)
"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
I1 = Path(r"tracebrief\lab\i1")
CLIPS = [("g1_10min.mp4", "tb-d3d11va"), ("g2_10min.mp4", "d3d11va-select-first"),
         ("hevc_g1_10min.mp4", "tb-d3d11va"), ("hevc_g2_10min.mp4", "d3d11va-select-first")]


def infer(stop, out, pace_fps=0.0):
    import numpy as np
    import openvino as ov
    core = ov.Core()
    model = core.read_model(str(HERE / "models" / "yolox-s-warehouse-v4-int8.xml"))
    model.reshape({model.inputs[0].any_name: [8, 3, 416, 416]})
    req = core.compile_model(model, "GPU.0", {"PERFORMANCE_HINT": "LATENCY"}).create_infer_request()
    X = np.load(HERE / "frames.npz")["x"]
    stamps, i = [], 0
    req.infer({0: X[:8]})
    Path(out + ".ready").write_text("1")
    t_next = time.time()
    while not Path(stop).exists():
        if pace_fps:  # submit a batch of 8 every 8/pace_fps seconds, as a pipeline fed at that frame rate would
            t_next += 8 / pace_fps
            time.sleep(max(0.0, t_next - time.time()))
        s = (i * 8) % (len(X) - 8)
        req.infer({0: np.ascontiguousarray(X[s:s + 8])})
        stamps.append(time.time()); i += 1
    Path(out).write_text(json.dumps(stamps))


def fps_between(stamps, t0, t1):
    n = sum(1 for t in stamps if t0 <= t <= t1)
    return round(8 * n / (t1 - t0), 2)


def driver(pace_fps=0.0, clips=CLIPS):
    sys.path.insert(0, str(I1))
    import i1_decode
    from tracebrief import sampling
    py = sys.executable
    rows = []
    with (HERE / "contention.jsonl").open("a") as f:
        for clip_name, variant in clips:
            clip = str(I1 / "clips" / clip_name)
            info = sampling.probe(clip)
            plan = sampling.plan(info, sampling.keyframes(clip), 1.0, "auto")
            argv = i1_decode.variants(clip, info, plan)[variant]
            alone = i1_decode.run(argv)
            stop, out = HERE / "infer.stop", HERE / "infer.json"
            for p in (stop, out, Path(str(out) + ".ready")):
                p.unlink(missing_ok=True)
            proc = subprocess.Popen([py, __file__, "infer", str(stop), str(out), str(pace_fps)])
            while not Path(str(out) + ".ready").exists():
                time.sleep(0.2)
            time.sleep(3)
            both = i1_decode.run(argv)
            t_after = time.time(); time.sleep(max(10.0, min(30.0, both["wall_s"])))
            t_end = time.time()
            stop.write_text("1"); proc.wait()
            stamps = json.loads(out.read_text())
            row = {"clip": clip_name, "variant": variant, "infer_pace_fps": pace_fps or "unpaced", "frames_out": alone["frames_out"],
                   "decode_alone_wall_s": alone["wall_s"], "decode_alone_cpu_s": round(alone["utime_s"] + alone["stime_s"], 2),
                   "decode_with_infer_wall_s": both["wall_s"],
                   "decode_with_infer_cpu_s": round(both["utime_s"] + both["stime_s"], 2),
                   "infer_fps_during_decode": fps_between(stamps, both["start"], both["end"]),
                   "infer_fps_after_decode": fps_between(stamps, t_after, t_end),
                   "exit": [alone["exit"], both["exit"]], "frames_out_with_infer": both["frames_out"]}
            f.write(json.dumps(row) + "\n"); f.flush()
            print(json.dumps(row), flush=True)
            time.sleep(5)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "infer":
        infer(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 0.0)
    elif len(sys.argv) > 2 and sys.argv[1] == "paced":  # python contention.py paced FPS
        driver(float(sys.argv[2]))
    else:
        driver()
