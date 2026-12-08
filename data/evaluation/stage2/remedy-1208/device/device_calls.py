"""E1 scheduler priority and E2 shorter visual checks on one USB VDevice."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
from statistics import median
import sys
import threading
import time

from workflow import DEV, REPO, MANIFEST, make_output, write_json

BATCH = 8
SHORT_BATCHES_PER_CROP = 32
CROP_INDICES = (30, 60, 90, 120, 150, 180, 210, 240)
now = time.perf_counter


def inputs(repo, bench, cv2, image, hb, output):
    source = repo / "data" / "samples" / "warehouse-1.mp4"
    batches, crops, hashes = [], [], []
    for index in CROP_INDICES:
        frame = bench.source_frame(source, index)
        height, width = frame.shape[:2]
        batches.append((hb.letterbox(frame)[0], width, height))
        # Fixed central crop of each bundled frame, picked before device inference.
        rgb = cv2.cvtColor(frame[height // 8:7 * height // 8, width // 8:7 * width // 8], cv2.COLOR_BGR2RGB)
        crop = image.fromarray(rgb)
        crops.append(crop)
        hashes.append(hashlib.sha256(rgb.tobytes()).hexdigest())
    write_json(output / "inputs.json", {"sample_sha256": hb.sha256(source), "frame_indices": CROP_INDICES,
                                       "crop_rgb_sha256": hashes})
    return batches, crops


def one_check(check, crop):
    start = now()
    result = check(crop)
    return {"start": start, "end": now(), **result}


def key(reply):
    answer = reply.get("answer")
    return [answer["forklift"], answer["person"]] if answer else None


def overlap(det, frames, check, crops=None):
    batches, errors = [], []
    stop, ready = threading.Event(), threading.Event()

    def worker():
        try:
            while not stop.is_set():
                start = now()
                boxes = det.detect_batch(frames)
                batches.append([start, now(), sum(map(len, boxes))])
                ready.set()
        except Exception as exc:
            errors.append(repr(exc))
            ready.set()

    thread = threading.Thread(target=worker, daemon=True)
    start, cpu_start = now(), time.process_time()
    thread.start()
    verdicts = []
    try:
        if not ready.wait(15):
            raise RuntimeError("Detector did not complete its first batch within 15 s")
        if crops is None:
            stop.wait(5)
        else:
            verdicts = [one_check(check, crop) for crop in crops]
        end = now()
    finally:
        stop.set()
        thread.join(35)
    if thread.is_alive() or errors:
        raise RuntimeError(f"Detector worker did not finish cleanly: {errors}")
    cpu_seconds = time.process_time() - cpu_start
    measured = [(a, b) for a, b, _ in batches if b <= end]
    in_call_count = sum(v["start"] <= b < v["end"] for v in verdicts for _, b in measured)
    fully_contained = sum(v["start"] <= a <= b < v["end"] for v in verdicts for a, b in measured)
    active_seconds = sum(v["end"] - v["start"] for v in verdicts)
    return {
        "wall_s": end - start, "process_cpu_s": cpu_seconds, "batches": batches,
        "wall_fps": BATCH * len(measured) / (end - start),
        "vlm_call_seconds": active_seconds, "vlm_call_fps": BATCH * in_call_count / active_seconds if active_seconds else None,
        "fully_contained_frames": BATCH * fully_contained, "verdicts": verdicts,
        "batch_latency_p50_s": median(b - a for a, b in measured) if measured else None,
    }


def scheduler(det, vlm, frames, crops, output):
    control = det.configured
    methods = ("set_scheduler_priority", "set_scheduler_threshold", "set_scheduler_timeout")
    native = getattr(vlm.vlm, "generate")
    try:
        generation_signature = str(inspect.signature(native))
    except (TypeError, ValueError):
        generation_signature = None
    capabilities = {"detector_methods": {name: callable(getattr(control, name, None)) for name in methods},
                    "vlm_generate_signature": generation_signature,
                    "vlm_scheduler_attributes": [name for name in dir(vlm.vlm) if "schedul" in name.lower()]}
    write_json(output / "capabilities.json", capabilities)

    reference = [one_check(vlm.quick_check, crop) for crop in crops]
    idle = overlap(det, frames, vlm.quick_check)
    write_json(output / "controls.json", {"vlm_alone": reference, "detector_with_idle_vlm": idle})
    results = {}
    priority = (16, 31, 31, 16)
    for index, value in enumerate(priority, 1):
        if index > 1:
            try:
                control.set_scheduler_priority(value)
            except Exception as exc:
                write_json(output / "result.json", {"outcome": "priority unavailable or rejected", "error": repr(exc),
                                                    "completed_arms": list(results)})
                return 2
        arm = overlap(det, frames, vlm.quick_check, crops)
        results[index] = arm
        write_json(output / f"arm-{index}.json", {"priority": value, **arm})
    reference_keys = list(map(key, reference))
    quality = all(reference_keys) and all(list(map(key, row["verdicts"])) == reference_keys for row in results.values())
    latencies = [median(v["end"] - v["start"] for v in results[i]["verdicts"]) for i in results]
    default_latency = median([latencies[0], latencies[3]])
    pass_promoted = bool(quality and min(results[i]["vlm_call_fps"] for i in (2, 3)) >= 40
                         and max(latencies[1:3]) <= 1.25 * default_latency and idle["wall_fps"] >= 40)
    summary = {"outcome": "pass" if pass_promoted else "miss", "agrees_with_solo": bool(quality),
               "fps": {i: row["vlm_call_fps"] for i, row in results.items()},
               "arm_vlm_median_s": latencies, "idle_detector_fps": idle["wall_fps"]}
    write_json(output / "result.json", summary)
    return int(not pass_promoted)


def phased(det, vlm, frames, crops, output):
    rows = {}
    for label in ("long", "split", "short", "short", "split", "long"):
        arm = []
        started = now()
        completions = [started]

        def detect_batches(count):
            for _ in range(count):
                det.detect_batch(frames)
                completions.append(now())

        for index, crop in enumerate(crops):
            description = None
            if label == "split":
                verdict = one_check(lambda item: vlm.quick_check(item, keep_context=True), crop)
                detect_batches(SHORT_BATCHES_PER_CROP // 2)
                description = one_check(vlm.describe, crop)
                detect_batches(SHORT_BATCHES_PER_CROP // 2)
            else:
                verdict = one_check(vlm.check if label == "long" else vlm.quick_check, crop)
                detect_batches(SHORT_BATCHES_PER_CROP)
            arm.append({"index": index, "verdict": verdict, "description": description, "last_batch_end": completions[-1]})
        elapsed = completions[-1] - started
        gaps = [end - start for start, end in zip(completions, completions[1:])]
        row = {"kind": label, "seconds": elapsed, "effective_fps": (len(completions) - 1) * BATCH / elapsed,
               "max_completion_gap_s": max(gaps), "completion_times": completions, "cycles": arm}
        index = len(rows) + 1
        rows[index] = row
        write_json(output / f"arm-{index}.json", row)
    answers = {i: [key(c["verdict"]) for c in row["cycles"]] for i, row in rows.items()}
    reference_ok = all(answers[1]) and answers[1] == answers[6]
    long_gap = min(rows[i]["max_completion_gap_s"] for i in (1, 6))
    gap_limit = min(5, 0.5 * long_gap)

    def meets_targets(indices):
        return bool(reference_ok and all(answers[i] == answers[1] for i in indices)
                    and max(rows[i]["max_completion_gap_s"] for i in indices) <= gap_limit
                    and min(rows[i]["effective_fps"] for i in indices) >= 16.8)

    descriptions_ok = all(c["description"].get("description") and c["description"].get("context") == "follow-up"
                          for i in (2, 5) for c in rows[i]["cycles"])
    passed = meets_targets((2, 5)) and descriptions_ok
    write_json(output / "result.json", {"outcome": "pass" if passed else "miss",
                                       "short_only_pass": meets_targets((3, 4)),
                                       "pair_fields_match": {i: bool(reference_ok and a == answers[1]) for i, a in answers.items()},
                                       "follow_up_descriptions_valid": descriptions_ok,
                                       "gap_limit_s": gap_limit, "concurrent_detector_fps": 0,
                                       "arms": {i: {k: row[k] for k in ("kind", "seconds", "effective_fps", "max_completion_gap_s")}
                                                for i, row in rows.items()}})
    return int(not passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("scheduler", "short-calls"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = make_output(args.output)
    os.chdir(output)
    os.environ["TRACEBRIEF_DEVICE_GUARD"] = "on"
    os.environ.pop("TRACEBRIEF_HAILO_DETECTOR", None)
    sys.path.insert(0, str(REPO / "src"))
    import cv2
    from PIL import Image
    from tracebrief import device_guard, hailo_backend as hb
    sys.path.insert(0, str(REPO / "scripts" / "hailo"))
    import bench_ugen300 as bench

    def run():
        frames, crops = inputs(REPO, bench, cv2, Image, hb, output)
        hailo = hb.hailort()
        version = getattr(hailo, "__version__", None)
        if str(version) != "5.3.2":
            raise RuntimeError(f"Expected the installed 5.3.2 package, found {version!r}")
        models = hb.verify_manifest(MANIFEST, REPO, version)
        if (not models["detector"]["sha256"].startswith("14296717d80d")
                or not models["vlm"]["sha256"].startswith("7b2a8ee15269")):
            raise RuntimeError("The kit manifest did not resolve to the preregistered detector and VLM")
        write_json(output / "runtime.json", {"python": sys.executable, "hailort": version, "repo": str(REPO),
                                             "models": models, "batch_size": BATCH})
        device = hb.shared_vdevice(hailo)
        # Separate TraceBrief turn locks isolate the scheduler from product phase serialization.
        detector = hb.HailoDetector(device, models["detector"]["path"], confidence=0.40, batch_size=BATCH)
        vlm = hb.HailoVLM(device, models["vlm"]["path"])
        detector.detect_batch(frames)
        if args.experiment == "scheduler":
            return scheduler(detector, vlm, frames, crops, output)
        return phased(detector, vlm, frames, crops, output)

    return device_guard.run(run)


if __name__ == "__main__":
    sys.exit(main())
