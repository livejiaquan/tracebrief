"""Run the frozen MEVA test with TraceBrief's overnight CPU detection stage.

Local install paths are read from the environment variables named below; the run recorded in results.json used the
same code with this machine's paths. Videos come from the MEVA dataset (Kitware Inc. and IARPA, CC BY 4.0).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
from collections import Counter
from pathlib import Path
import sys
import tempfile
import time

RUN = Path(__file__).resolve().parent
APP = Path(os.environ.get("TRACEBRIEF_ROOT", Path(__file__).resolve().parents[4]))  # the repository root
MANIFEST = Path(os.environ.get("MEVA_MANIFEST", RUN / "MANIFEST.json"))  # clip list with local video paths (clips.json lists the clips)
CPU_PACKAGES = Path(os.environ.get("TRACEBRIEF_VISION_PACKAGES", ""))  # site-packages with onnxruntime, numpy and opencv
PROTOCOL_SHA256 = "32a6729d4a454f0d20fc7708ffd20345f856fd8ec419b079fb43ed605a5ad4f6"
PROFILES = {"v5": ("fast", 0.40), "v4-S": ("fast-v4", 0.25)}
CAMERA_MINUTES = 5
SAMPLE_FPS = 1.0
TILE_W, TILE_H = 384, 240
COLUMNS, ROWS = 5, 6
PRIMARY = RUN / "runtime" / "primary"

sys.dont_write_bytecode = True
os.environ.update(
    TRACEBRIEF_BACKEND="cpu", TRACEBRIEF_RUNTIME=str(RUN / "runtime"),
    TRACEBRIEF_FFMPEG="/usr/bin/ffmpeg", TRACEBRIEF_FFPROBE="/usr/bin/ffprobe",
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
    OPENCV_OPENCL_RUNTIME="disabled",
)
# The requested 3.10 interpreter has no ORT. The local 3.10 package stack
# includes ORT and its compatible NumPy/OpenCV, and is used read-only.
sys.path.insert(1, str(CPU_PACKAGES))

import cv2
import numpy as np
import onnxruntime
from tracebrief import look, look_fast, sampling, scan, scan_detect, server, site_config, workers


def write_json(path, value):
    server.write_json(path, value)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def video_path(clip):
    path = (MANIFEST.parent / clip["video"]).resolve()
    if not path.is_relative_to(MANIFEST.parent / "video") or path.suffix.lower() != ".avi":
        raise ValueError(f"Unexpected video path for {clip['clip_id']}")
    if path.stat().st_size != clip["size_bytes"]:
        raise ValueError(f"Manifest size mismatch for {path.name}")
    return path


def make_tile(image, box, clip, box_id, time_s, confidence):
    """One exact sampled frame crop with context and an outline of the box."""
    x1, y1, x2, y2 = box
    pad_x, pad_y = max(36, (x2 - x1) * 0.60), max(26, (y2 - y1) * 0.60)
    left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    right = min(image.shape[1], int(np.ceil(x2 + pad_x)))
    bottom = min(image.shape[0], int(np.ceil(y2 + pad_y)))
    crop = image[top:bottom, left:right]
    scale = min((TILE_W - 10) / crop.shape[1], (TILE_H - 48) / crop.shape[0])
    resized = cv2.resize(crop, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    tile = np.full((TILE_H, TILE_W, 3), 25, dtype=np.uint8)
    x, y = (TILE_W - resized.shape[1]) // 2, 42 + (TILE_H - 42 - resized.shape[0]) // 2
    tile[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    corner1 = (x + round((x1 - left) * scale), y + round((y1 - top) * scale))
    corner2 = (x + round((x2 - left) * scale), y + round((y2 - top) * scale))
    cv2.rectangle(tile, corner1, corner2, (40, 235, 255), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(tile, f"{box_id}   {time_s:.3f}s   conf {confidence:.4f}",
                (5, 16), font, 0.46, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(tile, clip["clip_id"], (5, 33), font, 0.42, (205, 205, 205), 1, cv2.LINE_AA)
    return tile


def save_png(path, image):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(f"Could not write {path}")


class ContactSheets:
    def __init__(self):
        self.index = []
        self.tiles = []
        self.files = []

    def add(self, record, tile):
        if tile is None or tile.shape != (TILE_H, TILE_W, 3):
            raise ValueError(f"Invalid crop tile for {record['id']}")
        name = f"forklift_contact_{len(self.files) + 1:03d}.png"
        self.index.append({**record, "sheet": name})
        self.tiles.append(tile)
        if len(self.tiles) == COLUMNS * ROWS:
            self.flush()

    def flush(self):
        if not self.tiles:
            return
        count = len(self.tiles)
        sheet = np.full((((count + COLUMNS - 1) // COLUMNS) * TILE_H, COLUMNS * TILE_W, 3), 25, dtype=np.uint8)
        for slot, tile in enumerate(self.tiles):
            row, col = divmod(slot, COLUMNS)
            y, x = row * TILE_H, col * TILE_W
            sheet[y:y + TILE_H, x:x + TILE_W] = tile
        name = f"forklift_contact_{len(self.files) + 1:03d}.png"
        save_png(RUN / name, sheet)
        self.files.append(name)
        self.tiles.clear()

    def finish(self):
        self.flush()
        if not self.files:
            blank = np.full((96, 620, 3), 25, dtype=np.uint8)
            cv2.putText(blank, "No forklift detections at the frozen confidences",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (245, 245, 245), 1, cv2.LINE_AA)
            name = "forklift_contact_001.png"
            save_png(RUN / name, blank)
            self.files.append(name)


class ReviewedDetector(scan_detect.OnnxDetector):
    """Run the app detector unchanged and retain exact input crops for review."""

    def __init__(self, settings, clip, model, tiles, sample_clock):
        super().__init__(settings)
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("Expected only CPUExecutionProvider")
        self.clip, self.model, self.tiles = clip, model, tiles
        self.sample_clock = sample_clock
        self.frame_index = 0
        self.box_index = []

    def __call__(self, images):
        detections = super().__call__(images)
        for image, boxes in zip(images, detections):
            frame_index = self.frame_index
            for box_number, box in enumerate(boxes, 1):
                if box["class_name"] == "forklift":
                    camera, seconds = self.clip["camera_id"], self.sample_clock[frame_index]
                    box_id = f"{self.model}-{camera}-{frame_index:03d}-{box_number}"
                    tile = make_tile(image, box["bbox_xyxy"], self.clip, box_id, seconds, box["confidence"])
                    save_png(self.tiles / f"{box_id}.png", tile)
                    self.box_index.append({
                        "id": box_id, "model": self.model, "clip": self.clip["clip_id"], "camera": camera,
                        "frame_index": frame_index, "time_s": seconds, "conf": box["confidence"],
                        "xyxy": box["bbox_xyxy"],
                    })
            self.frame_index += 1
        return detections


def measures(counts, minutes):
    return {name: {"count": value, "per_camera_hour": value * 60 / minutes}
            for name, value in counts.items()}


def run_clip(path, clip, model, settings, plan, directory, tiles, output):
    # Pair the actual frame timestamp with the image handed to the app's ONNX wrapper.
    # This local subclass passes the same frames, time, and statistics back into analyze_file.
    sample_clock = []
    app_sampler = sampling.Sampler

    class TimestampedSampler(app_sampler):
        def __iter__(self):
            for frame in super().__iter__():
                sample_clock.append(round(frame["time"], 3))
                yield frame

    detector = ReviewedDetector({**settings, "output_dir": str(directory)}, clip, model, tiles, sample_clock)
    sampling.Sampler = TimestampedSampler
    try:
        raw = scan_detect.analyze_file(path, settings, plan, detector=detector, ignore=None)
    finally:
        sampling.Sampler = app_sampler
    if raw["video"]["sha256"] != clip["sha256"]:
        raise ValueError(f"Manifest digest mismatch for {clip['clip_id']}")
    if not scan_detect.verified_candidates(raw, "events"):
        raise ValueError(f"Candidate digest mismatch for {clip['clip_id']}")
    if raw["sampling"]["resumed_at_s"] or raw["sampling"]["hwaccel"] is not None:
        raise ValueError(f"Expected fresh software sampling for {clip['clip_id']}")
    if len(sample_clock) != raw["observations_count"] or len(sample_clock) != detector.frame_index:
        raise ValueError(f"Detector and sampler frame counts disagree for {clip['clip_id']}")

    counts = Counter(P1=0, P2=0, P3=len(raw["events"]))
    frame_grid = []
    with gzip.open(directory / raw["observations_file"], "rt", encoding="utf-8") as observations:
        for index, line in enumerate(observations):
            row = json.loads(line)
            if row["frame_index"] != index or row["time_s"] != sample_clock[index]:
                raise ValueError(f"Observation index/time mismatch for {clip['clip_id']}")
            frame_grid.append([row["frame_index"], row["pts"], row["time_s"]])
            boxes = [{"class": d["class_name"], "conf": d["confidence"], "xyxy": d["bbox_xyxy"]}
                     for d in row["detections"]]
            forklift_count = sum(box["class"] == "forklift" for box in boxes)
            counts["P1"] += forklift_count
            counts["P2"] += int(forklift_count > 0)
            record = {"clip": clip["clip_id"], "camera": clip["camera_id"],
                      "frame_index": index, "time_s": row["time_s"], "pts": row["pts"], "boxes": boxes}
            output.write(json.dumps(record, separators=(",", ":")) + "\n")
    if len(frame_grid) != len(sample_clock):
        raise ValueError(f"Missing saved observations for {clip['clip_id']}")
    evidence = {
        "clip": clip["clip_id"], "camera": clip["camera_id"], "site": clip["site"],
        "camera_minutes": CAMERA_MINUTES, "video": raw["video"], "sampling": raw["sampling"],
        "timing": raw["timing"], "warnings": raw["warnings"],
        "raw_detections": dict(counts), "metrics": measures(counts, CAMERA_MINUTES),
    }
    if len(detector.box_index) != counts["P1"]:
        raise ValueError(f"Contact tile count does not match forklift detections for {clip['clip_id']}")
    return {
        "camera": evidence, "frame_grid": frame_grid, "events": raw["events"],
        "model": raw["model"], "settings": raw["settings"], "boxes": detector.box_index,
    }


def registered_clips():
    if workers.sha256(RUN / "PREREG.md") != PROTOCOL_SHA256:
        raise ValueError("PREREG.md does not match the frozen local copy")
    clips = {clip["camera_id"]: clip for clip in read_json(MANIFEST)["clips"]}
    if len(clips) != 12:
        raise ValueError("Expected all 12 pre-registered cameras, once each")
    return clips


def profile_settings(model):
    profile_id, confidence = PROFILES[model]
    site = {**site_config.DEFAULTS, "sample_fps": SAMPLE_FPS, "hwaccel": "off", "search_profile": profile_id}
    profile, settings = scan.scan_profile(site)
    if settings["confidence"] != confidence or settings["sample_fps"] != SAMPLE_FPS:
        raise ValueError(f"Profile {profile_id} differs from the protocol")
    return profile, settings, site


def run_batch(model, cameras):
    clips = registered_clips()
    if unknown := set(cameras) - set(clips):
        raise ValueError(f"Unregistered cameras: {sorted(unknown)}")
    _, settings, site = profile_settings(model)
    cv2.ocl.setUseOpenCL(False)
    folder = PRIMARY / model
    folder.mkdir(parents=True, exist_ok=True)
    for camera in cameras:
        clip = clips[camera]
        saved = folder / f"{camera}.json"
        if saved.is_file():
            print(f"{model} {camera} already measured", flush=True)
            continue
        started = time.time()
        path = video_path(clip)
        info = sampling.probe(path)
        if (info["width"], info["height"]) != (clip["width"], clip["height"]):
            raise ValueError(f"Manifest frame dimensions differ for {clip['clip_id']}")
        plan = {**sampling.plan(info, sampling.keyframes(path), SAMPLE_FPS, site["decode"]),
                "info": info, "threads": site["decode_threads"]}
        plan["hwaccel"], plan["hwaccel_reason"] = sampling.choose_decoder(path, info, plan, site["hwaccel"])
        work = Path(tempfile.mkdtemp(prefix=f"{camera}-", dir=folder))
        tiles = work / "tiles"
        tiles.mkdir()
        print(f"{model} {camera} started ({plan['mode']})", flush=True)
        observations = work / "per_frame.jsonl"
        with observations.open("w", encoding="utf-8") as output:
            record = run_clip(path, clip, model, settings, plan, work / "vision", tiles, output)
        record.update(observations=str(observations), tiles=str(tiles), started=started, finished=time.time())
        write_json(saved, record)
        result = record["camera"]
        print(f"{model} {camera} finished {result['raw_detections']} "
              f"({len(record['frame_grid'])} frames, {result['timing']['wall_s']:.1f}s)", flush=True)


def collect_primary():
    tick = time.monotonic()
    clips = registered_clips()
    # Load and validate the complete run before writing any aggregate output.
    records = {model: {camera: read_json(PRIMARY / model / f"{camera}.json") for camera in clips}
               for model in PROFILES}
    for camera, clip in clips.items():
        grids = [per_model[camera]["frame_grid"] for per_model in records.values()]
        if grids[0] != grids[1]:
            raise ValueError(f"The models did not sample the same frames for {camera}")
        for per_model in records.values():
            if per_model[camera]["camera"]["video"]["sha256"] != clip["sha256"]:
                raise ValueError(f"Unverified footage for {camera}")

    sheets = ContactSheets()
    models, starts, finishes = {}, [], []
    total_minutes = CAMERA_MINUTES * len(clips)
    for model, per_camera in records.items():
        profile, settings, _ = profile_settings(model)
        cameras, candidates, totals = {}, [], Counter()
        stage = PRIMARY / f"per_frame_{model}.jsonl"
        with stage.open("w", encoding="utf-8") as output:
            for camera, clip in clips.items():
                record = per_camera[camera]
                result = cameras[camera] = record["camera"]
                if (record["model"]["sha256"] != settings["model_sha256"]
                        or any(record["settings"][key] != val for key, val in settings.items())):
                    raise ValueError(f"Frozen settings mismatch for {model} {camera}")
                totals.update(result["raw_detections"])
                candidates.append({"clip": clip["clip_id"], "camera": camera, "events": record["events"]})
                with Path(record["observations"]).open(encoding="utf-8") as observations:
                    output.writelines(observations)
                for box in record["boxes"]:
                    tile = cv2.imread(str(Path(record["tiles"]) / f"{box['id']}.png"))
                    sheets.add(box, tile)
        stage.replace(RUN / stage.name)
        write_json(RUN / f"candidates_{model}.json", candidates)
        model_started = min(record["started"] for record in per_camera.values())
        model_finished = max(record["finished"] for record in per_camera.values())
        starts.append(model_started)
        finishes.append(model_finished)
        first = next(iter(per_camera.values()))
        models[model] = {
            "profile": profile, "model": first["model"], "settings": first["settings"], "cameras": cameras,
            "totals": {"camera_minutes": total_minutes, "raw_detections": dict(totals),
                       "metrics": measures(totals, total_minutes)},
            "wall_seconds": round(model_finished - model_started, 3),
            "sum_clip_detection_seconds": round(sum(row["timing"]["wall_s"] for row in cameras.values()), 3),
        }
    sheets.finish()
    box_index = PRIMARY / "box_index.json"
    write_json(box_index, sheets.index)
    aggregate_seconds = time.monotonic() - tick
    result = {
        "protocol_sha256": PROTOCOL_SHA256, "manifest_sha256": workers.sha256(MANIFEST),
        "camera_minutes": total_minutes, "denominator": "pre-registered five camera-minutes per clip",
        "sample_fps": SAMPLE_FPS, "hardware_acceleration": False, "ignore_zones": False,
        "runtime": {"python": sys.executable, "python_version": sys.version.split()[0],
                    "onnxruntime": onnxruntime.__version__, "numpy": np.__version__, "opencv": cv2.__version__,
                    "cpu_package_source": str(CPU_PACKAGES)},
        "app_implementation_sha256": {module.__name__: workers.sha256(module.__file__)
                                      for module in (scan, scan_detect, sampling, scan_detect.compact_vision)},
        "models": models, "contact_sheets": sheets.files, "forklift_box_index": str(box_index),
        "visual_review": {"status": "pending"},
        "secondary": {"status": "pending", "combined_candidate_limit": 200},
        "primary_wall_seconds": round(max(finishes) - min(starts) + aggregate_seconds, 3),
        "aggregation_wall_seconds": round(aggregate_seconds, 3),
    }
    write_json(RUN / "results.json", result)
    print(f"Primary run complete in {result['primary_wall_seconds']:.1f}s", flush=True)


def run_primary():
    for model in PROFILES:
        run_batch(model, list(registered_clips()))
    collect_primary()


def run_secondary():
    result = read_json(RUN / "results.json")
    combined = sum(m["totals"]["raw_detections"]["P3"] for m in result["models"].values())
    v5_count = result["models"]["v5"]["totals"]["raw_detections"]["P3"]
    secondary = {
        "combined_candidates": combined, "combined_candidate_limit": 200, "v5_candidates": v5_count,
        "prompt_version": look_fast.PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(look_fast.PROMPT.encode()).hexdigest(),
    }
    result["secondary"] = secondary
    weights = Path(os.environ.get("TRACEBRIEF_GGUF_DIR", APP / "models"))  # Qwen2-VL-2B GGUF and projector
    gguf = weights / "Qwen2-VL-2B-Instruct-Q4_K_M.gguf"
    projector = weights / "mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf"
    if combined > secondary["combined_candidate_limit"]:
        secondary.update(status="skipped", reason="Combined P3 exceeds 200 candidates.")
    elif not v5_count:
        secondary.update(status="no_v5_candidates", checked=0, forklift_no=0, forklift_yes=0, unreadable=0)
    elif not (gguf.is_file() and projector.is_file()):
        secondary.update(status="skipped", reason="The local GGUF weights or projector are missing.")
    else:
        check_candidates(secondary, gguf, projector)
    write_json(RUN / "results.json", result)
    print(f"Secondary: {secondary}", flush=True)


def check_candidates(secondary, gguf, projector):
    """Use TraceBrief's CPU worker and scan crops with the shipped fast prompt."""
    tick = time.monotonic()
    cpu_look_packages = Path(os.environ.get("TRACEBRIEF_LLM_PACKAGES", ""))  # site-packages with llama-cpp-python
    sys.path.append(str(cpu_look_packages))
    spec = importlib.util.spec_from_file_location("tracebrief_cpu_look_worker", APP / "scripts/look_worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    # The shipped CPU worker defaults to look-v2. Use the unmodified shipped
    # look-v2-fast text, parser, and token cap with the same CPU worker.
    worker.PROMPT = look_fast.PROMPT
    worker.PROMPT_VERSION = look_fast.PROMPT_VERSION
    worker.parse = look_fast.parse
    worker.MAX_TOKENS = look_fast.VERDICT_TOKENS
    threads = min(8, os.cpu_count() or 4)
    args = worker.parse_args(["--model", str(gguf), "--projector", str(projector), "--threads", str(threads)])
    state, metadata = worker.load(args)
    print("Secondary: loaded Qwen2-VL-2B on CPU", flush=True)
    items = []
    saved_checks = RUN / "runtime" / "secondary-checkpoints"
    saved_checks.mkdir(exist_ok=True)
    clip_sizes = {clip["clip_id"]: (clip["width"], clip["height"]) for clip in registered_clips().values()}
    for clip in read_json(RUN / "candidates_v5.json"):
        for event in clip["events"]:
            frame, pair = look.key_pair({"vision_record": event})
            expected = look.crop_region([pair["person_bbox"], pair["forklift_bbox"]], *clip_sizes[clip["clip"]])
            if frame.get("look_crop") is None or frame["look_crop"]["region"] != expected:
                raise ValueError(f"Unexpected or missing overnight crop for {clip['clip']} {event['id']}")
            crop = Path(frame["look_crop"]["path"]).resolve()
            if not crop.is_relative_to(RUN / "runtime"):
                raise ValueError(f"Unexpected crop path for {event['id']}")
            identity = {"clip": clip["clip"], "time_s": frame["time_s"], "crop": str(crop),
                        "crop_sha256": workers.sha256(crop)}
            provenance = {**identity, "prompt_sha256": secondary["prompt_sha256"],
                          "model_sha256": metadata["model_sha256"], "projector_sha256": metadata["projector_sha256"],
                          "max_tokens": worker.MAX_TOKENS, "seed": worker.SEED, "threads": threads}
            saved = saved_checks / f"{clip['camera']}-{event['id']}.json"
            previous = read_json(saved) if saved.is_file() else {}
            if previous.get("provenance") == provenance:
                verdict = previous["verdict"]
            else:
                verdict = worker.check(state["llm"], {"id": event["id"], "image": str(crop)})
                write_json(saved, {"provenance": provenance, "verdict": verdict})
            items.append({**identity, **verdict})
            print(f"Secondary {len(items)}/{secondary['v5_candidates']}: {verdict}", flush=True)
    if len(items) != secondary["v5_candidates"]:
        raise ValueError("Secondary audit does not cover every v5 candidate")
    write_json(RUN / "runtime" / "secondary_v5.json", items)
    secondary.update(
        status="run", checked=len(items),
        forklift_no=sum(item.get("answer", {}).get("forklift") == "no" for item in items),
        forklift_yes=sum(item.get("answer", {}).get("forklift") == "yes" for item in items),
        unreadable=sum("answer" not in item for item in items),
        worker="TraceBrief scripts/look_worker.py with shipped look-v2-fast prompt, parser and token limit",
        max_tokens=worker.MAX_TOKENS, seed=worker.SEED, temperature=0.0, threads=threads,
        weights=metadata, results_file="runtime/secondary_v5.json",
        wall_seconds=round(time.monotonic() - tick, 3),
        sum_crop_inference_seconds=round(sum(item["seconds"] for item in items), 3),
    )


def report(labels_path):
    """Join the recorded human review to every threshold-passing forklift box."""
    results = read_json(RUN / "results.json")
    box_index = read_json(Path(results["forklift_box_index"]))
    labels = read_json(labels_path)
    by_sheet = {name: [] for name in results["contact_sheets"]}
    for box in box_index:
        by_sheet[box["sheet"]].append(box)
    assert set(labels) == set(by_sheet)
    for name, boxes in by_sheet.items():
        assigned = {}
        for spec, object_name in labels[name]:
            positions = []
            if spec == "*":
                positions = list(range(1, len(boxes) + 1))
            else:
                for span in spec.split(","):
                    first, _, last = span.partition("-")
                    positions.extend(range(int(first), int(last or first) + 1))
            for position in positions:
                if position in assigned or not 1 <= position <= len(boxes):
                    raise ValueError(f"Duplicate or out-of-range review label on {name} tile {position}")
                assigned[position] = object_name
        if set(assigned) != set(range(1, len(boxes) + 1)):
            raise ValueError(f"Incomplete visual review on {name}")
        for position, box in enumerate(boxes, 1):
            label = assigned[position]
            box.update(object=label.removeprefix("TRUE: "), industrial_truck=label.startswith("TRUE: "))

    categories = Counter(box["object"] for box in box_index if not box["industrial_truck"])
    true_count = sum(box["industrial_truck"] for box in box_index)
    results["visual_review"] = {
        "status": "complete", "reviewed_boxes": len(box_index), "industrial_truck_boxes": true_count,
        "false_box_objects": dict(categories), "boxes": box_index,
    }
    lines = [
        "# MEVA negative test", "",
        "Both ONNX models processed the same frames from all 12 original clips at 1 fps on the CPU. "
        "The detector thresholds were 0.40 for v5 and 0.25 for v4-S. TraceBrief used its overnight "
        "proximity rule and candidate grouping with no ignore zones.", "",
        "P1 counts false forklift boxes. P2 counts frames with at least one false forklift box. "
        "P3 counts close-call candidates from the detection stage. Each cell gives the count "
        "and the rate per camera-hour in parentheses. The protocol assigns five camera-minutes per clip.", "",
        "| Camera | Site | Camera-min | Samples per model | v5 P1 | v5 P2 | v5 P3 | v4-S P1 | v4-S P2 | v4-S P3 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def metric_cells(measured):
        return [f'{v["count"]} ({v["per_camera_hour"]:g})' for v in measured.values()]

    totals, samples = [], 0
    for model, model_result in results["models"].items():
        model_boxes = [box for box in box_index if box["model"] == model]
        counts = Counter(P1=0, P2=0, P3=0)
        for camera, row in model_result["cameras"].items():
            detected = [box for box in model_boxes if box["camera"] == camera]
            false = [box for box in detected if not box["industrial_truck"]]
            assert len(detected) == row["raw_detections"]["P1"]
            assert len({box["frame_index"] for box in detected}) == row["raw_detections"]["P2"]
            measured = {"P1": len(false), "P2": len({box["frame_index"] for box in false}),
                        "P3": row["raw_detections"]["P3"]}
            row["metrics"] = measures(measured, row["camera_minutes"])
            row["industrial_truck_boxes"] = len(detected) - len(false)
            counts.update(measured)
        model_result["totals"]["metrics"] = measures(counts, results["camera_minutes"])
        model_result["totals"]["industrial_truck_boxes"] = sum(box["industrial_truck"] for box in model_boxes)
        totals.extend(metric_cells(model_result["totals"]["metrics"]))
    for camera, row in results["models"]["v5"]["cameras"].items():
        samples += row["timing"]["sampled_frames"]
        values = [camera, row["site"], str(row["camera_minutes"]), str(row["timing"]["sampled_frames"])]
        for model_result in results["models"].values():
            values.extend(metric_cells(model_result["cameras"][camera]["metrics"]))
        lines.append("| " + " | ".join(values) + " |")
    lines.append("| " + " | ".join(["**Total**", "", str(results["camera_minutes"]), str(samples), *totals]) + " |")
    lines.append("")
    for model, model_result in results["models"].items():
        cameras = model_result["cameras"]
        worst = []
        for metric in ("P1", "P2", "P3"):
            rate = max(row["metrics"][metric]["per_camera_hour"] for row in cameras.values())
            tied = ", ".join(camera for camera, row in cameras.items()
                             if row["metrics"][metric]["per_camera_hour"] == rate)
            worst.append(f"{metric} {rate:g}/h on {tied}" if rate else f"{metric} 0/h on all cameras")
        lines.append(f"- **{model} maxima** — " + ", ".join(worst) + ".")
    media_seconds = sum(row["video"]["duration_s"] for row in results["models"]["v5"]["cameras"].values())
    lines.extend([
        "",
        f"The container durations sum to {media_seconds / 60:.3f} minutes. "
        "Rates use the pre-registered 60 camera-minutes. Frame indices are zero-based sampled-frame numbers. "
        "Times come from the video stream.", "",
        "This test measures false detections and candidates at these sites. Person recall and warehouse recall were outside its scope.", "",
        f"Every forklift crop was visually checked. {true_count} of {len(box_index)} showed a forklift "
        "or similar powered industrial truck.", "",
        "False boxes by visible object (" + ", ".join(f"{label} {count}" for label, count in categories.most_common()) + ")."
        if categories else "There were zero false forklift boxes.",
        "",
        "At G436, v4-S repeatedly boxed the same broad driveway and lawn as cars and people passed through. "
        "That camera yielded one false box per sample and zero close-call candidates. At G339, "
        "the original view shifts between wide and zoomed-in framing. Most v5 boxes there show the same parked SUV. "
        "One box includes a white SUV and an aerial boom lift with a work basket, which was counted as a false forklift box.",
        "",
    ])
    secondary = results["secondary"]
    if secondary["status"] == "run":
        lines.append(
            f"The combined P3 was {secondary['combined_candidates']}, within the 200-candidate limit. "
            f"The CPU Qwen2-VL-2B visual check marked {secondary['forklift_no']} of {secondary['checked']} v5 "
            f"crops as showing no forklift, marked {secondary['forklift_yes']} as showing a forklift, and "
            f"returned {secondary['unreadable']} unreadable answers. "
            "TraceBrief's CPU worker defaults to look-v2. This run supplied the shipped look-v2-fast "
            "prompt, parser and token cap to that worker.")
    elif secondary["status"] == "no_v5_candidates":
        lines.append("The secondary limit was met and v5 produced zero candidate crops. Zero visual checks were needed.")
    elif secondary["status"] == "skipped":
        lines.append(f"The secondary check was skipped. {secondary['reason']}")
    else:
        raise ValueError("Finish the secondary step before generating the report")
    lines.extend([
        "",
        f"Primary run wall time was {results['primary_wall_seconds']:.1f} seconds"
        + (f", and the secondary run took {secondary['wall_seconds']:.1f} seconds." if secondary["status"] == "run" else "."),
        "The requested Python interpreter used an existing local Python 3.10 ONNX Runtime, NumPy and OpenCV stack. "
        "The protocol file, detector profiles, and source videos were unchanged. Interrupted attempts were "
        "discarded and incomplete clips were rerun from the beginning. Primary wall time covers the retained batches and aggregation.", "",
        "Footage from the MEVA dataset by Kitware Inc. and IARPA, CC BY 4.0. "
        "The contact sheets crop the original frames and annotate the detector's boxes.", "",
        "## Box-by-box visual review", "",
        "| Box ID | Time (s) | Confidence | Visible object | Industrial truck | Sheet |",
        "|---|---:|---:|---|---|---|",
    ])
    for box in box_index:
        flag = "Yes" if box["industrial_truck"] else "No"
        lines.append(f'| {box["id"]} | {box["time_s"]:.3f} | {box["conf"]:.4f} | '
                     f'{box["object"]} | {flag} | [{box["sheet"]}]({box["sheet"]}) |')
    (RUN / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(RUN / "results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_mutually_exclusive_group()
    steps.add_argument("--batch", nargs="+", metavar="MODEL_CAMERA", help="Measure a model and listed camera IDs")
    steps.add_argument("--collect", action="store_true", help="Collect the 24 completed model-camera runs")
    steps.add_argument("--secondary", action="store_true", help="Evaluate the pre-registered secondary step")
    steps.add_argument("--report", type=Path, metavar="LABELS", help="Join the manual crop labels and write RESULTS.md")
    args = parser.parse_args()
    if args.batch:
        run_batch(args.batch[0], args.batch[1:])
    elif args.collect:
        collect_primary()
    elif args.report:
        report(args.report)
    elif args.secondary:
        run_secondary()
    else:
        run_primary()
