"""Replay with ignore zones and ignore objects on saved per-frame detections (detector not re-run).

Same chain as replay.py (split -> frozen _pairs -> frozen group_candidates -> incidents.build), with
ignore_zones.split(detections, zones, objects). For a run made with zones, the detections the zones
dropped are restored from each observation's "ignored" list, so every replay starts from what the
detector returned.
"""
from __future__ import annotations

from datetime import datetime
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from replay import ROOT, rows_of  # noqa: E402,F401
from tracebrief import compact_vision, ignore_zones, incidents  # noqa: E402
from tracebrief.vision import _pairs  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
RERUN = HERE.parent / "real-density" / "rerun-20261114"
STRIP = ("zone", "zone_label", "object", "object_label", "object_iou")


def recording(runtime: Path, row: dict):
    directory = runtime / "jobs" / row["job_id"]
    raw = json.loads((directory / "vision-output.json").read_text(encoding="utf-8"))
    path = directory / "vision" / Path(raw.get("observations_file") or "observations.ndjson.gz").name
    frames = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            o = json.loads(line)
            restored = [{k: v for k, v in d.items() if k not in STRIP} for d in o.get("ignored") or []]
            o["detections"] = list(o.get("detections") or []) + restored
            o["restored"] = len(restored)
            frames.append(o)
    return raw, frames


def replay_file(raw: dict, frames: list, zones: list, objects: list) -> dict:
    cfg, video = raw["settings"], raw["video"]
    polygons = ignore_zones.scaled(zones, video["width"], video["height"])
    remembered = ignore_zones.scaled_objects(objects, video["width"], video["height"])
    counts = ignore_zones.new_counts()
    kept_frames, candidates, drops = [], [], []
    for obs in frames:
        det, dropped = ignore_zones.split(obs.get("detections") or [], polygons, remembered)
        ignore_zones.count(counts, dropped)
        drops.extend({"time_s": obs["time_s"], **d} for d in dropped)
        pairs = _pairs(det, float(cfg["gap_ratio"]))
        current = {"frame_index": obs["frame_index"], "time_s": obs["time_s"], "detections": det, "proximity_pairs": pairs, "image_path": ""}
        kept_frames.append(current)
        if pairs:
            candidates.append(current)
    found = compact_vision.group_candidates(candidates, video["duration_s"], float(cfg["merge_gap_s"]), int(cfg["min_samples"]))
    events = [{"id": f"event-{i + 1:03d}", "start": e["start_s"], "end": e["end_s"], "peak": e["peak_s"], "vision_record": e}
              for i, e in enumerate(found)]
    layer = incidents.build(events, kept_frames)
    return {"candidates": len(events), "events": layer["counts"]["events"], "dropped": counts, "drops": drops, "raw_events": found,
            "kept_frames": kept_frames}


def night_frames(runtime: Path, rows: list, camera: str) -> list:
    out = []
    for row in rows:
        if row["camera"] != camera:
            continue
        raw, frames = recording(runtime, row)
        start = datetime.fromisoformat(row["start"]).timestamp()
        out.extend({"t": start + float(o["time_s"]), "time_s": float(o["time_s"]), "job": row["job_id"],
                    "size": [raw["video"]["width"], raw["video"]["height"]], "detections": o.get("detections") or []} for o in frames)
    return out
