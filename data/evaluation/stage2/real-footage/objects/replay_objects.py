"""Rows before/after with ignore objects, on the saved detections of the real-density v4 night and the v5 clean-val run.

Same site config for both runs (a site's objects accumulate): the CAM01 coil feeder from the accepted
"never moved all night" suggestion, and objects the operator picked from the stable "forklift" boxes
the editor offers (presses and die plates on CAM02, the background press on CAM03). Compared with no
ignores and with the area zones the two Zenbook runs used.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from replay_objects_lib import HERE, RERUN, ignore_zones, night_frames, recording, replay_file, rows_of  # noqa: E402

W, H = 1920, 1080


def obj(label, box, source, chosen_by, note):
    return {"label": label, "class": "forklift", "box": box, "image_size": [W, H], "tolerance": {"min_iou": 0.7},
            "source": source, "note": f"{chosen_by}: {note}"}


OBJECTS = {
    "CAM01": [obj("Coil feeder", [789.3, 72.2, 983.9, 309.1], "static-suggestion", "suggestion",
                  "the night's one suggestion (v4 night 2026-11-13), accepted as an object")],
    "CAM02": [obj("Press, blue/cream (v4 box)", [133.3, 258.1, 704.8, 1053.3], "detector-box", "operator",
                  "v4 stable box 1, presence 20 %"),
              obj("Press, left edge (v4 box a)", [22.7, 252.7, 79.7, 409.1], "detector-box", "operator", "v4 stable box 2, presence 10 %"),
              obj("Press, left edge (v4 box b)", [13.1, 252.5, 95.7, 456.3], "detector-box", "operator", "v4 stable box 3, presence 5 %"),
              obj("Press, blue/cream (v5 box)", [106.0, 484.1, 1007.0, 1078.4], "detector-box", "operator", "v5 stable box 2"),
              obj("Die plates (v5 box)", [1277.2, 671.7, 1578.2, 916.0], "detector-box", "operator", "v5 stable box 1, presence 16 %")],
    "CAM03": [obj("Background press, top right (v4 box)", [1280.5, 17.2, 1420.0, 235.0], "detector-box", "operator",
                  "v4 stable box 1, presence 70 %")],
}
RUNS = {
    "v4-night": {"runtime": HERE / "zen-runtime", "zones": RERUN / "o2smax-ignore" / "site-ignore.json",
                 "detector": "v4 o2s_max, conf 0.25", "clips": "566 train/val clips"},
    "v5-val": {"runtime": RERUN / "v5-val-ignore" / "runtime-copy", "zones": RERUN / "v5-val-ignore" / "site-v5-ignore.json",
               "detector": "v5 o2s_max, conf 0.40", "clips": "78 clean val clips"},
}


def checked_objects(scale=None):
    out = {}
    for camera, items in OBJECTS.items():
        items = [dict(i, tolerance={"min_iou": scale}) if scale else i for i in items]
        out[camera] = ignore_zones.check_objects(items, f"cameras.{camera}.ignore_objects")
    return out


def run(name, spec, min_iou=None, keep_drops=False):
    site = json.loads(spec["zones"].read_text(encoding="utf-8"))
    zones = {k: ignore_zones.check(v.get("ignore"), k) for k, v in site["cameras"].items()}
    objects = checked_objects(min_iou)
    rows = rows_of(spec["runtime"])
    per = {}
    drops = []
    for row in rows:
        raw, frames = recording(spec["runtime"], row)
        cam = row["camera"]
        e = per.setdefault(cam, {"files": 0, "footage_h": 0.0, "rows_none": 0, "rows_zones": 0, "rows_objects": 0,
                                 "cand_none": 0, "cand_zones": 0, "cand_objects": 0,
                                 "dropped_zones": {"forklift": 0, "frames": 0}, "dropped_objects": {"forklift": 0, "person": 0, "frames": 0},
                                 "by_object": {}, "frames": 0, "frames_forklift_none": 0, "frames_forklift_objects": 0,
                                 "rows_files_objects": []})
        e["files"] += 1; e["footage_h"] += (row["duration"] or 0) / 3600
        a = replay_file(raw, frames, [], [])
        b = replay_file(raw, frames, zones.get(cam, []), [])
        c = replay_file(raw, frames, [], objects.get(cam, []))
        e["rows_none"] += a["events"]; e["rows_zones"] += b["events"]; e["rows_objects"] += c["events"]
        e["cand_none"] += a["candidates"]; e["cand_zones"] += b["candidates"]; e["cand_objects"] += c["candidates"]
        e["dropped_zones"]["forklift"] += b["dropped"]["forklift"]; e["dropped_zones"]["frames"] += b["dropped"]["frames"]
        for k in ("forklift", "person", "frames"):
            e["dropped_objects"][k] += c["dropped"].get(k, 0)
        for k, v in c["dropped"].get("by_object", {}).items():
            label = objects[cam][int(k)]["label"]
            e["by_object"][label] = e["by_object"].get(label, 0) + v
        e["frames"] += len(frames)
        e["frames_forklift_none"] += sum(any(d["class_name"] == "forklift" for d in f["detections"]) for f in a["kept_frames"])
        e["frames_forklift_objects"] += sum(any(d["class_name"] == "forklift" for d in f["detections"]) for f in c["kept_frames"])
        if c["events"]:
            e["rows_files_objects"].append({"file": row["path"], "rows": c["events"],
                                            "forklift_boxes": [min((p for x in ev["evidence"] for p in x["pairs"]),
                                                                   key=lambda p: p["gap_person_height_ratio"])["forklift_bbox"] for ev in c["raw_events"]]})
        if keep_drops:
            for d in c["drops"]:
                drops.append({"camera": cam, "file": row["path"], "job": row["job_id"], "time_s": d["time_s"], "box": d["bbox_xyxy"],
                              "confidence": d["confidence"], "object": d["object_label"], "iou": d["object_iou"],
                              "other_forklifts_kept": [x["bbox_xyxy"] for f in c["kept_frames"] if f["time_s"] == d["time_s"]
                                                       for x in f["detections"] if x["class_name"] == "forklift"]})
    for e in per.values():
        e["footage_h"] = round(e["footage_h"], 4)
    totals = {k: sum(e[k] for e in per.values()) for k in ("rows_none", "rows_zones", "rows_objects", "cand_none", "cand_zones", "cand_objects")}
    return {"run": name, **{k: str(v) if isinstance(v, Path) else v for k, v in spec.items()}, "files": len(rows), "per_camera": per,
            "totals": totals}, drops


def match_profile(spec, objects):
    """For each object: how many of the night's forklift detections near it (IoU >= 0.3) it takes, and their IoU spread."""
    rows = rows_of(spec["runtime"])
    out = {}
    for camera, items in objects.items():
        frames = night_frames(spec["runtime"], rows, camera)
        for item in items:
            values = sorted(ignore_zones.iou(d["bbox_xyxy"], item["box"]) for f in frames for d in f["detections"]
                            if d["class_name"] == "forklift" and ignore_zones.iou(d["bbox_xyxy"], item["box"]) >= 0.3)
            if not values:
                out[item["label"]] = {"near": 0}
                continue
            q = lambda p: round(values[min(len(values) - 1, int(p * len(values)))], 3)
            out[item["label"]] = {"near": len(values), **{f">={t}": sum(v >= t for v in values) for t in (0.5, 0.6, 0.7, 0.8, 0.9)},
                                  "iou_p10": q(0.1), "iou_median": q(0.5), "iou_max": round(values[-1], 3)}
    return out


if __name__ == "__main__":
    report = {"objects": OBJECTS, "runs": {}, "sensitivity": {}, "match_profile": {}, "cam03_drops": {}}
    for name, spec in RUNS.items():
        result, drops = run(name, spec, keep_drops=True)
        report["runs"][name] = result
        report["cam03_drops"][name] = [d for d in drops if d["camera"] == "CAM03"]
        report["match_profile"][name] = match_profile(spec, checked_objects())
        report["sensitivity"][name] = {str(t): run(name, spec, t)[0]["totals"]["rows_objects"] for t in (0.5, 0.6, 0.8, 0.9)}
        (HERE / "objects" / f"drops_{name}.json").write_text(json.dumps(drops, indent=1), encoding="utf-8")
    (HERE / "objects" / "replay.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name, r in report["runs"].items():
        print(name, r["totals"])
        for cam, e in sorted(r["per_camera"].items()):
            print("  ", cam, {k: e[k] for k in ("rows_none", "rows_zones", "rows_objects", "dropped_zones", "dropped_objects", "by_object",
                                                "frames", "frames_forklift_none", "frames_forklift_objects")})
            for x in e["rows_files_objects"]:
                print("       left:", x)
        print("  sensitivity", report["sensitivity"][name])
        print("  profile", json.dumps(report["match_profile"][name]))
        print("  CAM03 drops", len(report["cam03_drops"][name]))
