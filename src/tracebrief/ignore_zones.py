"""Ignore zones of a camera, and suggestions for them from objects that never moved all night.

An ignore zone is a site decision made by the supervisor: a polygon on one camera's image, with a
label and the classes it applies to ("forklift", "person" or "both"), kept in the site file under
cameras.<id>.ignore. It is meant for fixed things the detector keeps calling a forklift (a press, a
coil feeder, a parked trailer). Nothing in TraceBrief adds one by itself: the supervisor draws it
(web/tools/ignore.html) or accepts a suggestion on the Overnight view with one click.

During the scan, a detection of a class the zone applies to is dropped before the frozen pair rule
(vision._pairs) runs on that frame, when both hold (RULE):

    its footprint, the bottom-centre of the box (where it stands on the floor), is inside the polygon, and
    at least min_box_inside (half) of the box's area is inside the polygon.

So a forklift that drives in front of a machine, standing on the floor closer to the camera than the
machine, is not dropped, and nor is a large box that only touches the zone. The detector itself, its
thresholds and the pair rule are unchanged; only what reaches the pair rule is. The dropped detections
are kept in the saved observations ("ignored") and counted per class in the record's "ignore" block,
which the record's hash chain covers (record_chain.HEADER_KEYS). A record made without zones has no
such block and verifies as before. A person in a zone that applies to persons is never paired, which
also hides a real close call there, so a zone for persons should cover only places nobody walks.

suggest() looks at one camera's whole night of sampled frames for forklift boxes that stayed in the
same place (STATIC): boxes are clustered at IoU >= match_iou. A detection does not count when, within
pass_s, a forklift box overlaps it at IoU below pass_iou: the vehicle was seen arriving or leaving,
so it was driving through (a large forklift close to the camera can stay above IoU 0.7 for two or
three frames as it passes). The night is cut into window_s windows, and a cluster is present in a
window when it was detected, not passing, in at least window_min_frames of the window's sampled
frames (the frozen grouping's min_samples: what it takes to make a candidate). A cluster is suggested
when it is present in at least min_presence of the camera's windows and its first and last such
detections are at least min_span_s apart. A forklift that drives the same route all night is never
suggested; a forklift parked for most of the night is, and the suggestion says so: the supervisor
looks at the frame and decides.

Ignore objects (cameras.<id>.ignore_objects) are the narrower choice: "ignore this object" instead of
"ignore this area". Each remembers one box, {label, class, box, image_size, tolerance: {min_iou}}, taken
from the detector's own box for a fixed thing (a suggestion's median box, or a box the supervisor picks
in the editor). A detection of that class is dropped only when its box matches the remembered one at
IoU >= min_iou (OBJECT_RULE, default 0.7). A real forklift that drives over the same spot is kept in
every frame where its box is not nearly the remembered one (another size, or shifted by more than about
a sixth of the box), so the floor around the object stays watched. Zones and objects are applied
together (zones first); every dropped detection names what dropped it, and the record's block lists
both, hashed (ignore-v2; a record with zones only keeps the ignore-v1 block, byte for byte).
Standard library only, like the server.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math

VERSION = "ignore-v1"
VERSION_OBJECTS = "ignore-v2"  # a block that also carries ignore objects
VERSIONS = (VERSION, VERSION_OBJECTS)
SCOPES = ("forklift", "person", "both")
CLASSES = {"forklift": ("forklift",), "person": ("person",), "both": ("forklift", "person")}
RULE = {"footprint": "bottom-centre inside the polygon", "min_box_inside": 0.5}
# The thresholds distinguish fixed objects from forklifts that pass or stop briefly.
#   match_iou          minimum box overlap for detections of the same fixed object
#   window_s, window_min_frames
#                      10 s windows that need 2 detections at the same box: the frozen grouping needs
#                      min_samples = 2 frames within merge_gap_s = 2.1 s for a candidate, so a fixed object
#                      that makes candidates shows at least that often; flicker of a low-confidence fixed
#                      object is expected, so a window needs 2 of its frames, not all of them
#   min_presence       present in at least half of the camera's windows: "most of the night"
#   min_span_s         first to last detection at least 30 min apart: longer than a forklift stops to load
#                      or unload, so a short stop is never suggested
#   pass_s, pass_iou   a detection is "passing", and does not count, when within pass_s a forklift box overlaps
#                      it at IoU below pass_iou: the vehicle was seen arriving or leaving. These are the event
#                      layer's own numbers (incidents.RULE: pad_s around a candidate when judging motion, and
#                      parked_iou, below which two forklift boxes are not the same parked place)
STATIC = {"match_iou": 0.7, "window_s": 10.0, "window_min_frames": 2, "min_presence": 0.5, "min_span_s": 1800.0,
          "pass_s": 2.0, "pass_iou": 0.5,
          "pad": 0.05, "pad_min_px": 4.0}
# An ignore object matches a detection at IoU >= min_iou with its remembered box. 0.7 is match_iou above: the
# suggestion's box is the median of detections that each matched their cluster at 0.7, so a detection the
# suggester counts as "the same object" is one this rule drops. Allowed 0.5 to 0.95: below 0.5 a box can
# match a neighbour more than it overlaps it; above 0.95 the detector's own jitter breaks the match.
OBJECT_CLASSES = ("forklift", "person")
OBJECT_RULE = {"min_iou": 0.7}
MIN_IOU_RANGE = (0.5, 0.95)
OBJECT_LIMIT = 32
LABEL_LIMIT = 80
POINT_LIMIT = 64


def check(value, where: str) -> list[dict]:
    """A camera's ignore zones as the site file holds them, checked; raises ValueError naming the zone."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{where} must be a list of zones")
    zones = []
    for index, zone in enumerate(value):
        name = f"{where}[{index}]"
        if not isinstance(zone, dict):
            raise ValueError(f"{name} must be an object with label, scope, points and image_size")
        label = str(zone.get("label") or "").strip()
        if not label or len(label) > LABEL_LIMIT:
            raise ValueError(f"{name} needs a label of 1 to {LABEL_LIMIT} characters (what is there, e.g. \"Press 2\")")
        scope = zone.get("scope", "forklift")
        if scope not in SCOPES:
            raise ValueError(f"{name}.scope must be one of {', '.join(SCOPES)}, not {scope!r}")
        size = zone.get("image_size")
        if (not isinstance(size, (list, tuple)) or len(size) != 2 or not all(number(v) and 16 <= v <= 16384 for v in size)):
            raise ValueError(f"{name}.image_size must be [width, height] of the image the zone was drawn on")
        points = zone.get("points")
        if not isinstance(points, list) or not 3 <= len(points) <= POINT_LIMIT:
            raise ValueError(f"{name}.points must list 3 to {POINT_LIMIT} [x, y] points")
        clean = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2 or not all(number(v) for v in point):
                raise ValueError(f"{name}.points must be [x, y] pairs of numbers")
            x, y = float(point[0]), float(point[1])
            if not (-0.5 <= x <= size[0] + 0.5 and -0.5 <= y <= size[1] + 0.5):
                raise ValueError(f"{name}: point {[x, y]} is outside its {size[0]} x {size[1]} image")
            clean.append([round(x, 2), round(y, 2)])
        if crossed(clean):  # the shoelace area, and so box_inside, holds only for a simple polygon
            raise ValueError(f"{name}: the polygon's edges cross; place its corners in order around the area")
        if area(clean) < 1.0:
            raise ValueError(f"{name}: the polygon has no area (points on one line?)")
        entry = {"label": label, "scope": scope, "points": clean, "image_size": [int(size[0]), int(size[1])]}
        for key in ("source", "added_at", "note"):
            if zone.get(key) is not None:
                entry[key] = str(zone[key])[:200]
        if isinstance(zone.get("suggestion"), dict):
            entry["suggestion"] = plain(zone["suggestion"], f"{name}.suggestion")
        zones.append(entry)
    return zones


def check_objects(value, where: str) -> list[dict]:
    """A camera's ignore objects as the site file holds them, checked; raises ValueError naming the object."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{where} must be a list of objects")
    if len(value) > OBJECT_LIMIT:
        raise ValueError(f"{where} may list at most {OBJECT_LIMIT} objects")
    objects = []
    for index, item in enumerate(value):
        name = f"{where}[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{name} must be an object with label, class, box, image_size and tolerance")
        label = str(item.get("label") or "").strip()
        if not label or len(label) > LABEL_LIMIT:
            raise ValueError(f"{name} needs a label of 1 to {LABEL_LIMIT} characters (what is there, e.g. \"Die plates\")")
        kind = item.get("class", "forklift")
        if kind not in OBJECT_CLASSES:
            raise ValueError(f"{name}.class must be one of {', '.join(OBJECT_CLASSES)}, not {kind!r}")
        size = item.get("image_size")
        if (not isinstance(size, (list, tuple)) or len(size) != 2 or not all(number(v) and 16 <= v <= 16384 for v in size)):
            raise ValueError(f"{name}.image_size must be [width, height] of the image the box was taken on")
        box = item.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(number(v) for v in box):
            raise ValueError(f"{name}.box must be [x1, y1, x2, y2] in pixels of image_size")
        x1, y1, x2, y2 = (float(v) for v in box)
        if not (-0.5 <= x1 < x2 <= size[0] + 0.5 and -0.5 <= y1 < y2 <= size[1] + 0.5) or (x2 - x1) < 2 or (y2 - y1) < 2:
            raise ValueError(f"{name}: the box {[x1, y1, x2, y2]} is not a box inside its {size[0]} x {size[1]} image")
        tolerance = item.get("tolerance", OBJECT_RULE)
        if number(tolerance):
            tolerance = {"min_iou": tolerance}
        if not isinstance(tolerance, dict) or not number(tolerance.get("min_iou", OBJECT_RULE["min_iou"])):
            raise ValueError(f"{name}.tolerance must be {{\"min_iou\": number}}")
        min_iou = float(tolerance.get("min_iou", OBJECT_RULE["min_iou"]))
        if not MIN_IOU_RANGE[0] <= min_iou <= MIN_IOU_RANGE[1]:
            raise ValueError(f"{name}.tolerance.min_iou must be from {MIN_IOU_RANGE[0]} to {MIN_IOU_RANGE[1]}, not {min_iou}")
        entry = {"label": label, "class": kind, "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                 "image_size": [int(size[0]), int(size[1])], "tolerance": {"min_iou": round(min_iou, 4)}}
        for key in ("source", "added_at", "note"):
            if item.get(key) is not None:
                entry[key] = str(item[key])[:200]
        if isinstance(item.get("suggestion"), dict):
            entry["suggestion"] = plain(item["suggestion"], f"{name}.suggestion")
        objects.append(entry)
    return objects


def plain(value: dict, where: str) -> dict:
    """A suggestion's details as kept beside a zone or object: plain JSON (no NaN or infinity, which the record's hash
    chain cannot hash) and small."""
    try:
        text = json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        raise ValueError(f"{where} must be plain JSON (no NaN or infinite numbers)") from None
    if len(text) > 4000:
        raise ValueError(f"{where} is too long")
    return json.loads(text)


def number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def digest(zones: list) -> str:
    return hashlib.sha256(json.dumps(zones, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# Geometry

def area(polygon) -> float:
    """Shoelace area of a polygon (absolute)."""
    total = 0.0
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        total += x1 * y2 - x2 * y1
    return abs(total) / 2


def crossed(polygon) -> bool:
    """Whether two edges of a polygon that do not share a corner touch or cross (a self-intersecting polygon)."""
    def turn(a, b, c):
        value = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return 0 if abs(value) <= 1e-9 else 1 if value > 0 else -1

    def on(a, b, c):  # c on segment a-b, given the three are collinear
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    edges = list(zip(polygon, polygon[1:] + polygon[:1]))
    count = len(edges)
    for i in range(count):
        for j in range(i + 1, count):
            if j == i + 1 or (i == 0 and j == count - 1):
                continue  # neighbouring edges share a corner
            (a, b), (c, d) = edges[i], edges[j]
            t1, t2, t3, t4 = turn(a, b, c), turn(a, b, d), turn(c, d, a), turn(c, d, b)
            if t1 != t2 and t3 != t4 and 0 not in (t1, t2, t3, t4):
                return True
            if (t1 == 0 and on(a, b, c)) or (t2 == 0 and on(a, b, d)) or (t3 == 0 and on(c, d, a)) or (t4 == 0 and on(c, d, b)):
                return True
    return False


def inside(point, polygon) -> bool:
    """Even-odd rule; a point on an edge counts as inside."""
    x, y = point
    found = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if min(y1, y2) <= y <= max(y1, y2) and min(x1, x2) <= x <= max(x1, x2):
            cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
            if abs(cross) <= 1e-9 * max(1.0, abs(x2 - x1) + abs(y2 - y1)):
                return True
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            found = not found
    return found


def clip(polygon, box) -> list:
    """The part of a polygon inside an axis-aligned box (Sutherland-Hodgman; the box is the convex clip region)."""
    x1, y1, x2, y2 = box
    edges = [(lambda p: p[0] >= x1, lambda a, b: cut_x(a, b, x1)), (lambda p: p[0] <= x2, lambda a, b: cut_x(a, b, x2)),
             (lambda p: p[1] >= y1, lambda a, b: cut_y(a, b, y1)), (lambda p: p[1] <= y2, lambda a, b: cut_y(a, b, y2))]
    output = list(polygon)
    for keep, cut in edges:
        current, output = output, []
        for index, point in enumerate(current):
            previous = current[index - 1]
            if keep(point):
                if not keep(previous):
                    output.append(cut(previous, point))
                output.append(point)
            elif keep(previous):
                output.append(cut(previous, point))
        if not output:
            return []
    return output


def cut_x(a, b, x):
    t = (x - a[0]) / (b[0] - a[0])
    return [x, a[1] + t * (b[1] - a[1])]


def cut_y(a, b, y):
    t = (y - a[1]) / (b[1] - a[1])
    return [a[0] + t * (b[0] - a[0]), y]


def box_inside(box, polygon) -> float:
    """The fraction of a box's area inside a polygon."""
    size = (box[2] - box[0]) * (box[3] - box[1])
    if size <= 0:
        return 0.0
    part = clip(polygon, box)
    return min(1.0, area(part) / size) if len(part) >= 3 else 0.0


def iou(a, b) -> float:
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


# Applying the zones to one frame's detections

def scaled(zones: list, width, height) -> list[dict]:
    """The zones in the video's pixels (each was drawn on an image of its own image_size)."""
    found = []
    for index, zone in enumerate(zones or []):
        sx, sy = float(width) / zone["image_size"][0], float(height) / zone["image_size"][1]
        found.append({"index": index, "label": zone["label"], "classes": CLASSES[zone["scope"]],
                      "polygon": [[x * sx, y * sy] for x, y in zone["points"]]})
    return found


def scaled_objects(objects: list, width, height) -> list[dict]:
    """The ignore objects' boxes in the video's pixels."""
    found = []
    for index, item in enumerate(objects or []):
        sx, sy = float(width) / item["image_size"][0], float(height) / item["image_size"][1]
        x1, y1, x2, y2 = item["box"]
        found.append({"index": index, "label": item["label"], "classes": (item["class"],), "box": [x1 * sx, y1 * sy, x2 * sx, y2 * sy],
                      "min_iou": float(item.get("tolerance", OBJECT_RULE).get("min_iou", OBJECT_RULE["min_iou"]))})
    return found


def matching(detection: dict, objects: list) -> tuple[dict, float] | None:
    """The remembered object this detection is (best IoU at or above its min_iou), with the IoU; or None."""
    best = None
    for item in objects:
        if detection.get("class_name") in item["classes"]:
            value = iou(detection["bbox_xyxy"], item["box"])
            if value >= item["min_iou"] and (best is None or value > best[1]):
                best = (item, value)
    return best


def covering(detection: dict, polygons: list) -> dict | None:
    """The first zone that drops this detection (RULE), or None."""
    box = detection["bbox_xyxy"]
    foot = ((box[0] + box[2]) / 2, box[3])
    for zone in polygons:
        if detection.get("class_name") in zone["classes"] and inside(foot, zone["polygon"]) \
                and box_inside(box, zone["polygon"]) >= RULE["min_box_inside"]:
            return zone
    return None


def split(detections: list, polygons: list, objects: list | None = None) -> tuple[list, list]:
    """(kept, dropped) detections of one frame; each dropped one names its zone, or its object and the IoU.

    polygons: scaled() zones; objects: scaled_objects(). A zone is tried first.
    """
    if not polygons and not objects:
        return detections, []
    kept, dropped = [], []
    for detection in detections:
        zone = covering(detection, polygons) if polygons else None
        if zone is not None:
            dropped.append({**detection, "zone": zone["index"], "zone_label": zone["label"]})
            continue
        found = matching(detection, objects) if objects else None
        if found is None:
            kept.append(detection)
        else:
            dropped.append({**detection, "object": found[0]["index"], "object_label": found[0]["label"], "object_iou": round(found[1], 4)})
    return kept, dropped


def new_counts() -> dict:
    return {"forklift": 0, "person": 0, "frames": 0, "by_zone": {}}


def count(counts: dict, dropped: list):
    """Add one frame's dropped detections to a file's counts."""
    if dropped:
        counts["frames"] += 1
    for detection in dropped:
        counts[detection["class_name"]] = counts.get(detection["class_name"], 0) + 1
        if "zone" in detection:
            key = str(detection["zone"])
            counts.setdefault("by_zone", {})[key] = counts.setdefault("by_zone", {}).get(key, 0) + 1
        else:
            key = str(detection["object"])
            counts.setdefault("by_object", {})[key] = counts.setdefault("by_object", {}).get(key, 0) + 1


def record(camera: str, zones: list, counts: dict, width, height, objects: list | None = None) -> dict:
    """The record's "ignore" block: the zones (and objects) applied, the rules, and how many detections each dropped.

    Without objects it is the ignore-v1 block exactly as before; with objects it is ignore-v2, which adds the
    objects, their SHA-256, the object rule and the drops per object.
    """
    block = {"version": VERSION, "camera": camera, "rule": dict(RULE), "zones": zones, "zones_sha256": digest(zones),
             "video_size": [width, height], "dropped": {"forklift": counts.get("forklift", 0), "person": counts.get("person", 0),
                                                        "frames": counts.get("frames", 0)},
             "by_zone": [{"zone": index, "label": zone["label"], "scope": zone["scope"],
                          "dropped": counts.get("by_zone", {}).get(str(index), 0)} for index, zone in enumerate(zones)],
             "decided_by": "site file: ignore zones are set by the site's supervisor"}
    if objects:
        block.update({"version": VERSION_OBJECTS, "object_rule": {"match": "IoU with the remembered box >= the object's min_iou",
                                                                  "default_min_iou": OBJECT_RULE["min_iou"]},
                      "objects": objects, "objects_sha256": digest(objects),
                      "by_object": [{"object": index, "label": item["label"], "class": item["class"], "min_iou": item["tolerance"]["min_iou"],
                                     "dropped": counts.get("by_object", {}).get(str(index), 0)} for index, item in enumerate(objects)],
                      "decided_by": "site file: ignore zones and ignore objects are set by the site's supervisor"})
    return block


def problems(result: dict) -> list:
    """What does not hold in a record's ignore block (its hashes are checked with the header)."""
    block = result.get("ignore") if isinstance(result, dict) else None
    if block is None:
        return []
    if not isinstance(block, dict) or block.get("version") not in VERSIONS or not isinstance(block.get("zones"), list):
        return [f"The record's ignore block is not an {VERSION} or {VERSION_OBJECTS} block."]
    if digest(block["zones"]) != block.get("zones_sha256"):
        return ["The record's ignore zones do not match their recorded SHA-256."]
    if block["version"] == VERSION_OBJECTS:
        if not isinstance(block.get("objects"), list):
            return [f"The record's {VERSION_OBJECTS} ignore block has no objects."]
        if digest(block["objects"]) != block.get("objects_sha256"):
            return ["The record's ignore objects do not match their recorded SHA-256."]
    return []


# Suggestions: forklift boxes that never moved all night

def suggest(frames: list, rule: dict | None = None, zones: list | None = None, objects: list | None = None) -> dict:
    """Static forklift boxes of one camera's night (see the module docstring).

    frames: every sampled frame of the camera that night, as {"t": seconds on one clock (wall time),
    "size": [width, height], "detections": [...], "job": ..., "time_s": ...}. zones, objects: the camera's
    current ignore zones and ignore objects; a static box they already cover is reported as such, not
    suggested again. Returns {"rule", "windows", "frames", "clusters" (every cluster present in at least
    one window, most present first), "suggestions"}. Each suggestion offers both choices: "object" (its
    box, the narrower one) and "polygon" (its box padded, for an ignore zone).
    """
    rule = {**STATIC, **(rule or {})}
    frames = sorted(frames, key=lambda f: f["t"])
    windows = {}
    for frame in frames:
        key = math.floor(frame["t"] / rule["window_s"])
        windows[key] = windows.get(key, 0) + 1
    usable = {key for key, n in windows.items() if n >= rule["window_min_frames"]}
    times, around = [f["t"] for f in frames], []  # every frame's forklift boxes, for the passing test
    clusters, active = [], []
    for frame in frames:
        width, height = frame["size"]
        boxes = [d for d in frame.get("detections") or [] if d.get("class_name") == "forklift"]
        around.append([(b["bbox_xyxy"][0] / width, b["bbox_xyxy"][1] / height, b["bbox_xyxy"][2] / width, b["bbox_xyxy"][3] / height)
                       for b in boxes])
        taken = set()
        for detection, norm in zip(boxes, around[-1]):
            best, score = None, rule["match_iou"]
            for cluster in active:
                if id(cluster) in taken:
                    continue
                value = iou(norm, cluster["anchor"])
                if value >= score:
                    best, score = cluster, value
            if best is None:
                best = {"anchor": norm, "sum": [0.0] * 4, "seen": [], "jobs": set(), "example": None, "last": None}
                clusters.append(best); active.append(best)
            taken.add(id(best))
            best["seen"].append((frame["t"], norm))
            best["sum"] = [s + v for s, v in zip(best["sum"], norm)]
            best["anchor"] = tuple(s / len(best["seen"]) for s in best["sum"])
            best["jobs"].add(frame.get("job"))
            best["last"] = frame["t"]
            confidence = float(detection.get("confidence") or 0)
            if best["example"] is None or confidence > best["example"]["confidence"]:
                best["example"] = {"job": frame.get("job"), "time_s": frame.get("time_s"), "t": frame["t"], "confidence": confidence,
                                   "size": [width, height], "box": list(detection["bbox_xyxy"])}
        # A cluster not seen for a whole window is no longer matched against; if its object comes back, a new
        # cluster starts and merged() joins the two. A one-frame cluster is dropped then: it is present in no window.
        if len(active) > 1:
            stale = [c for c in active if frame["t"] - c["last"] > rule["window_s"]]
            if stale:
                active = [c for c in active if frame["t"] - c["last"] <= rule["window_s"]]
                gone = {id(c) for c in stale if len(c["seen"]) == 1}
                if gone:
                    clusters = [c for c in clusters if id(c) not in gone]

    def passing(t, box):
        """A forklift box overlapping this one but clearly elsewhere (IoU below pass_iou) within pass_s: it drove through."""
        low, high = bisect.bisect_left(times, t - rule["pass_s"]), bisect.bisect_right(times, t + rule["pass_s"])
        return any(0 < iou(box, other) < rule["pass_iou"] for index in range(low, high) if times[index] != t
                   for other in around[index])
    found = []
    for cluster in merged([c for c in clusters if len(c["seen"]) >= rule["window_min_frames"]], rule["match_iou"]):
        still = sorted({t for t, box in cluster["seen"] if not passing(t, box)})  # one frame counts once
        per_window = {}
        for t in still:
            key = math.floor(t / rule["window_s"])
            per_window[key] = per_window.get(key, 0) + 1
        present = sum(1 for key, n in per_window.items() if n >= rule["window_min_frames"] and key in usable)
        if not present:
            continue
        presence = present / len(usable) if usable else 0.0
        span = still[-1] - still[0]
        box = [median([b[i] for _, b in cluster["seen"]]) for i in range(4)]
        example = cluster["example"]
        width, height = example["size"]
        pixels = [round(box[0] * width, 1), round(box[1] * height, 1), round(box[2] * width, 1), round(box[3] * height, 1)]
        entry = {"box": pixels, "video_size": [width, height], "windows_present": present, "windows": len(usable),
                 "presence": round(presence, 4), "span_s": round(span, 1), "frames": len(cluster["seen"]),
                 "passing_frames": len({t for t, _ in cluster["seen"]}) - len(still),
                 "files": len(cluster["jobs"] - {None}), "first_t": still[0], "last_t": still[-1],
                 "example": example, "static": presence >= rule["min_presence"] and span >= rule["min_span_s"]}
        if zones or objects:
            probe = {"class_name": "forklift", "bbox_xyxy": pixels}
            cover = covering(probe, scaled(zones or [], width, height))
            same = matching(probe, scaled_objects(objects or [], width, height))
            entry["ignored_by"] = cover["label"] if cover else same[0]["label"] if same else None
        found.append(entry)
    found.sort(key=lambda c: (-c["presence"], -c["frames"]))
    suggestions = [dict(c, polygon=padded(c["box"], c["video_size"], rule), object=as_object(c))
                   for c in found if c["static"] and not c.get("ignored_by")]
    return {"rule": rule, "windows": len(usable), "frames": len(frames), "clusters": found, "suggestions": suggestions}


def as_object(cluster: dict) -> dict:
    """What "ignore this object" remembers for a cluster: its median box, forklift, the default min_iou."""
    return {"class": "forklift", "box": list(cluster["box"]), "image_size": list(cluster["video_size"]), "tolerance": dict(OBJECT_RULE)}


def merged(clusters: list, match_iou: float) -> list:
    """Clusters whose mean boxes ended up at IoU >= match_iou joined (the greedy pass can split one object
    while its mean box settles); each joins the largest cluster it matches, so matches do not chain."""
    kept = []
    for cluster in sorted(clusters, key=lambda c: -len(c["seen"])):
        into = next((k for k in kept if iou(k["anchor"], cluster["anchor"]) >= match_iou), None)
        if into is None:
            kept.append(cluster)
            continue
        into["seen"] += cluster["seen"]
        into["jobs"] |= cluster["jobs"]
        if cluster["example"]["confidence"] > into["example"]["confidence"]:
            into["example"] = cluster["example"]
    return kept


def median(values: list) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def padded(box, size, rule: dict | None = None) -> list:
    """The polygon a suggestion adds: its box padded slightly on every side, inside the image."""
    rule = {**STATIC, **(rule or {})}
    x1, y1, x2, y2 = box
    dx = max(rule["pad_min_px"], rule["pad"] * (x2 - x1))
    dy = max(rule["pad_min_px"], rule["pad"] * (y2 - y1))
    x1, y1 = max(0.0, x1 - dx), max(0.0, y1 - dy)
    x2, y2 = min(float(size[0]), x2 + dx), min(float(size[1]), y2 + dy)
    return [[round(x1, 1), round(y1, 1)], [round(x2, 1), round(y1, 1)], [round(x2, 1), round(y2, 1)], [round(x1, 1), round(y2, 1)]]
