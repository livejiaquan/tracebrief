"""The morning list's events: the overnight scan's candidates of one recording grouped into events, and how each is ranked.

The frozen pair rule (vision._pairs) and grouping (compact_vision.group_candidates) still decide every
candidate; nothing here removes one. build() follows the people and forklifts over every sampled frame
of the recording (ground.Tracker, on the observations the scan saved), then gives each candidate its
"ranking" record:

    forklift_track      the track of the forklift behind most of the candidate's pairs
    forklift_moving     that forklift moved at least moving_m on the floor within the candidate (+- pad_s);
                        without a floor calibration, its box centre moved at least moving_box_widths
    severity            ground.severity() with a calibration, else "unknown"
    distance_m, distance_uncertain, closing_mps, ttc_s, forklift_speed_mps
                        only for a camera with a floor calibration (ground.py); never estimated without one

and groups the candidates into events. A candidate joins the event before it (same recording, in time
order) when it shares that event's last candidate's forklift track, so the forklift was followed
continuously in between, or when both are on a parked forklift in the same place (peak forklift boxes
IoU >= parked_iou) at most parked_gap_s apart. One event is one row of the morning list, with every
candidate and its evidence kept inside it. On the synthetic multi-camera dataset (S21) (synthetic, simulator boxes through
the frozen rule) this kept all 61 annotated close calls while the rows per camera-hour fell from 86 to
31; on the Stage I test runs every detected positive pair survived.

The moving flag and the severity only order the rows. Keeping only moving forklifts would have dropped
35 of those 61 close calls, all next to a parked forklift.

The result is the record's optional event layer, result["incidents"] (VERSION), which the record's
hash chain covers with its header (record_chain.HEADER_KEYS); each candidate's ranking is part of the
candidate's own hashed content. A record made before the layer has neither and still verifies; the
morning list then shows each of its candidates as an event of its own. Standard library only.
"""
from __future__ import annotations

from collections import Counter
import math

from . import ground

VERSION = "incidents-v1"
RANKING_VERSION = "ranking-v1"
RULE = {"moving_m": 0.5, "moving_box_widths": 0.25, "pad_s": 2.0, "parked_iou": 0.5, "parked_gap_s": 60.0, "window_s": 2.0,
        **{f"severity_{k}": v for k, v in ground.SEVERITY.items()}}


def box_key(box) -> tuple:
    return tuple(round(float(v), 1) for v in box)


def rounded(value, digits=2):
    return None if value is None or not math.isfinite(value) else round(float(value), digits)


def confidence(event: dict):
    score = event.get("detector_confidence")
    score = score.get("score") if isinstance(score, dict) else score
    return float(score) if isinstance(score, (int, float)) and math.isfinite(score) else None


def rank_key(severity, moving, score) -> tuple:
    """Highest first: the severity tier, then the detector's own confidence.

    A calibrated tier already weighs the forklift's motion, so motion is not counted twice there. Without a
    floor calibration every tier is "unknown", and a moving forklift ranks above a parked one before the
    confidence decides (the prototype's "moving" and "parked" tiers).
    """
    tier = ground.SEVERITY_ORDER.get(severity, 0)
    return (tier, 1 if moving and tier == 0 else 0, -1.0 if score is None else float(score))


def candidate_key(event: dict) -> tuple:
    ranking = event.get("ranking") or {}
    return rank_key(ranking.get("severity"), ranking.get("forklift_moving"), confidence(event))


def track(observations, calibration=None) -> tuple:
    """Run the tracker over a recording's sampled frames in time order; returns (tracks by ID, {(time, class, box): track})."""
    tracker = ground.Tracker(calibration)
    where = {}
    for obs in sorted(observations, key=lambda o: float(o["time_s"])):
        detections = [(d["class_name"], float(d.get("confidence", 0)), d["bbox_xyxy"]) for d in obs.get("detections") or []
                      if d.get("class_name") in ("person", "forklift")]
        time_s = round(float(obs["time_s"]), 3)
        for found, index in tracker.update(time_s, detections):
            name, _, box = detections[index]
            where[(time_s, name, box_key(box))] = found
    return {t["id"]: t for t in tracker.tracks}, where


def evidence_frames(events: list) -> list:
    """Observations from the candidates' own frames, for a recording whose sampled frames were not kept."""
    frames = {}
    for event in events:
        for e in (event.get("vision_record") or {}).get("evidence", []):
            if e.get("detections") is not None:
                detections = e["detections"]
            else:
                detections = [d for p in e.get("pairs", []) for d in (
                    {"class_name": "person", "confidence": p.get("confidence", 0), "bbox_xyxy": p["person_bbox"]},
                    {"class_name": "forklift", "confidence": p.get("confidence", 0), "bbox_xyxy": p["forklift_bbox"]})]
            unique = {(d["class_name"], box_key(d["bbox_xyxy"])): d for d in detections}
            frames[round(float(e["time_s"]), 3)] = {"time_s": e["time_s"], "detections": list(unique.values())}
    return [frames[t] for t in sorted(frames)]


def span(event: dict) -> tuple[float, float]:
    record = event.get("vision_record") or {}
    start = float(record.get("start_s", event.get("start", 0)))
    return start, float(record.get("end_s", event.get("end", start)))


def ranking(event: dict, tracks: dict, where: dict, calibration, rule: dict) -> dict:
    """The candidate's ranking record (see the module docstring)."""
    forklifts, motion = [], []
    for e in (event.get("vision_record") or {}).get("evidence", []):
        time_s = round(float(e["time_s"]), 3)
        for pair in e.get("pairs", []):
            forklift = where.get((time_s, "forklift", box_key(pair["forklift_bbox"])))
            person = where.get((time_s, "person", box_key(pair["person_bbox"])))
            if forklift is not None:
                forklifts.append(forklift["id"])
            if forklift is not None and person is not None and calibration is not None:
                found = ground.pair_kinematics(person, forklift, time_s, calibration, rule["window_s"])
                if found:
                    motion.append(found)
    main = Counter(forklifts).most_common(1)[0][0] if forklifts else None
    moved = unit = None
    if main is not None:
        start, end = span(event)
        found = ground.displacement(tracks[main], start - rule["pad_s"], end + rule["pad_s"], calibration is not None)
        if found:
            moved, unit = found
    threshold = rule["moving_m"] if unit == "m" else rule["moving_box_widths"]
    result = {"version": RANKING_VERSION, "forklift_track": main, "forklift_moving": None if moved is None else bool(moved >= threshold),
              "forklift_moved": rounded(moved, 3), "forklift_moved_unit": unit}
    if calibration is None:
        result["severity"] = "unknown"
        return result
    measured = [m for m in motion if m["distance_m"] is not None]
    nearest = min(measured, key=lambda m: m["distance_m"]) if measured else None
    closing = [m["closing_mps"] for m in motion if m["closing_mps"] is not None]
    ttc = [m["ttc_s"] for m in motion if m["ttc_s"] is not None and m["closing_mps"] >= rule["severity_min_closing_mps"]]
    speeds = [m["forklift_speed_mps"] for m in motion if m["forklift_speed_mps"] is not None]
    result.update({"distance_m": rounded(nearest["distance_m"]) if nearest else None,
                   "distance_uncertain": bool(nearest["feet_maybe_hidden"]) if nearest else None,
                   "closing_mps": rounded(max(closing)) if closing else None, "ttc_s": rounded(min(ttc)) if ttc else None,
                   "forklift_speed_mps": rounded(max(speeds)) if speeds else None})
    result["severity"] = ground.severity(result["distance_m"], result["ttc_s"], result["closing_mps"], bool(result["forklift_moving"]),
                                         {k.removeprefix("severity_"): v for k, v in rule.items() if k.startswith("severity_")})
    return result


def peak_forklift(event: dict):
    """The forklift box of the candidate's closest pair at its peak frame (the first frame's, when the peak is not kept)."""
    record = event.get("vision_record") or {}
    evidence = [e for e in record.get("evidence", []) if e.get("pairs")]
    peak = record.get("peak_s", event.get("peak"))
    chosen = next((e for e in evidence if peak is not None and abs(float(e["time_s"]) - float(peak)) < 1e-6), evidence[0] if evidence else None)
    return min(chosen["pairs"], key=lambda p: p.get("gap_person_height_ratio", 0))["forklift_bbox"] if chosen else None


def group(events: list, rule: dict) -> list:
    """Candidates into events (see the module docstring); each event lists its candidates in time order."""
    found = []
    for event in sorted(events, key=lambda e: span(e)[0]):
        mine = event.get("ranking") or {}
        reason = None
        if found:
            last = found[-1]["members"][-1]
            theirs = last.get("ranking") or {}
            a, b = peak_forklift(last), peak_forklift(event)
            if mine.get("forklift_track") is not None and mine.get("forklift_track") == theirs.get("forklift_track"):
                reason = "same-forklift-track"
            elif (mine.get("forklift_moving") is False and theirs.get("forklift_moving") is False and a and b
                  and ground.iou(a, b) >= rule["parked_iou"] and span(event)[0] - span(last)[1] <= rule["parked_gap_s"]):
                reason = "same-parked-forklift"
        if reason:
            found[-1]["members"].append(event)
            found[-1]["joined_by"].append(reason)
        else:
            found.append({"members": [event], "joined_by": []})
    items = []
    for index, entry in enumerate(found):
        members = entry["members"]
        best = max(members, key=lambda e: (candidate_key(e), -span(e)[0]))
        rankings = [e.get("ranking") or {} for e in members]
        item = {"id": f"incident-{index + 1:03d}", "candidates": [e["id"] for e in members], "joined_by": entry["joined_by"],
                "start": min(span(e)[0] for e in members), "end": max(span(e)[1] for e in members), "best": best["id"],
                "severity": max((r.get("severity", "unknown") for r in rankings), key=lambda s: ground.SEVERITY_ORDER.get(s, 0)),
                "forklift_moving": any(r.get("forklift_moving") for r in rankings)}
        if any("distance_m" in r for r in rankings):
            measured = [r for r in rankings if r.get("distance_m") is not None]
            nearest = min(measured, key=lambda r: r["distance_m"]) if measured else None
            closing = [r["closing_mps"] for r in rankings if r.get("closing_mps") is not None]
            ttc = [r["ttc_s"] for r in rankings if r.get("ttc_s") is not None]
            speeds = [r["forklift_speed_mps"] for r in rankings if r.get("forklift_speed_mps") is not None]
            item.update({"distance_m": nearest["distance_m"] if nearest else None,
                         "distance_uncertain": nearest["distance_uncertain"] if nearest else None,
                         "closing_mps": max(closing) if closing else None, "ttc_s": min(ttc) if ttc else None,
                         "forklift_speed_mps": max(speeds) if speeds else None})
        items.append(item)
    return items


def build(events: list, observations, calibration=None, rule: dict | None = None) -> dict:
    """Rank every candidate of one recording (each event gets "ranking", in place) and return the record's event layer.

    observations: the recording's sampled frames ({time_s, detections}), or None when they were not
    kept, in which case the candidates' own frames are tracked. calibration: a ground.Calibration for
    the camera, or None.
    """
    rule = {**RULE, **(rule or {})}
    source = "sampled-frames" if observations is not None else "candidate-frames"
    tracks, where = track(observations if observations is not None else evidence_frames(events), calibration)
    for event in events:
        event["ranking"] = ranking(event, tracks, where, calibration, rule)
    items = group(events, rule)
    return {"version": VERSION, "rule": rule, "tracked": source, "calibrated": calibration is not None,
            "counts": {"candidates": len(events), "events": len(items)}, "items": items}


def problems(record: dict) -> list:
    """What does not hold in a record's event layer: an unknown version, or candidates missing, unknown or listed twice."""
    layer = record.get("incidents") if isinstance(record, dict) else None
    if layer is None:
        return []
    if not isinstance(layer, dict) or layer.get("version") != VERSION or not isinstance(layer.get("items"), list):
        return [f"The record's event layer is not a {VERSION} layer."]
    events = record.get("events") if isinstance(record.get("events"), list) else []
    ids = [e.get("id") for e in events if isinstance(e, dict)]
    seen, found = set(), []
    for item in layer["items"]:
        members = item.get("candidates") if isinstance(item, dict) else None
        if not isinstance(members, list) or not members:
            found.append("An event of the event layer lists no candidates.")
            continue
        for member in members:
            if not isinstance(member, str):
                found.append(f"Event {item.get('id')} lists a candidate that is not an ID: {member!r}.")
                continue
            if member not in ids:
                found.append(f"Event {item.get('id')} lists candidate {member}, which is not in the record.")
            elif member in seen:
                found.append(f"Candidate {member} is listed in more than one event of the event layer.")
            seen.add(member)
    found += [f"Candidate {i} is in no event of the event layer." for i in ids if i not in seen]
    return found
