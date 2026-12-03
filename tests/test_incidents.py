"""The morning list's events: floor calibration, distance and motion (ground.py), grouping and ranking (incidents.py),
the record's event layer and its hash chain, the list itself, and the estimate on the forms.

The footage is a synthetic pinhole camera 6 m up, tilted 40 degrees down, with person and forklift
boxes projected from known floor positions, so every distance and speed has a known answer. The
candidates come from the frozen pair rule and grouping (vision._pairs, compact_vision.group_candidates).
"""
import gzip
import hashlib
import json
import math
from pathlib import Path

import pytest

from test_backend_badge import run_script
from test_scan import Clock, handler, jpeg, make_site, night, record, runtime, scanned  # noqa: F401
from tracebrief import compact_vision, ground, incidents, near_miss, record_chain, scan, server, site_config
from tracebrief.vision import _pairs

ROOT = Path(__file__).resolve().parents[1]
W, H, F = 1920, 1080, 1100.0
TILT = math.radians(40.0)
CAMERA = (0.0, 0.0, 6.0)
AXES = [(1.0, 0.0, 0.0), (0.0, -math.sin(TILT), -math.cos(TILT)), (0.0, math.cos(TILT), -math.sin(TILT))]
RECTANGLE = [(-2.0, 8.0), (2.0, 8.0), (2.0, 14.0), (-2.0, 14.0)]  # a 4 x 6 m taped rectangle on the floor


def pixel(x, y, z=0.0):
    d = (x - CAMERA[0], y - CAMERA[1], z - CAMERA[2])
    xc, yc, zc = (sum(axis[i] * d[i] for i in range(3)) for axis in AXES)
    return F * xc / zc + W / 2, F * yc / zc + H / 2


def box(corners):
    points = [pixel(*c) for c in corners]
    return [round(min(p[0] for p in points), 2), round(min(p[1] for p in points), 2),
            round(max(p[0] for p in points), 2), round(max(p[1] for p in points), 2)]


def forklift(cx, cy, width=1.2, length=2.5, height=2.2):
    """A forklift's box; its near (front) face is at cy - length / 2."""
    return box([(cx + sx * width / 2, cy + sy * length / 2, z) for sx in (-1, 1) for sy in (-1, 1) for z in (0, height)])


def person(x, y, radius=0.25, height=1.75):
    """A person's box with its bottom at the feet's centre."""
    found = box([(x + sx * radius, y + sy * radius, z) for sx in (-1, 1) for sy in (-1, 1) for z in (0, height)])
    found[3] = round(pixel(x, y)[1], 2)
    return found


def block(**extra):
    """The ground block calibrate.html writes for the taped rectangle (without its homography: it is fitted)."""
    return {"image_points": [list(pixel(*p)) for p in RECTANGLE], "world_points": [list(p) for p in RECTANGLE],
            "image_size": [W, H], **extra}


def calibration():
    return ground.Calibration(ground.check_block(block()), W, H)


def det(name, found, confidence=0.9):
    return {"class_name": name, "confidence": confidence, "bbox_xyxy": found}


def frames(seconds, scene):
    return [{"frame_index": t, "time_s": float(t), "detections": scene(t)} for t in seconds]


def candidates(observations, duration=600.0):
    """The frozen pair rule and grouping over the frames, as normalize_vision wraps each candidate."""
    found = []
    for obs in observations:
        obs["proximity_pairs"] = _pairs(obs["detections"], 0.30)
        if obs["proximity_pairs"]:
            found.append({**obs, "image_path": ""})
    raw = compact_vision.group_candidates(found, duration, 2.1, 2)
    return [{"id": f"event-{i + 1:03d}", "start": e["start_s"], "end": e["end_s"], "peak": e["peak_s"], "vision_record": e,
             "detector_confidence": {"score": 0.5 + 0.1 * i}} for i, e in enumerate(raw)]


def drive_by(t):
    """A forklift drives toward the camera at 1 m/s and parks with its front face at 8.75 m; a person stands by twice."""
    found = [det("forklift", forklift(0.0, max(10.0, 24.0 - t)))]
    if 8 <= t <= 13 or 18 <= t <= 22:
        found.append(det("person", person(1.3, 8.0)))
    return found


def parked(t):
    """A parked forklift seen only around three visits (it is hidden in between), people beside it each time."""
    visits = [(100, 103), (140, 143), (260, 263)]
    if any(a <= t <= b for a, b in visits):
        return [det("forklift", forklift(0.0, 10.0)), det("person", person(1.1, 9.0 + 0.05 * (t % 2)))]
    return []


# Floor calibration and geometry

def test_a_homography_fitted_from_four_floor_points_maps_the_floor_back():
    h = ground.fit_homography([pixel(*p) for p in RECTANGLE], RECTANGLE)
    for x, y in [(1.3, 9.7), (-3.0, 12.0), (0.0, 18.0)]:
        back = ground.project(h, *pixel(x, y))
        assert math.dist(back, (x, y)) < 1e-6


def test_the_saved_calibration_fixture_remains_compatible():
    """The block calibrate.html wrote for CAM01 of the prototype's site file, homography included."""
    written = {"image_points": [[412.0, 833.0], [1290.0, 820.0], [1502.0, 1010.0], [210.0, 1032.0]],
               "world_points": [[0.0, 0.0], [4.0, 0.0], [4.0, 6.0], [0.0, 6.0]], "image_size": [1920, 1080],
               "homography": [[-0.004491935093890199, -0.004559652708370962, 5.648867964755775],
                              [-0.0006558340905763705, -0.04429402550200406, 37.16712688848684],
                              [-2.3892722028546348e-05, -0.0023662674029144726, 1.0]],
               "reprojection_rmse_m": 0.0, "forklift_depth_m": 2.0}
    checked = ground.check_block(written)
    assert checked["homography"] == written["homography"] and checked["reprojection_rmse_m"] < 0.001
    assert checked["image_size"] == [1920, 1080] and checked["forklift_depth_m"] == 2.0
    fitted = ground.check_block({k: v for k, v in written.items() if k != "homography"})["homography"]
    assert all(abs(a - b) < 1e-6 * max(1.0, abs(a)) for ra, rb in zip(fitted, written["homography"]) for a, b in zip(ra, rb))


@pytest.mark.parametrize("change, message", [
    ({"image_points": [[0, 0], [10, 0], [10, 10]], "world_points": [[0, 0], [1, 0], [1, 1]]}, "at least 4"),
    ({"world_points": [[0, 0], [1, 0], [1, 1]]}, "same points"),
    ({"image_points": [[0, 0], [10, 0], [10, 10], ["x", 10]]}, "not a number"),
    ({"image_points": [[0, 0], [10, 0], [10, 10], [float("nan"), 10]]}, "finite"),
    ({"homography": [[1, 0, 0], [0, 1, 0]]}, "3 x 3"),
    ({"homography": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}, "does not map"),
    ({"forklift_depth_m": 0}, "forklift_depth_m"),
    ({"image_size": [0, 1080]}, "image_size"),
    ({"image_points": [[0, 0], [10, 10], [20, 20], [30, 30]]}, "homography"),
])
def test_a_wrong_ground_block_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        ground.check_block({**block(), **change})


def test_a_person_one_metre_in_front_of_the_forklift_measures_about_one_metre():
    front = 14.0 - 1.25
    distance = calibration().distance(person(0.0, front - 1.0), forklift(0.0, 14.0))
    assert distance == pytest.approx(1.0, abs=0.3)


def test_boxes_in_another_resolution_are_scaled_to_the_calibrated_frame():
    """A calibration clicked on a 1920 x 1080 still applies to a 960 x 540 recording of the same camera."""
    half = ground.Calibration(ground.check_block(block()), W / 2, H / 2)
    shrink = lambda b: [v / 2 for v in b]
    assert half.distance(shrink(person(0.0, 11.75)), shrink(forklift(0.0, 14.0))) == pytest.approx(
        calibration().distance(person(0.0, 11.75), forklift(0.0, 14.0)), abs=1e-6)


def test_no_distance_without_a_visible_floor_contact_and_hidden_feet_are_marked():
    c = calibration()
    assert c.distance([900, 700, 960, H], forklift(0.0, 14.0)) is None  # the person's box touches the bottom edge
    fork = forklift(0.0, 10.0)
    behind = [fork[0] + 20, fork[1] + 30, fork[0] + 80, fork[3] - 40]  # ends inside the forklift's box
    assert ground.feet_maybe_hidden(behind, fork) and not ground.feet_maybe_hidden(person(1.3, 8.0), fork)


def test_speed_closing_speed_and_time_to_contact_of_a_forklift_driving_at_one_and_a_half_metres_per_second():
    c = calibration()
    tracker = ground.Tracker(c)
    standing = person(0.0, 9.0)
    for t in range(5):
        tracker.update(float(t), [("forklift", 0.9, forklift(0.0, 20.0 - 1.5 * t)), ("person", 0.9, standing)])
    fork = next(t for t in tracker.tracks if t["cls"] == "forklift")
    walker = next(t for t in tracker.tracks if t["cls"] == "person")
    found = ground.pair_kinematics(walker, fork, 4.0, c, 2.0)
    assert found["forklift_speed_mps"] == pytest.approx(1.5, abs=0.05) and found["closing_mps"] == pytest.approx(1.5, abs=0.05)
    assert found["ttc_s"] == pytest.approx(found["distance_m"] / found["closing_mps"])
    assert found["distance_m"] == pytest.approx(20.0 - 6.0 - 1.25 - 9.0, abs=0.3)


def test_severity_is_a_ranking_tier():
    assert ground.severity(None, None, None, True) == "unknown"
    assert ground.severity(1.0, None, 0.0, True) == "high"
    assert ground.severity(4.0, 1.5, 1.0, True) == "high"
    assert ground.severity(2.0, None, 0.0, False) == "medium"
    assert ground.severity(1.0, None, 0.0, False) == "medium"  # a parked forklift is never "high" by distance alone
    assert ground.severity(5.0, None, 0.0, False) == "low"


# Grouping and ranking

def test_ranking_uses_both_tracks_when_person_and_forklift_boxes_round_the_same(monkeypatch):
    fork = forklift(0.0, 10.0)
    walker = [round(coordinate, 1) for coordinate in fork]
    observations = frames(range(2), lambda t: [det("person", walker), det("forklift", fork)])
    events = candidates(observations)
    assert len(events) == 1
    c = calibration()
    tracks, where = incidents.track(observations, c)
    paired = []
    pair_kinematics = ground.pair_kinematics

    def measure(person_track, forklift_track, *args):
        paired.append((person_track["cls"], forklift_track["cls"]))
        return pair_kinematics(person_track, forklift_track, *args)

    monkeypatch.setattr(ground, "pair_kinematics", measure)
    ranking = incidents.ranking(events[0], tracks, where, c, incidents.RULE)
    assert tracks[ranking["forklift_track"]]["cls"] == "forklift"
    assert paired and set(paired) == {("person", "forklift")}


def test_repeated_candidates_of_one_followed_forklift_are_one_event():
    observations = frames(range(40), drive_by)
    events = candidates(observations)
    assert len(events) == 2  # the frozen rule's candidates are unchanged
    layer = incidents.build(events, observations, calibration())
    assert layer["counts"] == {"candidates": 2, "events": 1}
    item = layer["items"][0]
    assert item["candidates"] == ["event-001", "event-002"] and item["joined_by"] == ["same-forklift-track"]
    first, second = (e["ranking"] for e in events)
    assert first["forklift_moving"] is True and second["forklift_moving"] is False and first["forklift_track"] == second["forklift_track"]
    assert first["closing_mps"] == pytest.approx(0.94, abs=0.05) and first["ttc_s"] == pytest.approx(2.4, abs=0.2)
    assert second["distance_m"] == pytest.approx(math.hypot(1.3 - 0.6, 8.75 - 8.0), abs=0.15)  # parked, 0.7 m aside, 0.75 m in front
    assert item["distance_m"] == second["distance_m"] and item["forklift_moving"] is True and item["severity"] == "medium"


def test_a_parked_forklift_in_the_same_place_is_one_event_within_60_seconds_only():
    observations = frames(range(300), parked)
    events = candidates(observations)
    assert len(events) == 3
    layer = incidents.build(events, observations, calibration())
    assert [i["candidates"] for i in layer["items"]] == [["event-001", "event-002"], ["event-003"]]
    assert layer["items"][0]["joined_by"] == ["same-parked-forklift"]
    assert len({e["ranking"]["forklift_track"] for e in events}) == 3  # it was not followed in between
    assert all(e["ranking"]["forklift_moving"] is False for e in events)


def test_moving_only_never_filters_every_candidate_stays_in_an_event():
    observations = frames(range(300), parked)
    events = candidates(observations)
    layer = incidents.build(events, observations, calibration())
    assert sorted(c for i in layer["items"] for c in i["candidates"]) == [e["id"] for e in events]
    assert incidents.problems({"events": events, "incidents": layer}) == []


def test_without_a_calibration_there_is_no_distance_and_motion_ranks_in_box_widths():
    observations = frames(range(40), drive_by)
    events = candidates(observations)
    layer = incidents.build(events, observations, None)
    assert layer["calibrated"] is False and len(layer["items"]) == 1
    for event in events:
        assert event["ranking"]["severity"] == "unknown" and event["ranking"]["forklift_moved_unit"] == "box_widths"
        assert not set(event["ranking"]) & {"distance_m", "closing_mps", "ttc_s", "forklift_speed_mps"}
    assert "distance_m" not in layer["items"][0]
    assert incidents.candidate_key(events[0]) > incidents.candidate_key(events[1])  # the moving forklift first


def test_without_the_sampled_frames_the_candidates_own_frames_are_tracked():
    observations = frames(range(40), drive_by)
    events = candidates(observations)
    layer = incidents.build(events, None, calibration())
    assert layer["tracked"] == "candidate-frames" and len(layer["items"]) == 2  # nothing to follow the forklift between them


def test_the_ranking_orders_by_severity_then_detector_confidence():
    assert incidents.rank_key("high", False, 0.1) > incidents.rank_key("medium", True, 0.99)
    assert incidents.rank_key("medium", False, 0.99) > incidents.rank_key("medium", True, 0.1)  # motion is in the tier already
    assert incidents.rank_key("unknown", True, 0.1) > incidents.rank_key("unknown", False, 0.99)
    assert incidents.rank_key("unknown", None, 0.5) > incidents.rank_key("unknown", None, None)


# The record: the event layer under the hash chain

def test_a_record_made_before_the_event_layer_still_verifies():
    old = record_chain.loads((ROOT / "tests" / "fixtures" / "record-scan-chain-v1.json").read_text(encoding="utf-8"))
    assert "incidents" not in old and all("ranking" not in e for e in old["events"])
    assert record_chain.verify(old, frames=None)["ok"]


def scanned_raw(directory: Path, video: Path, observations: list) -> dict:
    """A scan record for the observations: the frozen rule's candidates, their kept frames, the saved observations."""
    vision = directory / "vision"
    found = []
    for obs in observations:
        obs["proximity_pairs"] = _pairs(obs["detections"], 0.30)
        if obs["proximity_pairs"]:
            index = obs["frame_index"]
            found.append({**obs, "image_path": str(jpeg(vision / f"frame_{index:06d}.jpg", shade=200)),
                          "source_image": str(jpeg(vision / f"source_{index:06d}.jpg", (96, 54), 40 + index % 100))})
    events = compact_vision.group_candidates(found, 600.0, 2.1, 2)
    extras = {o["time_s"]: {k: o[k] for k in ("source_image", "detections")} for o in found}
    for event in events:
        for evidence in event["evidence"]:
            evidence.update(extras[evidence["time_s"]])
    vision.mkdir(parents=True, exist_ok=True)
    with gzip.open(vision / "observations.ndjson.gz", "wt", encoding="utf-8") as handle:
        for obs in observations:
            handle.write(json.dumps({k: obs[k] for k in ("frame_index", "time_s", "detections", "proximity_pairs")}) + "\n")
    return {"schema_version": "1.0", "video": {"path": str(video), "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                                               "duration_s": 600.0, "fps": 30.0, "width": W, "height": H},
            "model": {"id": "YOLOX-tiny-warehouse-person-forklift", "backend": "YOLOX ONNXRuntime CPU"}, "settings": {"sample_fps": 1.0},
            "observations_file": "observations.ndjson.gz", "observations_count": len(observations), "events": events,
            "timing": {"wall_s": 1.0, "sampled_frames": len(observations)}, "sampling": {"mode": "keyframes", "hwaccel": None},
            "warnings": ["Sampling may miss short events."]}


@pytest.fixture
def ranked(scanned, tmp_path, monkeypatch):
    """Scan one recording of a calibrated camera: the drive-by, then the parked forklift's visits."""
    _, row, _ = scanned
    site = make_site(tmp_path, cameras={"CAM01": {"name": "Dock 1 east", "zone": "Loading dock", "ground": block()},
                                        "CAM02": {"name": "Aisle 3", "zone": "Racking"}})
    scene = lambda t: drive_by(t) if t < 60 else parked(t)
    monkeypatch.setattr(scan, "detect", lambda job_id, path, directory, *args, **kwargs: scanned_raw(directory, path, frames(range(300), scene)))
    monkeypatch.setattr(server, "visual_check", lambda event, *args, make_crop=None: {"status": "unavailable", "reason": "test"})
    summary = scan.process_file("abcdefabcdefabcd", row, site)
    return site, row, summary, server.read_job("abcdefabcdefabcd")["result"]


def exported(job_id="abcdefabcdefabcd"):
    request = handler(f"/api/jobs/{job_id}/export?format=json")
    request.do_GET()
    return json.loads(request.wfile.getvalue().decode("utf-8"))


def test_a_scanned_recording_gets_an_event_layer_that_the_chain_covers(ranked):
    site, row, summary, result = ranked
    layer = result["incidents"]
    assert summary["candidates"] == 5 and summary["stats"]["events"] == 3
    assert layer["version"] == incidents.VERSION and layer["calibrated"] and layer["tracked"] == "sampled-frames"
    assert [i["candidates"] for i in layer["items"]] == [["event-001", "event-002"], ["event-003", "event-004"], ["event-005"]]
    assert layer["ground"]["camera"] == "CAM01" and len(layer["implementation"]["ground_sha256"]) == 64
    assert all(e["ranking"]["version"] == incidents.RANKING_VERSION and e["ranking"]["distance_m"] is not None for e in result["events"])
    record = exported()
    assert record_chain.verify(record)["ok"]
    without = {k: v for k, v in record.items() if k != "incidents"}
    assert record_chain.header_sha256(record) != record_chain.header_sha256(without)  # the layer is part of the anchored header


@pytest.mark.parametrize("edit, blamed", [
    (lambda r: r["incidents"]["items"][0].update(severity="high"), "header"),
    (lambda r: r["incidents"]["items"][0]["candidates"].pop(), "header"),
    (lambda r: r["events"][0]["ranking"].update(distance_m=0.2), "Candidate event-001 differs"),
    (lambda r: r.pop("incidents"), "header"),
])
def test_an_edited_event_layer_or_ranking_does_not_verify(ranked, edit, blamed):
    record = exported()
    edit(record)
    report = record_chain.verify(record, frames=None)
    assert not report["ok"] and blamed in report["broken"]["reason"]


@pytest.mark.parametrize("member", [{}, [], None, 3])
def test_a_layer_member_that_is_not_an_id_is_reported_not_raised(ranked, member):
    record = exported()
    record["incidents"]["items"][0]["candidates"][0] = member
    report = record_chain.verify(record, frames=None)
    assert not report["ok"] and any("not an ID" in p["reason"] for p in report["problems"])


def test_a_layer_that_misses_or_repeats_a_candidate_is_reported_even_when_hashed(ranked):
    """A writer that got the layer wrong is caught by the consistency check, not only by the hashes."""
    record = exported()
    record["incidents"]["items"][1]["candidates"] = ["event-003", "event-001"]
    record_chain.start(record, "2026-11-05T00:00:00+00:00")
    record.pop("record_head", None)
    reasons = [p["reason"] for p in record_chain.verify(record, frames=None)["problems"]]
    assert any("event-001 is listed in more than one event" in r for r in reasons)
    assert any("event-004 is in no event" in r for r in reasons)


# The morning list

def test_the_morning_list_has_one_row_per_event_with_its_candidates_under_it(ranked, runtime, tmp_path):
    site, row, _, _ = ranked
    scanner = scan.Scanner(site, runtime)
    scanner.update(scanner.rows()[0]["id"], state="done", job_id="abcdefabcdefabcd", duration=600.0, processing_s=1.0)
    data = scanner.candidates()
    assert data["summary"]["counts"]["total"] == 5 and data["summary"]["events"] == 3 and len(data["candidates"]) == 5
    rows = data["events"]
    assert [r["candidate_count"] for r in rows] == [2, 2, 1] and all(r["calibrated"] for r in rows)
    first = rows[0]
    assert first["severity"] == "medium" and first["forklift_moving"] is True  # same tier and score: the earliest first
    assert [c["event"] for c in first["candidates"]] == ["event-001", "event-002"]
    assert first["url"] == f"/?review=abcdefabcdefabcd&candidate={first['best']}" and first["distance_m"] is not None
    assert {c["incident"] for c in data["candidates"]} == {r["id"] for r in rows}
    assert [r["id"] for r in scanner.candidates(sort="time")["events"]] == [r["id"] for r in sorted(rows, key=lambda r: r["time"])]


def test_the_morning_list_from_records_made_before_the_event_layer_shows_each_candidate_alone(night):
    data = night.candidates()
    assert len(data["events"]) == len(data["candidates"]) == 3 and data["summary"]["events"] == 3
    assert all(r["candidate_count"] == 1 and not r["grouped"] and not r["calibrated"] for r in data["events"])
    assert all("distance_m" not in r and "distance_m" not in c for r in data["events"] for c in r["candidates"])


def test_the_morning_list_groups_by_the_layer_and_filters_candidates_within_events(night):
    row = night.rows("camera = 'CAM01'")[0]
    job = server.read_job(row["job_id"])
    events = job["result"]["events"]
    events[1]["ranking"] = {"version": incidents.RANKING_VERSION, "forklift_track": "f1", "forklift_moving": True, "severity": "unknown"}
    job["result"]["incidents"] = {"version": incidents.VERSION, "items": [
        {"id": "incident-001", "candidates": ["event-001", "event-002"], "joined_by": ["same-forklift-track"]}]}
    server.write_json(server.job_path(row["job_id"]), job)
    data = night.candidates()
    assert len(data["candidates"]) == 3 and data["summary"]["events"] == 2
    merged = data["events"][0]
    assert merged["candidate_count"] == 2 and merged["best"] == "event-002"  # the moving forklift's candidate is shown
    assert merged["thumbnail"].endswith("event-002-look.jpg") and merged["url"].endswith("candidate=event-002")
    assert merged["verdict"] == "check-suggested"
    assert merged["verdicts"] == {"confirmed": 1, "check-suggested": 1, "unavailable": 0}
    assert "distance_m" not in merged  # no floor calibration: no distance, closing speed or TTC
    only = night.candidates(verdict_filter="check-suggested")["events"]
    assert [(r["candidate_count"], r["candidates_total"]) for r in only] == [(1, 2)]


def test_the_page_offers_severity_first_and_the_calibration_tool(monkeypatch):
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    overnight = page[page.index('id="filter-sort"'):page.index("</select>", page.index('id="filter-sort"'))]
    assert overnight.index('value="severity"') < overnight.index('value="confidence"')
    assert 'href="/static/tools/calibrate.html"' in page
    request = handler("/static/tools/calibrate.html")
    sent = []
    request.send_file = lambda path: sent.append(path)
    request.do_GET()
    assert sent and sent[0].name == "calibrate.html" and "Nothing leaves this page" in sent[0].read_text(encoding="utf-8")
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    assert "groundParts" in script and "'distance_m' in entry" in script  # shown only with a calibration


@pytest.mark.parametrize("change", ["point", "width", "mode", "depth", "camera", "image", "coordinate"])
def test_calibration_changes_require_a_new_fit(change):
    page = (ROOT / "web" / "tools" / "calibrate.html").read_text(encoding="utf-8")
    run_script("""
const fields = ['copy', 'save', 'measure'].map(byId);
const canvas = byId('cv');
byId('file').onchange({target: {files: [{}]}});
const corners = [[10, 10], [90, 10], [90, 90], [10, 90]];
for (const [clientX, clientY] of corners) canvas.listeners.click({clientX, clientY});
if (CHANGE === 'coordinate') {
  byId('mode').value = 'free';
  byId('mode').onchange();
  coordinates.forEach((input, i) => { input.value = String(corners[i >> 1][i % 2] / 10); });
  coordinates.forEach(input => (input.oninput || input.onchange)());
}
byId('fit').onclick();
assert.ok(JSON.parse(byId('out').textContent).CAM01.ground.homography);
assert.ok(fields.every(button => !button.disabled));
byId('measure').onclick();
if (CHANGE === 'point') canvas.listeners.contextmenu({preventDefault() {}});
else if (CHANGE === 'image') byId('file').onchange({target: {files: [{}]}});
else if (CHANGE === 'coordinate') {
  coordinates[0].value = '3';
  (coordinates[0].oninput || coordinates[0].onchange)();
} else {
  const input = byId({width: 'W', mode: 'mode', depth: 'depth', camera: 'cam'}[CHANGE]);
  input.value = {width: '5', mode: 'free', depth: '3', camera: 'CAM02'}[CHANGE];
  (input.oninput || input.onchange || (() => {}))();
}
if (CHANGE === 'point') byId('fit').onclick();
assert.equal(byId('out').textContent, '');
assert.ok(fields.every(button => button.disabled));
assert.match(byId('hint').textContent, /placing calibration points/);
""", script=page.split("<script>", 1)[1].split("</script>", 1)[0], setup=f"const CHANGE = {json.dumps(change)};" + """
const coordinates = Array.from({length: 8}, (_, i) => ({dataset: {i: i >> 1, k: i % 2 ? 'Y' : 'X'}}));
const body = node();
body.querySelectorAll = () => byId('mode').value === 'free' ? coordinates : [];
document.querySelector = () => body;
byId('cv').getContext = () => new Proxy({}, {get: () => () => {}});
byId('cv').getBoundingClientRect = () => ({left: 0, top: 0, width: 100, height: 100});
for (const [id, value] of Object.entries({mode: 'rect', W: '4', L: '6', cam: 'CAM01', depth: '2'})) byId(id).value = value;
globalThis.Image = class {
  naturalWidth = 100;
  naturalHeight = 100;
  set src(value) { this.onload(); }
};
URL.createObjectURL = () => 'blob:still';
""")


# The site file and the forms

def test_the_site_file_checks_each_camera_floor_calibration(tmp_path):
    path = tmp_path / "site.json"
    path.write_text(json.dumps({"watch": "nvr", "cameras": {"CAM01": {"name": "Dock", "ground": block()}, "CAM02": "Aisle"}}), encoding="utf-8")
    site = site_config.load(path)
    assert len(site["cameras"]["CAM01"]["ground"]["homography"]) == 3
    shown = site_config.public(site)["cameras"]
    assert shown["CAM01"]["calibrated"] is True and shown["CAM02"]["calibrated"] is False
    assert "homography" not in json.dumps(site_config.public(site))
    path.write_text(json.dumps({"watch": "nvr", "cameras": {"CAM01": {"ground": {"image_points": [[0, 0]], "world_points": [[0, 0]]}}}}),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="cameras.CAM01.ground"):
        site_config.load(path)


def form_event(ranking=None):
    event = {"id": "event-001", "start": 1.0, "end": 6.0, "status": "draft", "title": "Interaction awaiting review", "summary": "",
             "observations": [], "uncertainties": [], "review_questions": [], "notes": "", "history": []}
    if ranking:
        event["ranking"] = ranking
    return event


def form_result(event):
    return {"id": "abcdefabcdefabcd", "title": "Dock", "source_label": "NVR", "source_sha256": "a" * 64, "generated_at": "2026-11-05T00:00:00+00:00",
            "hardware_label": "Host CPU", "events": [event]}


def test_the_forms_print_the_estimate_only_for_a_calibrated_camera():
    calibrated = {"version": "ranking-v1", "forklift_moving": True, "severity": "high", "distance_m": 1.24, "distance_uncertain": False,
                  "closing_mps": 0.8, "ttc_s": 1.55, "forklift_speed_mps": 1.0}
    zh = near_miss.form_html(form_result(form_event(calibrated)), "zh")
    assert "估計距離（影像推算）" in zh and "約 1.2 公尺" in zh and "不是實際量測" in zh
    assert "堆高機朝向人員的速度約 0.8 公尺／秒" in zh and "預估接觸時間" not in zh
    en = near_miss.form_html(form_result(form_event({**calibrated, "distance_uncertain": True})), "en")
    assert "approx. 1.2 m (uncertain: the feet may be hidden)" in en
    assert "Forklift speed toward person approx. 0.8 m/s" in en and "time to contact" not in en
    report = server.export_html(form_result(form_event(calibrated)))
    assert "Estimated distance (from the image): approx. 1.2 m" in report and "a ranking hint, not a measurement" in report
    plain = {"version": "ranking-v1", "forklift_moving": True, "forklift_moved": 1.2, "forklift_moved_unit": "box_widths", "severity": "unknown"}
    for event in (form_event(), form_event(plain)):
        assert "估計距離" not in near_miss.form_html(form_result(event), "zh")
        assert "Estimated distance" not in near_miss.form_html(form_result(event), "en")
        assert "Estimated distance" not in server.export_html(form_result(event))
