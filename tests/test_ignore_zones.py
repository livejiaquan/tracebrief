"""Ignore zones (a site decision) and "never moved all night" suggestions (ignore_zones.py).

Synthetic boxes only: a fixed machine the detector keeps calling a forklift, flickering in and out;
a forklift that drives the same route all night; a forklift parked for a while; a worker beside them.
The frozen pair rule and grouping are untouched: a zone only removes detections before them.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path
import random

import pytest

from conftest import needs_ffmpeg
from test_backend_badge import run_script
from test_scan import Clock, handler, jpeg, make_site, record, runtime, scan_record, scanned  # noqa: F401
from tracebrief import ignore_zones, record_chain, scan, scan_detect, server, site_config
from tracebrief.vision import _pairs

ROOT = Path(__file__).resolve().parents[1]
W, H = 1920, 1080
MACHINE = [800.0, 70.0, 980.0, 310.0]  # where the fixed "forklift" stands
ZONE = {"label": "Coil feeder", "scope": "forklift", "image_size": [W, H],
        "points": [[780, 50], [1000, 50], [1000, 330], [780, 330]]}


def forklift(box, confidence=0.3):
    return {"class_name": "forklift", "confidence": confidence, "bbox_xyxy": list(box)}


def person(box, confidence=0.8):
    return {"class_name": "person", "confidence": confidence, "bbox_xyxy": list(box)}


# The site file

def test_zones_are_checked_and_kept_as_the_site_file_holds_them():
    zones = ignore_zones.check([{**ZONE, "points": [[780, 50], [1000, 50.5], [1000, 330]], "note": "seen every night"}], "cameras.CAM01.ignore")
    assert zones == [{"label": "Coil feeder", "scope": "forklift", "points": [[780.0, 50.0], [1000.0, 50.5], [1000.0, 330.0]],
                      "image_size": [W, H], "note": "seen every night"}]
    assert ignore_zones.check(None, "x") == [] and ignore_zones.check([], "x") == []


@pytest.mark.parametrize("change, message", [
    ({"label": " "}, "needs a label"),
    ({"scope": "truck"}, "scope must be one of forklift, person, both"),
    ({"points": [[0, 0], [10, 10]]}, "3 to 64"),
    ({"points": [[0, 0], [10, 10], [20, 20]]}, "no area"),
    ({"points": [[0, 0], [10, 0], [10, float("nan")]]}, "pairs of numbers"),
    ({"points": [[0, 0], [3000, 0], [10, 10]]}, "outside its 1920 x 1080 image"),
    ({"image_size": None}, "image_size"),
])
def test_a_bad_zone_is_refused_naming_it(change, message):
    with pytest.raises(ValueError, match=message):
        ignore_zones.check([ZONE, {**ZONE, **change}], "cameras.CAM01.ignore")
    with pytest.raises(ValueError, match=r"cameras\.CAM01\.ignore\[1\]"):
        ignore_zones.check([ZONE, {**ZONE, **change}], "cameras.CAM01.ignore")


def test_the_site_file_carries_zones_per_camera_and_refuses_a_bad_one(tmp_path):
    site = make_site(tmp_path, cameras={"CAM01": {"name": "Press line", "ignore": [ZONE]}, "CAM02": "Aisle"})
    assert site["cameras"]["CAM01"]["ignore"][0]["label"] == "Coil feeder" and site["cameras"]["CAM02"]["ignore"] == []
    assert site_config.public(site)["cameras"]["CAM01"]["ignore"][0]["scope"] == "forklift"
    with pytest.raises(ValueError, match=r"cameras\.CAM01\.ignore\[0\]"):
        make_site(tmp_path, cameras={"CAM01": {"ignore": [{**ZONE, "label": ""}]}})


def test_set_ignore_changes_only_that_camera_and_leaves_a_refused_change_unwritten(tmp_path):
    site = make_site(tmp_path, cameras={"CAM01": {"name": "Press line", "zone": "Floor"}}, note_for_people="kept")
    path = Path(site["file"])
    updated = site_config.set_ignore(path, "CAM01", [ZONE])
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["cameras"]["CAM01"] == {"name": "Press line", "zone": "Floor", "ignore": [ignore_zones.check([ZONE], "x")[0]]}
    assert saved["note_for_people"] == "kept" and updated["id"] == site["id"] and updated["cameras"]["CAM01"]["ignore"]
    before = path.read_bytes()
    with pytest.raises(ValueError):
        site_config.set_ignore(path, "CAM01", [{**ZONE, "scope": "everything"}])
    assert path.read_bytes() == before and not path.with_name(path.name + ".tmp").exists()
    site_config.set_ignore(path, "CAM01", [])
    assert "ignore" not in json.loads(path.read_text(encoding="utf-8"))["cameras"]["CAM01"]


# The rule: footprint inside, and at least half of the box

def polygons(zones=(ZONE,), width=W, height=H):
    return ignore_zones.scaled(ignore_zones.check(list(zones), "x"), width, height)


def test_a_machine_box_in_its_zone_is_dropped_before_the_pair_rule():
    worker = person([990, 150, 1040, 330])
    kept, dropped = ignore_zones.split([worker, forklift(MACHINE)], polygons())
    assert kept == [worker] and dropped[0]["zone_label"] == "Coil feeder" and dropped[0]["zone"] == 0
    assert _pairs([worker, forklift(MACHINE)], 0.30) and not _pairs(kept, 0.30)  # the pair is never made


@pytest.mark.parametrize("box, kept", [
    (MACHINE, False),                        # the machine itself
    ([810, 80, 990, 320], False),            # jitter of a few pixels
    ([700, 200, 1100, 700], True),           # a real forklift in front of the machine: it stands on the floor below the zone
    ([600, 60, 900, 320], True),             # footprint inside but less than half of the box inside
    ([960, 200, 1300, 320], True),           # footprint outside
])
def test_the_footprint_and_half_of_the_box_decide(box, kept):
    found, _ = ignore_zones.split([forklift(box)], polygons())
    assert bool(found) is kept


def test_a_zone_applies_only_to_its_classes():
    worker = person([820, 100, 880, 320])
    for scope, survivors in (("forklift", ["person"]), ("person", ["forklift"]), ("both", [])):
        kept, _ = ignore_zones.split([worker, forklift(MACHINE)], polygons([{**ZONE, "scope": scope}]))
        assert [d["class_name"] for d in kept] == survivors


def test_a_zone_drawn_on_a_smaller_still_is_scaled_to_the_video():
    small = {**ZONE, "image_size": [960, 540], "points": [[390, 25], [500, 25], [500, 165], [390, 165]]}
    assert not ignore_zones.split([forklift(MACHINE)], polygons([small]))[0]
    assert ignore_zones.split([forklift([400, 35, 490, 155])], polygons([small], 960, 540))[1]


def test_geometry_of_concave_zones():
    l_shape = [[0, 0], [100, 0], [100, 40], [40, 40], [40, 100], [0, 100]]
    assert ignore_zones.inside((20, 80), l_shape) and not ignore_zones.inside((80, 80), l_shape)
    assert ignore_zones.inside((100, 20), l_shape)  # on an edge
    assert math.isclose(ignore_zones.box_inside([0, 0, 100, 100], l_shape), 0.64)
    assert ignore_zones.box_inside([200, 200, 300, 300], l_shape) == 0.0


# The scan: zones before the pair rule, counted, recorded and hashed

class Machine:
    """A stand-in detector: the fixed machine always, and a worker beside it from 2 s to 9 s."""

    def __init__(self, output_dir, **extra):
        from test_scan_detect import compact_settings
        self.cfg = scan_detect.check_settings(compact_settings(output_dir=str(output_dir), **extra))
        self.batch, self.load_s, self.inference_s = 1, 0.0, 0.0
        self.record = {"id": "stand-in", "backend": "test", "sha256": "0" * 64}
        self.time = 0

    def __call__(self, images):
        found = []
        for image in images:
            h, w = image.shape[:2]
            scale = w / W
            box = lambda b: [round(v * scale, 2) for v in b]
            frame = [forklift(box(MACHINE))]
            if 2 <= self.time <= 9:
                frame.append(person(box([985, 150, 1035, 330])))
            found.append(frame)
            self.time += 1
        return found


@pytest.fixture
def clip(tmp_path):
    pytest.importorskip("numpy"); pytest.importorskip("cv2")
    from conftest import make_video
    return make_video(tmp_path / "CAM01_20261104_221500.mkv", [90] * 120)


@needs_ffmpeg
def test_the_scan_drops_ignored_detections_before_pairing_and_counts_them(clip, tmp_path):
    from test_scan_detect import decode_plan
    plain = scan_detect.analyze_file(clip, {}, decode_plan(clip), Machine(tmp_path / "plain"))
    assert len(plain["events"]) == 1 and "ignore" not in plain
    size = plain["video"]["width"], plain["video"]["height"]
    zone = {**ZONE, "image_size": [W, H]}
    masked = scan_detect.analyze_file(clip, {}, decode_plan(clip), Machine(tmp_path / "masked"),
                                      {"camera": "CAM01", "zones": ignore_zones.check([zone], "x")})
    assert masked["events"] == []
    block = masked["ignore"]
    assert block["version"] == ignore_zones.VERSION and block["camera"] == "CAM01" and block["video_size"] == list(size)
    assert block["dropped"] == {"forklift": 12, "person": 0, "frames": 12} and block["by_zone"][0]["dropped"] == 12
    assert block["zones_sha256"] == ignore_zones.digest(block["zones"]) and "supervisor" in block["decided_by"]
    observations = [json.loads(line) for line in gzip.open(tmp_path / "masked" / scan_detect.OBSERVATIONS)]
    assert all(o["proximity_pairs"] == [] and [d["class_name"] for d in o["ignored"]] == ["forklift"] for o in observations)
    assert all(d["class_name"] == "person" for o in observations for d in o["detections"])
    # A checkpoint made without zones is not resumed with them (and the other way round).
    zones = {"camera": "CAM01", "zones": ignore_zones.check([zone], "x")}
    assert scan_detect.settings_digest({}, {"mode": "all", "sample_fps": 1.0}) != \
        scan_detect.settings_digest({}, {"mode": "all", "sample_fps": 1.0}, zones)
    assert scan_detect.settings_digest({}, {"mode": "all", "sample_fps": 1.0}, {"camera": "CAM01", "zones": []}) == \
        scan_detect.settings_digest({}, {"mode": "all", "sample_fps": 1.0})


def zoned_detect(seen):
    """scan.detect with zones applied the way scan_detect does: the camera's zones arrive as `ignore`."""
    def detect(job_id, path, directory, settings, site, label, device, ignore=None):
        seen.append(ignore)
        raw = scan_record(directory / "vision", path)
        if ignore:
            counts = ignore_zones.new_counts()
            ignore_zones.count(counts, [{**forklift(MACHINE), "zone": 0, "zone_label": "Coil feeder"}] * 3)
            raw["ignore"] = ignore_zones.record(ignore["camera"], ignore["zones"], counts, 64, 48)
        return raw
    return detect


def test_a_camera_s_zones_reach_the_detector_and_the_hashed_record(scanned, tmp_path, monkeypatch):
    _, row, requests = scanned
    site = make_site(tmp_path, cameras={"CAM01": {"name": "Dock 1 east", "ignore": [ZONE]}, "CAM02": "Aisle 3"})
    # The CPU worker's request carries the zones; the saved detection is keyed to them.
    job = scan.file_job("abcdefabcdefabcd", row, site)
    assert job["ignore"] == {"camera": "CAM01", "zones": site["cameras"]["CAM01"]["ignore"]}
    raw = scan.detect("abcdefabcdefabcd", job["path"], job["directory"], job["settings"], site, "t", None, ignore=job["ignore"])
    assert requests[-1][1]["ignore"] == job["ignore"] and raw["cache_key"] == scan.detection_key(job["path"], job["settings"], site, None, job["ignore"])
    plain = scan.detection_key(job["path"], job["settings"], site, None)
    assert scan.detection_key(job["path"], job["settings"], site, None, job["ignore"]) != plain
    assert scan.detection_key(job["path"], job["settings"], site, None, None) == plain
    # The finished record has the block in its anchored header; the queue keeps the counts.
    seen = []
    monkeypatch.setattr(scan, "detect", zoned_detect(seen))
    monkeypatch.setattr(server, "visual_check", lambda event, *args, make_crop=None: {"status": "unavailable", "reason": "test"})
    summary = scan.process_file("abcdefabcdefabcd", row, site)
    assert seen == [job["ignore"]] and summary["stats"]["ignored"] == {"forklift": 3, "person": 0, "frames": 1}
    result = server.read_job("abcdefabcdefabcd")["result"]
    assert result["ignore"]["zones"][0]["label"] == "Coil feeder"
    request = handler("/api/jobs/abcdefabcdefabcd/export?format=json")
    request.do_GET()
    exported = json.loads(request.wfile.getvalue().decode("utf-8"))
    assert record_chain.verify(exported, frames=None)["ok"]
    without = {k: v for k, v in exported.items() if k != "ignore"}
    assert record_chain.header_sha256(exported) != record_chain.header_sha256(without)
    for edit in (lambda r: r["ignore"]["dropped"].update(forklift=0), lambda r: r["ignore"]["zones"].clear(), lambda r: r.pop("ignore")):
        changed = json.loads(json.dumps(exported))
        edit(changed)
        report = record_chain.verify(changed, frames=None)
        assert not report["ok"] and "header" in report["broken"]["reason"]


def test_a_camera_without_zones_records_exactly_as_before(scanned, monkeypatch):
    site, row, requests = scanned
    monkeypatch.setattr(server, "visual_check", lambda event, *args, make_crop=None: {"status": "unavailable", "reason": "test"})
    summary = scan.process_file("abcdefabcdefabcd", row, site)
    assert "ignore" not in requests[0][1] and "ignored" not in summary["stats"]
    assert "ignore" not in server.read_job("abcdefabcdefabcd")["result"]


def test_an_ignore_block_whose_zones_do_not_match_their_hash_is_reported():
    block = ignore_zones.record("CAM01", ignore_zones.check([ZONE], "x"), ignore_zones.new_counts(), W, H)
    assert ignore_zones.problems({"ignore": block}) == [] and ignore_zones.problems({}) == []
    block["zones"][0]["scope"] = "both"
    assert "do not match" in ignore_zones.problems({"ignore": block})[0]
    assert "not an ignore-v1" in ignore_zones.problems({"ignore": {"version": "x"}})[0]


# Suggestions: a "forklift" that never moved all night

def night(seconds, scene, start=0.0, step=1.0):
    """Sampled frames at 1 frame/s: scene(t) gives each frame's detections."""
    return [{"t": start + i * step, "time_s": (i * step) % 600, "job": f"job{int(i * step // 600):03d}", "size": [W, H],
             "detections": scene(start + i * step)} for i in range(int(seconds / step))]


def flicker(rate, seed=7):
    rng = random.Random(seed)
    def boxes(t):
        if rng.random() >= rate:
            return []
        dx, dy = rng.uniform(-6, 6), rng.uniform(-6, 6)
        return [forklift([MACHINE[0] + dx, MACHINE[1] + dy, MACHINE[2] + dx, MACHINE[3] + dy])]
    return boxes


def shuttle(t, period=30.0, speed=140.0):
    """A big forklift close to the camera, driving the same route again and again (as in the looped demo clips)."""
    x = 100 + speed * (t % period)
    return [forklift([x, 40, x + 480, 660], 0.9)] if x < W - 480 else []


def parked(start, end):
    return lambda t: [forklift([300, 600, 700, 1000], 0.9)] if start <= t < end else []


def combined(*scenes):
    return lambda t: [d for scene in scenes for d in scene(t)]


def test_a_flickering_fixed_machine_is_suggested_with_a_padded_box():
    found = ignore_zones.suggest(night(2 * 3600, flicker(0.35)))
    assert len(found["suggestions"]) == 1
    entry = found["suggestions"][0]
    assert all(abs(a - b) < 3 for a, b in zip(entry["box"], MACHINE)) and entry["presence"] >= 0.5 and entry["span_s"] > 7000
    x1, y1 = entry["polygon"][0]
    x2, y2 = entry["polygon"][2]
    assert x1 < MACHINE[0] - 8 and y2 > MACHINE[3] + 11 and (x2 - x1) < 1.2 * (MACHINE[2] - MACHINE[0])
    zone = ignore_zones.check([{"label": "m", "scope": "forklift", "points": entry["polygon"], "image_size": entry["video_size"]}], "x")
    frames = night(600, flicker(0.35, seed=3))
    assert all(not ignore_zones.split(f["detections"], ignore_zones.scaled(zone, W, H))[0] for f in frames)


def test_a_forklift_driving_the_same_route_all_night_is_never_suggested():
    found = ignore_zones.suggest(night(2 * 3600, shuttle))
    assert found["suggestions"] == [] and all(c["presence"] < 0.05 for c in found["clusters"])
    both = ignore_zones.suggest(night(2 * 3600, combined(shuttle, flicker(0.35))))
    assert len(both["suggestions"]) == 1 and abs(both["suggestions"][0]["box"][0] - MACHINE[0]) < 3


def test_a_forklift_parked_for_part_of_the_night_is_not_suggested_but_one_parked_all_night_is():
    assert ignore_zones.suggest(night(4 * 3600, parked(3600, 3600 + 1500)))["suggestions"] == []  # 25 min of 4 h
    assert ignore_zones.suggest(night(4 * 3600, parked(0, 3 * 3600)))["suggestions"]  # the supervisor decides


def test_a_short_scan_is_not_enough_evidence():
    assert ignore_zones.suggest(night(20 * 60, flicker(0.35)))["suggestions"] == []
    assert ignore_zones.suggest(night(20 * 60, flicker(0.35)), {"min_span_s": 600})["suggestions"]


def test_a_static_box_already_ignored_is_not_suggested_again():
    zones = ignore_zones.check([ZONE], "x")
    found = ignore_zones.suggest(night(2 * 3600, flicker(0.35)), zones=zones)
    assert found["suggestions"] == [] and found["clusters"][0]["ignored_by"] == "Coil feeder"


# The overnight scan: suggestions, one click, the editor

@pytest.fixture
def scanned_night(tmp_path, runtime, monkeypatch):
    """Two hours of CAM01 in twelve 10-minute recordings, done, with their sampled frames saved; CAM02 has nothing static."""
    site = make_site(tmp_path, cameras={"CAM01": {"name": "Press line"}, "CAM02": {"name": "Aisle"}})
    scanner = scan.Scanner(site, runtime, clock=Clock())
    machine = flicker(0.35)
    with scanner.db() as db:
        for camera in ("CAM01", "CAM02"):
            for index in range(12):
                job_id = hashlib.sha256(f"{camera}{index}".encode()).hexdigest()[:16]
                start = f"2026-11-04T{20 + index // 6:02d}:{(index % 6) * 10:02d}:00+08:00"
                video = record(Path(site["watch"]) / f"{camera}_{index}.mp4")
                directory = server.job_path(job_id).parent
                server.write_json(server.job_path(job_id), {"id": job_id, "status": "completed", "scan": {"path": str(video), "file": video.name},
                                                            "result": {"events": []}})
                server.write_json(directory / "vision-output.json", {"video": {"width": W, "height": H}, "observations_file": "observations.ndjson.gz"})
                (directory / "vision").mkdir(parents=True, exist_ok=True)
                with gzip.open(directory / "vision" / "observations.ndjson.gz", "wt", encoding="utf-8") as handle:
                    for second in range(600):
                        detections = machine(second) if camera == "CAM01" else shuttle(second)
                        handle.write(json.dumps({"frame_index": second, "time_s": float(second), "detections": detections}) + "\n")
                db.execute("INSERT INTO files (path, state, camera, camera_name, start, night, duration, job_id, finished_at, stats) "
                           "VALUES (?, 'done', ?, ?, ?, '2026-11-04', 600, ?, ?, ?)",
                           (f"{camera}_{index}.mp4", camera, camera, start, job_id, index,
                            json.dumps({"ignored": {"forklift": 2, "person": 0, "frames": 2}} if camera == "CAM01" and index < 3 else {})))
    stills = []

    def frame_image(video, output, seconds, fps=None):
        stills.append((Path(video).name, seconds))
        jpeg(output, (96, 54))
    monkeypatch.setattr(server, "frame_image", frame_image)
    return scanner, stills


def test_the_night_s_suggestions_come_with_a_still_and_one_click_adds_the_zone(scanned_night):
    scanner, stills = scanned_night
    found = scanner.static_suggestions()
    assert found["night"] == "2026-11-04" and [c["camera"] for c in found["cameras"]] == ["CAM01", "CAM02"]
    [entry] = found["suggestions"]
    assert entry["camera"] == "CAM01" and entry["presence"] >= 0.5 and entry["files"] == 12
    assert entry["still"]["url"].startswith("/media/scan-stills/") and stills
    assert (scanner.stills() / Path(entry["still"]["url"]).name).is_file()
    assert entry["first"].startswith("2026-11-04T20:00") and entry["last"].startswith("2026-11-04T21:59")
    assert "ignore" not in json.loads(Path(scanner.site["file"]).read_text(encoding="utf-8"))["cameras"]["CAM01"]  # nothing by itself
    saved = scanner.accept_static("2026-11-04", entry["id"], "Coil feeder", mode="area")  # "ignore this area"
    [zone] = saved["zones"]
    assert zone["label"] == "Coil feeder" and zone["scope"] == "forklift" and zone["source"] == "static-suggestion"
    assert zone["points"] == entry["polygon"] and zone["image_size"] == [W, H] and zone["suggestion"]["night"] == "2026-11-04"
    on_disk = json.loads(Path(scanner.site["file"]).read_text(encoding="utf-8"))
    assert on_disk["cameras"]["CAM01"]["ignore"][0]["label"] == "Coil feeder" and scanner.site["cameras"]["CAM01"]["ignore"]
    assert scanner.static_suggestions()["suggestions"] == []  # now covered by the zone
    assert scanner.static_suggestions()["cameras"][0]["already_ignored"] == 1
    assert scan.camera_ignore(scanner.site, "CAM01")["zones"][0]["label"] == "Coil feeder"
    with pytest.raises(FileNotFoundError):
        scanner.accept_static("2026-11-04", "000000000000")


def test_status_and_the_morning_list_count_what_the_zones_dropped(scanned_night, tmp_path):
    scanner, _ = scanned_night
    scanner.set_ignore("CAM01", [ZONE])
    status = scanner.status()
    assert status["ignored"] == {"night": "2026-11-04", "cameras": {"CAM01": {"forklift": 6, "person": 0, "frames": 6, "files": 3, "zones": 1, "objects": 0}}}
    assert scanner.candidates()["summary"]["ignored"]["CAM01"]["forklift"] == 6


def test_a_cached_suggestion_still_remains_available_without_the_recording(scanned_night, monkeypatch):
    scanner, stills = scanned_night
    monkeypatch.setattr(server, "SCAN", {"scanner": scanner})
    [suggestion] = scanner.static_suggestions()["suggestions"]
    url = suggestion["still"]["url"]
    video = Path(scanner.job(suggestion["example"]["job"])["scan"]["path"])
    video.unlink()

    scanner.static_cache.clear()
    [suggestion] = scanner.static_suggestions()["suggestions"]
    assert suggestion["still"]["url"] == url
    request = handler(url)
    request.do_GET()
    assert ("Content-Type", "image/jpeg") in request.sent and request.wfile.getvalue()
    assert len(stills) == 1


def test_the_scan_endpoints_for_zones(scanned_night, monkeypatch):
    scanner, _ = scanned_night
    monkeypatch.setattr(server, "SCAN", {"scanner": scanner})
    request = handler("/api/scan/static?night=2026-11-04"); request.do_GET()
    status, body = request.responses[0]
    assert status == 200 and len(body["suggestions"]) == 1 and body["rule"]["min_presence"] == 0.5
    suggestion = body["suggestions"][0]
    request = handler(suggestion["still"]["url"]); request.do_GET()
    assert ("Content-Type", "image/jpeg") in request.sent
    request = handler("/api/scan/cameras/CAM01/still"); request.do_GET()
    assert request.responses[0][0] == 200 and request.responses[0][1]["url"].startswith("/media/scan-stills/")
    request = handler("/api/scan/cameras/CAM09/still"); request.do_GET()
    assert request.responses[0][0] == 404
    request = handler("/api/scan/static/accept", "POST", {"night": "2026-11-04", "id": suggestion["id"], "label": "Feeder", "mode": "area"})
    request.do_POST()
    assert request.responses[0][0] == 200 and request.responses[0][1]["zones"][0]["label"] == "Feeder"
    request = handler("/api/scan/ignore", "POST", {"camera": "CAM02", "zones": [{**ZONE, "scope": "both"}]}); request.do_POST()
    assert request.responses[0][0] == 200 and scanner.site["cameras"]["CAM02"]["ignore"][0]["scope"] == "both"
    request = handler("/api/scan/ignore", "POST", {"camera": "CAM02", "zones": [{**ZONE, "points": [[0, 0]]}]}); request.do_POST()
    assert request.responses[0][0] == 400 and scanner.site["cameras"]["CAM02"]["ignore"][0]["scope"] == "both"
    monkeypatch.setattr(server, "SCAN", {"scanner": None})
    request = handler("/api/scan/ignore", "POST", {"camera": "CAM02", "zones": []}); request.do_POST()
    assert request.responses[0][0] == 409


def test_the_overnight_view_links_the_zone_editor_and_shows_suggestions():
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    tool = (ROOT / "web" / "tools" / "ignore.html").read_text(encoding="utf-8")
    assert 'href="/static/tools/ignore.html"' in page and 'href="/static/tools/calibrate.html"' in page
    assert page.index("Floor calibration") < page.index(">Ignore zones<")
    assert 'id="static-list"' in page and "Nothing is ignored unless you choose it" in page
    assert "/api/scan/static/accept" in script and "Ignored" in script
    assert "/api/scan/ignore" in tool and "site decision by the supervisor" in tool and "/still" in tool
    request = handler("/static/tools/ignore.html"); request.do_GET()
    assert any(name == "Content-Type" and "html" in value for name, value in request.sent)


@pytest.mark.parametrize("camera", ["CAM09", "CAM99"])
def test_zone_editor_opens_only_the_requested_camera(camera):
    page = (ROOT / "web" / "tools" / "ignore.html").read_text(encoding="utf-8")
    run_script("""
await new Promise(resolve => setImmediate(resolve));
if (CAMERA === 'CAM09') {
  assert.equal(byId('cam').value, 'CAM09');
  assert.ok(paths.includes('/api/scan/cameras/CAM09/still'));
} else {
  assert.equal(byId('camera').value, '');
  assert.equal(byId('cam').value, '');
  assert.equal(byId('savesite').disabled, true);
  assert.equal(byId('still').disabled, true);
  assert.match(byId('status').children.at(-1).textContent, /CAM99.*unavailable/);
  assert.deepEqual(paths, ['/api/scan/status']);
  byId('camera').value = 'CAM01';
  byId('camera').onchange();
  assert.equal(byId('cam').value, 'CAM01');
  assert.equal(byId('savesite').disabled, false);
  assert.ok(paths.includes('/api/scan/cameras/CAM01/still'));
}
""", script=page.split("<script>", 1)[1].split("</script>", 1)[0], setup=f"const CAMERA = {json.dumps(camera)};" + """
const location = {search: '?camera=' + CAMERA};
const paths = [];
globalThis.fetch = async (path) => {
  paths.push(path);
  return {ok: true, json: async () => ({enabled: true, site: {cameras: {
    CAM01: {name: 'Dock', ignore: [], ignore_objects: []},
    CAM09: {name: 'CAM09', ignore: [], ignore_objects: []},
  }}})};
};
byId('cv').getContext = () => ({clearRect() {}});
globalThis.Image = class {};
""")


def test_a_zone_whose_edges_cross_is_refused():
    # A bow tie: the footprint test (even-odd) and the shoelace area disagree on it, so it cannot be applied.
    bow = {**ZONE, "image_size": [200, 200], "points": [[0, 0], [100, 100], [0, 100], [80, 0]]}
    with pytest.raises(ValueError, match="edges cross"):
        ignore_zones.check([bow], "cameras.CAM01.ignore")
    concave = {**ZONE, "image_size": [200, 200], "points": [[0, 0], [100, 0], [100, 100], [50, 40], [0, 100]]}
    assert ignore_zones.check([concave], "x")[0]["points"][3] == [50.0, 40.0]
    assert not ignore_zones.crossed([[0, 0], [10, 0], [10, 10], [0, 10]])
    assert ignore_zones.crossed([[0, 0], [10, 0], [5, 0], [5, 10]])  # an edge doubling back over another


def test_suggestion_details_that_the_chain_cannot_hash_are_refused():
    item = {"label": "Coil feeder", "class": "forklift", "box": MACHINE, "image_size": [W, H]}
    for value in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="plain JSON"):
            ignore_zones.check([{**ZONE, "suggestion": {"presence": value}}], "x")
        with pytest.raises(ValueError, match="plain JSON"):
            ignore_zones.check_objects([{**item, "suggestion": {"presence": value}}], "x")
    kept = ignore_zones.check_objects([{**item, "suggestion": {"presence": 0.58, "night": "2026-11-13"}}], "x")
    assert kept[0]["suggestion"] == {"presence": 0.58, "night": "2026-11-13"}


def test_concurrent_saves_for_two_cameras_both_stay(tmp_path):
    import threading
    site = make_site(tmp_path, cameras={"CAM01": {"name": "Press line"}, "CAM02": {"name": "Aisle"}})
    path = Path(site["file"])
    start, errors = threading.Barrier(8), []

    def save(camera, label):
        start.wait()
        try:
            site_config.set_ignore(path, camera, [{**ZONE, "label": label}])
        except Exception as exc:  # noqa: BLE001 - any failure is the bug
            errors.append(exc)

    threads = [threading.Thread(target=save, args=(f"CAM0{1 + i % 2}", f"Zone {i}")) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    saved = json.loads(path.read_text(encoding="utf-8"))["cameras"]
    assert not errors and saved["CAM01"]["ignore"] and saved["CAM02"]["ignore"]
    assert saved["CAM01"]["name"] == "Press line" and saved["CAM02"]["name"] == "Aisle"
    assert not list(tmp_path.glob("site.json*.tmp"))


def test_the_detections_behind_the_event_layer_are_hashed_and_checked(scanned, monkeypatch):
    site, row, _ = scanned
    job = scan.file_job("abcdefabcdefabcd", row, site)
    vision = job["directory"] / "vision"
    vision.mkdir(parents=True, exist_ok=True)
    with gzip.open(vision / scan_detect.OBSERVATIONS, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps({"time_s": 2.0, "detections": [forklift(MACHINE)]}) + "\n")
    monkeypatch.setattr(server, "visual_check", lambda event, *args, make_crop=None: {"status": "unavailable", "reason": "test"})
    scan.process_file("abcdefabcdefabcd", row, site)
    result = server.read_job("abcdefabcdefabcd")["result"]
    files = result["side_files"]
    assert files["version"] == "side-files-v1" and set(files["files"]) == {"vision-output.json", "vision/observations.ndjson.gz"}
    record = server.export_record(result)
    report = record_chain.verify(record)
    assert report["ok"] and report["observations_checked"] == 2, report["problems"]
    # The saved detections edited afterwards: the record no longer verifies, nor can it be edited on.
    with gzip.open(vision / scan_detect.OBSERVATIONS, "ab") as handle:
        handle.write(b'{"time_s": 3.0, "detections": []}\n')
    report = record_chain.verify(record)
    assert not report["ok"] and "observations.ndjson.gz differs" in report["broken"]["reason"]
    assert record_chain.stored_problems(result)
    (vision / scan_detect.OBSERVATIONS).unlink()
    assert "is missing" in record_chain.verify(record)["broken"]["reason"]
    # Away from this machine (no job folder) the hashes still hold the header; dropping the block breaks it.
    assert record_chain.verify(record, frames=None)["observations_checked"] == 0
    assert not record_chain.verify({k: v for k, v in record.items() if k != "side_files"}, frames=None)["ok"]
