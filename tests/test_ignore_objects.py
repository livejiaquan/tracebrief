"""Ignore objects: "ignore this object" instead of "ignore this area" (ignore_zones.py, cameras.<id>.ignore_objects).

Synthetic boxes only. The geometry follows the real case that motivated it: two steel die plates lying in
an aisle, boxed as "forklift" at high confidence, on the spot where real forklifts drive.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from conftest import needs_ffmpeg
from test_backend_badge import run_script
from test_ignore_zones import MACHINE, ZONE, flicker, forklift, night, person, scanned_night  # noqa: F401
from test_scan import Clock, handler, make_site, record, runtime, scan_record, scanned  # noqa: F401
from tracebrief import ignore_zones, record_chain, scan, scan_detect, server, site_config
from tracebrief.vision import _pairs

ROOT = Path(__file__).resolve().parents[1]
W, H = 1920, 1080
PLATES = [1275.0, 670.0, 1585.0, 918.0]  # die plates on the aisle floor (310 x 248)
OBJECT = {"label": "Die plates", "class": "forklift", "box": PLATES, "image_size": [W, H], "tolerance": {"min_iou": 0.7}}


def remembered(objects=(OBJECT,), width=W, height=H):
    return ignore_zones.scaled_objects(ignore_zones.check_objects(list(objects), "x"), width, height)


def driving(size, speed, y_bottom=PLATES[3], phase=0.0, fps=1.0):
    """One pass of a forklift box of `size` (w, h) driving left to right across the image at `speed` px/s,
    standing on the floor line y_bottom, sampled at fps; phase shifts where the samples fall."""
    w, h = size
    frames, t = [], phase
    while True:
        x = -w + speed * t
        if x > W:
            return frames
        frames.append([max(0.0, x), y_bottom - h, min(float(W), x + w), y_bottom])
        t += 1.0 / fps


def dropped_frames(boxes, objects):
    return sum(1 for box in boxes if ignore_zones.split([forklift(box, 0.9)], [], objects)[1])


# The site file

def test_objects_are_checked_and_kept_as_the_site_file_holds_them():
    [item] = ignore_zones.check_objects([{**OBJECT, "tolerance": 0.75, "note": "on the floor since Monday", "extra": 1}], "cameras.CAM02.ignore_objects")
    assert item == {"label": "Die plates", "class": "forklift", "box": PLATES, "image_size": [W, H], "tolerance": {"min_iou": 0.75},
                    "note": "on the floor since Monday"}
    [plain] = ignore_zones.check_objects([{k: v for k, v in OBJECT.items() if k != "tolerance"}], "x")
    assert plain["tolerance"] == {"min_iou": ignore_zones.OBJECT_RULE["min_iou"]} == {"min_iou": 0.7}
    assert ignore_zones.check_objects(None, "x") == []


@pytest.mark.parametrize("change, message", [
    ({"label": " "}, "label"), ({"class": "both"}, "class"), ({"box": [10, 10, 5, 20]}, "not a box"),
    ({"box": [0, 0, 2000, 50]}, "not a box"), ({"box": [1, 2, 3]}, "box must be"), ({"image_size": [0, 1080]}, "image_size"),
    ({"tolerance": {"min_iou": 0.3}}, "min_iou"), ({"tolerance": {"min_iou": 0.99}}, "min_iou"), ({"tolerance": "loose"}, "tolerance"),
])
def test_a_bad_object_is_refused_naming_it(change, message):
    with pytest.raises(ValueError, match=message) as error:
        ignore_zones.check_objects([OBJECT, {**OBJECT, **change}], "cameras.CAM02.ignore_objects")
    assert "cameras.CAM02.ignore_objects[1]" in str(error.value)


def test_the_site_file_carries_objects_and_set_ignore_keeps_what_it_is_not_given(tmp_path):
    site = make_site(tmp_path, cameras={"CAM02": {"name": "Aisle", "ignore": [ZONE], "ignore_objects": [OBJECT]}, "CAM03": "Dock"})
    assert site["cameras"]["CAM02"]["ignore_objects"][0]["label"] == "Die plates" and site["cameras"]["CAM03"]["ignore_objects"] == []
    assert site_config.public(site)["cameras"]["CAM02"]["ignore_objects"][0]["box"] == PLATES
    path = Path(site["file"])
    # Zones only (as the editor did before objects existed): the objects stay.
    site_config.set_ignore(path, "CAM02", [])
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "ignore" not in raw["cameras"]["CAM02"] and raw["cameras"]["CAM02"]["ignore_objects"][0]["label"] == "Die plates"
    before = path.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="ignore_objects"):
        site_config.set_ignore(path, "CAM02", [], [{**OBJECT, "class": "crane"}])
    assert path.read_text(encoding="utf-8") == before  # a refused change is not written
    site = site_config.set_ignore(path, "CAM02", [ZONE], [])
    assert site["cameras"]["CAM02"]["ignore_objects"] == [] and "ignore_objects" not in json.loads(path.read_text())["cameras"]["CAM02"]
    bad = json.loads(path.read_text(encoding="utf-8"))
    bad["cameras"]["CAM02"]["ignore_objects"] = [{**OBJECT, "box": [5, 5, 4, 4]}]
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match=r"cameras\.CAM02\.ignore_objects\[0\]"):
        site_config.load(path)


# The rule: only a detection matching the remembered box

def test_the_object_drops_its_own_jittering_box_and_nothing_else():
    objects = remembered()
    for dx, dy in ((0, 0), (12, -8), (-20, 10), (25, 0)):  # the detector's jitter on a fixed thing
        box = [PLATES[0] + dx, PLATES[1] + dy, PLATES[2] + dx, PLATES[3] + dy]
        kept, dropped = ignore_zones.split([forklift(box, 0.9), person([1600, 670, 1660, 918])], [], objects)
        assert [d["class_name"] for d in kept] == ["person"] and dropped[0]["object"] == 0
        assert dropped[0]["object_label"] == "Die plates" and dropped[0]["object_iou"] >= 0.7 and "zone" not in dropped[0]
    # The same spot, another box: a forklift standing on the plates, a box half the size, a person.
    for detection in (forklift([1200, 560, 1620, 930]), forklift([1275, 794, 1430, 918]), person(PLATES)):
        assert ignore_zones.split([detection], [], objects) == ([detection], [])
    # Remembered on a 960-pixel still, applied to the full-size video.
    half = {**OBJECT, "box": [v / 2 for v in PLATES], "image_size": [W // 2, H // 2]}
    assert ignore_zones.split([forklift(PLATES)], [], remembered([half]))[1]
    # min_iou is the object's own: a looser one also takes a box shifted by a third of its width.
    shifted = forklift([PLATES[0] + 100, PLATES[1], PLATES[2] + 100, PLATES[3]])
    assert not ignore_zones.split([shifted], [], objects)[1]
    assert ignore_zones.split([shifted], [], remembered([{**OBJECT, "tolerance": {"min_iou": 0.5}}]))[1]


def test_a_zone_is_tried_first_and_each_drop_names_what_dropped_it():
    zones = ignore_zones.scaled(ignore_zones.check([ZONE], "x"), W, H)
    kept, dropped = ignore_zones.split([forklift(MACHINE), forklift(PLATES), forklift([100, 100, 300, 300])], zones, remembered())
    assert [d.get("zone_label") or d.get("object_label") for d in dropped] == ["Coil feeder", "Die plates"] and len(kept) == 1
    counts = ignore_zones.new_counts()
    ignore_zones.count(counts, dropped)
    assert counts == {"forklift": 2, "person": 0, "frames": 1, "by_zone": {"0": 1}, "by_object": {"0": 1}}
    old = {"forklift": 0, "person": 0, "frames": 0, "by_zone": {}}  # a checkpoint saved before objects existed
    ignore_zones.count(old, dropped[1:])
    assert old["by_object"] == {"0": 1}


def test_a_forklift_driving_across_the_remembered_object_is_kept():
    """A real forklift crossing the die plates' spot, along the plates' own floor line, at 1 frame/s.

    Its box matches the remembered box (IoU >= 0.7) only when it has the plates' size and is within about
    0.18 of its width of their position: at most one sampled frame per pass at walking-to-driving speed,
    a few when it creeps, and none when its box is a different size (an actual forklift box is larger).
    """
    objects = remembered()
    w, h = PLATES[2] - PLATES[0], PLATES[3] - PLATES[1]
    worst = {}
    for speed in (30.0, 70.0, 140.0, 280.0):
        for size, name in (((w, h), "same"), ((1.2 * w, 1.2 * h), "1.2x"), ((420.0, 330.0), "forklift")):
            worst[(speed, name)] = max(dropped_frames(driving(size, speed, phase=phase / 10), objects) for phase in range(10))
    assert {k: v for k, v in worst.items() if k[1] != "same"} == {k: 0 for k in worst if k[1] != "same"}
    assert worst[(140.0, "same")] == 1 and worst[(280.0, "same")] == 1 and worst[(70.0, "same")] <= 2 and worst[(30.0, "same")] <= 4
    # A pass shifted down the image by a fifth of the box height is never taken, even at the plates' size.
    assert max(dropped_frames(driving((w, h), 30.0, y_bottom=PLATES[3] + 0.2 * h, phase=p / 10), objects) for p in range(10)) == 0
    # The area zone over the same plates drops the real forklift in more frames of every pass.
    area = ignore_zones.scaled(ignore_zones.check([{"label": "Plates area", "scope": "forklift", "image_size": [W, H],
                                                    "points": ignore_zones.padded(PLATES, [W, H])}], "x"), W, H)
    for size in ((w, h), (420.0, 330.0)):
        boxes = driving(size, 140.0)
        by_zone = sum(1 for box in boxes if ignore_zones.split([forklift(box)], area)[1])
        assert by_zone >= 2 and by_zone > dropped_frames(boxes, objects)


def test_with_the_plates_remembered_a_forklift_beside_a_worker_still_makes_pairs():
    objects = remembered()
    worker = person([1600, 670, 1660, 918])
    plates = forklift([PLATES[0] + 6, PLATES[1] - 4, PLATES[2] + 6, PLATES[3] - 4], 0.9)
    pairs = []
    for frame in driving((420.0, 330.0), 140.0, y_bottom=930.0):
        detections = [plates, worker, forklift(frame, 0.8)]
        kept, dropped = ignore_zones.split(detections, [], objects)
        assert [d["object_label"] for d in dropped] == ["Die plates"]  # every frame: the plates, never the vehicle
        frame_pairs = _pairs(kept, 0.5)
        assert frame_pairs == _pairs([worker, forklift(frame, 0.8)], 0.5)
        pairs.extend(frame_pairs)
    assert pairs


# Suggestions: "ignore this object" (default) or "ignore this area"

def test_a_suggestion_offers_both_and_a_remembered_object_is_not_suggested_again():
    found = ignore_zones.suggest(night(2 * 3600, flicker(0.35)))
    [entry] = found["suggestions"]
    assert entry["object"] == {"class": "forklift", "box": entry["box"], "image_size": [W, H], "tolerance": {"min_iou": 0.7}}
    assert entry["polygon"] == ignore_zones.padded(entry["box"], entry["video_size"])
    objects = ignore_zones.check_objects([{"label": "Coil feeder", **entry["object"]}], "x")
    again = ignore_zones.suggest(night(2 * 3600, flicker(0.35)), objects=objects)
    assert again["suggestions"] == [] and again["clusters"][0]["ignored_by"] == "Coil feeder"
    # The remembered box takes the flickering machine's detections (jitter of +-6 px), all of them.
    frames = night(600, flicker(0.35, seed=3))
    remembered_boxes = ignore_zones.scaled_objects(objects, W, H)
    assert all(not ignore_zones.split(f["detections"], [], remembered_boxes)[0] for f in frames)


@pytest.mark.parametrize("label, expected", [("Coil feeder", "Coil feeder"), (" ", "Recurring forklift box (2026-11-04)")])
def test_accepting_a_suggestion_remembers_the_object_by_default(scanned_night, label, expected):
    scanner, _ = scanned_night
    found = scanner.static_suggestions()
    [entry] = found["suggestions"]
    assert entry["object"]["box"] == entry["box"] and entry["polygon"]
    cam01 = found["cameras"][0]
    assert cam01["stable_boxes"][0]["box"] == entry["box"] and cam01["stable_boxes"][0]["object"]["tolerance"] == {"min_iou": 0.7}
    saved = scanner.accept_static("2026-11-04", entry["id"], label)
    assert saved["zones"] == [] and len(saved["objects"]) == 1
    item = saved["objects"][0]
    assert item["label"] == expected and item["class"] == "forklift" and item["box"] == entry["box"]
    assert item["source"] == "static-suggestion" and item["suggestion"]["night"] == "2026-11-04" and item["image_size"] == [W, H]
    on_disk = json.loads(Path(scanner.site["file"]).read_text(encoding="utf-8"))["cameras"]["CAM01"]
    assert on_disk["ignore_objects"][0]["label"] == expected and "ignore" not in on_disk
    assert scanner.static_suggestions()["suggestions"] == [] and scanner.static_suggestions()["cameras"][0]["already_ignored"] == 1
    assert scan.camera_ignore(scanner.site, "CAM01") == {"camera": "CAM01", "zones": [], "objects": scanner.site["cameras"]["CAM01"]["ignore_objects"]}
    status = scanner.status()["ignored"]["cameras"]["CAM01"]
    assert status["objects"] == 1 and status["zones"] == 0 and status["forklift"] == 6
    with pytest.raises(ValueError, match="mode"):
        scanner.accept_static("2026-11-04", entry["id"], "x", mode="everything")


def test_the_scan_endpoints_for_objects(scanned_night, monkeypatch):
    scanner, _ = scanned_night
    monkeypatch.setattr(server, "SCAN", {"scanner": scanner})
    request = handler("/api/scan/static?night=2026-11-04"); request.do_GET()
    suggestion = request.responses[0][1]["suggestions"][0]
    request = handler("/api/scan/static/accept", "POST", {"night": "2026-11-04", "id": suggestion["id"], "label": "Feeder", "mode": "sideways"})
    request.do_POST()
    assert request.responses[0][0] == 400 and not scanner.site["cameras"]["CAM01"]["ignore_objects"]
    request = handler("/api/scan/static/accept", "POST", {"night": "2026-11-04", "id": suggestion["id"], "label": "Feeder"})
    request.do_POST()
    assert request.responses[0][0] == 200 and request.responses[0][1]["objects"][0]["label"] == "Feeder"
    request = handler("/api/scan/ignore", "POST", {"camera": "CAM01", "zones": [ZONE]}); request.do_POST()  # objects left out: kept
    assert request.responses[0][1]["objects"][0]["label"] == "Feeder" and request.responses[0][1]["zones"][0]["label"] == "Coil feeder"
    request = handler("/api/scan/ignore", "POST", {"camera": "CAM02", "zones": [], "objects": [{**OBJECT, "tolerance": {"min_iou": 0.2}}]})
    request.do_POST()
    assert request.responses[0][0] == 400 and scanner.site["cameras"]["CAM02"]["ignore_objects"] == []
    request = handler("/api/scan/ignore", "POST", {"camera": "CAM02", "zones": [], "objects": [OBJECT]}); request.do_POST()
    assert request.responses[0][0] == 200 and scanner.site["cameras"]["CAM02"]["ignore_objects"][0]["label"] == "Die plates"


# The scan: objects before the pair rule, counted, recorded and hashed

class Aisle:
    """A stand-in detector: the die plates always (jittering), a worker beside them, and a forklift that drives
    up to the worker from 4 s on."""

    def __init__(self, output_dir):
        from test_scan_detect import compact_settings
        self.cfg = scan_detect.check_settings(compact_settings(output_dir=str(output_dir)))
        self.batch, self.load_s, self.inference_s = 1, 0.0, 0.0
        self.record = {"id": "stand-in", "backend": "test", "sha256": "0" * 64}
        self.time = 0

    def __call__(self, images):
        found = []
        for image in images:
            sx, sy = image.shape[1] / W, image.shape[0] / H
            box = lambda b: [round(b[0] * sx, 2), round(b[1] * sy, 2), round(b[2] * sx, 2), round(b[3] * sy, 2)]
            jitter = (-1) ** self.time * 5
            frame = [forklift(box([PLATES[0] + jitter, PLATES[1], PLATES[2] + jitter, PLATES[3]]), 0.9), person(box([1600, 670, 1660, 918]))]
            if self.time >= 4:
                x = 1100 + 15 * (self.time - 4)
                frame.append(forklift(box([x, 600, x + 420, 930]), 0.8))
            found.append(frame)
            self.time += 1
        return found


@pytest.fixture
def clip(tmp_path):
    pytest.importorskip("numpy"); pytest.importorskip("cv2")
    from conftest import make_video
    return make_video(tmp_path / "CAM02_20261104_221500.mkv", [90] * 120)


@needs_ffmpeg
def test_the_scan_drops_only_the_remembered_object_and_records_it(clip, tmp_path):
    from test_scan_detect import decode_plan
    plain = scan_detect.analyze_file(clip, {}, decode_plan(clip), Aisle(tmp_path / "plain"))
    assert len(plain["events"]) == 1 and plain["events"][0]["start_s"] < 2  # the plates beside the worker, from the start
    objects = ignore_zones.check_objects([OBJECT], "x")
    ignore = {"camera": "CAM02", "zones": [], "objects": objects}
    masked = scan_detect.analyze_file(clip, {}, decode_plan(clip), Aisle(tmp_path / "masked"), ignore)
    [event] = masked["events"]
    assert event["start_s"] >= 3  # only the real forklift beside the worker is left
    block = masked["ignore"]
    assert block["version"] == ignore_zones.VERSION_OBJECTS == "ignore-v2" and block["zones"] == [] and block["objects"] == objects
    assert block["dropped"] == {"forklift": 12, "person": 0, "frames": 12} and block["by_object"][0]["dropped"] == 12
    assert block["objects_sha256"] == ignore_zones.digest(objects) and block["object_rule"]["default_min_iou"] == 0.7
    observations = [json.loads(line) for line in gzip.open(tmp_path / "masked" / scan_detect.OBSERVATIONS)]
    assert all([d["object_label"] for d in o["ignored"]] == ["Die plates"] for o in observations)
    assert sum(1 for o in observations for d in o["detections"] if d["class_name"] == "forklift") == 8  # the vehicle, every frame
    # A checkpoint is only resumed with the same objects; a camera without objects keeps its old digest.
    plan = {"mode": "all", "sample_fps": 1.0}
    zones_only = {"camera": "CAM02", "zones": ignore_zones.check([ZONE], "x")}
    assert scan_detect.settings_digest({}, plan, {**zones_only, "objects": objects}) != scan_detect.settings_digest({}, plan, zones_only)
    assert scan_detect.settings_digest({}, plan, {**zones_only, "objects": []}) == scan_detect.settings_digest({}, plan, zones_only)


def test_a_block_without_objects_is_the_ignore_v1_block_and_a_v2_block_is_checked():
    zones = ignore_zones.check([ZONE], "x")
    v1 = ignore_zones.record("CAM01", zones, ignore_zones.new_counts(), W, H)
    assert v1 == ignore_zones.record("CAM01", zones, ignore_zones.new_counts(), W, H, []) and v1["version"] == "ignore-v1"
    assert set(v1) == {"version", "camera", "rule", "zones", "zones_sha256", "video_size", "dropped", "by_zone", "decided_by"}
    v2 = ignore_zones.record("CAM02", [], ignore_zones.new_counts(), W, H, ignore_zones.check_objects([OBJECT], "x"))
    assert ignore_zones.problems({"ignore": v2}) == [] and ignore_zones.problems({"ignore": v1}) == []
    v2["objects"][0]["tolerance"]["min_iou"] = 0.5
    assert "objects do not match" in ignore_zones.problems({"ignore": v2})[0]
    assert "no objects" in ignore_zones.problems({"ignore": {**v2, "objects": None}})[0]


def objects_detect(seen):
    def detect(job_id, path, directory, settings, site, label, device, ignore=None):
        seen.append(ignore)
        raw = scan_record(directory / "vision", path)
        counts = ignore_zones.new_counts()
        ignore_zones.count(counts, [{**forklift(PLATES), "object": 0, "object_label": "Die plates", "object_iou": 0.93}] * 2)
        raw["ignore"] = ignore_zones.record(ignore["camera"], ignore["zones"], counts, 64, 48, ignore.get("objects"))
        return raw
    return detect


def test_a_camera_s_objects_reach_the_detector_and_the_hashed_record(scanned, tmp_path, monkeypatch):
    _, row, requests = scanned
    site = make_site(tmp_path, cameras={"CAM01": {"name": "Aisle", "ignore_objects": [OBJECT]}})
    job = scan.file_job("abcdefabcdefabcd", row, site)
    assert job["ignore"] == {"camera": "CAM01", "zones": [], "objects": site["cameras"]["CAM01"]["ignore_objects"]}
    raw = scan.detect("abcdefabcdefabcd", job["path"], job["directory"], job["settings"], site, "t", None, ignore=job["ignore"])
    assert requests[-1][1]["ignore"] == job["ignore"] and raw["cache_key"] == scan.detection_key(job["path"], job["settings"], site, None, job["ignore"])
    assert scan.detection_key(job["path"], job["settings"], site, None, job["ignore"]) != scan.detection_key(job["path"], job["settings"], site, None)
    zones_only = make_site(tmp_path, cameras={"CAM01": {"name": "Aisle", "ignore": [ZONE]}})
    assert scan.camera_ignore(zones_only, "CAM01") == {"camera": "CAM01", "zones": zones_only["cameras"]["CAM01"]["ignore"]}  # as before
    seen = []
    monkeypatch.setattr(scan, "detect", objects_detect(seen))
    monkeypatch.setattr(server, "visual_check", lambda event, *args, make_crop=None: {"status": "unavailable", "reason": "test"})
    summary = scan.process_file("abcdefabcdefabcd", row, site)
    assert seen == [job["ignore"]] and summary["stats"]["ignored"] == {"forklift": 2, "person": 0, "frames": 1}
    assert server.read_job("abcdefabcdefabcd")["result"]["ignore"]["by_object"][0]["dropped"] == 2
    request = handler("/api/jobs/abcdefabcdefabcd/export?format=json")
    request.do_GET()
    exported = json.loads(request.wfile.getvalue().decode("utf-8"))
    assert exported["ignore"]["version"] == "ignore-v2" and record_chain.verify(exported, frames=None)["ok"]
    for edit in (lambda r: r["ignore"]["objects"][0]["box"].__setitem__(0, 0.0), lambda r: r["ignore"]["by_object"][0].update(dropped=0),
                 lambda r: r["ignore"]["objects"].clear(), lambda r: r.pop("ignore")):
        changed = json.loads(json.dumps(exported))
        edit(changed)
        report = record_chain.verify(changed, frames=None)
        assert not report["ok"] and "header" in report["broken"]["reason"]


# The pages

def test_the_overnight_view_and_the_editor_offer_object_and_area():
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    tool = (ROOT / "web" / "tools" / "ignore.html").read_text(encoding="utf-8")
    assert "'Ignore this object'" in script and "'Ignore this area'" in script and "mode })" in script
    assert script.index("'Ignore this object'") < script.index("'Ignore this area'") and "plural(n.objects || 0, 'object')" in script
    assert '"Ignore this object" drops only' in page
    assert 'id="mode"' in tool and 'value="object"' in tool and "ignore_objects" in tool and "stable_boxes" in tool
    assert "objects: objectBlock()" in tool and "min_iou" in tool and "site decision by the supervisor" in tool


def test_suggestion_asks_for_fixed_equipment_confirmation_before_suppressing_detections():
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert "Recurring forklift boxes" in page
    assert "even if the forklift is moving" in page
    run_script(r"""
const suggestion = staticItem({camera: 'CAM01', camera_name: 'Dock', night: '2026-11-04', presence: 0.8,
  first: '2026-11-04T22:00:00', last: '2026-11-05T06:00:00', files: 2});
const [, text, actions] = suggestion.children;
assert.match(text.textContent, /similar forklift boxes.*80% of sampled 10-second windows/i);
assert.ok(text.textContent.includes('Repeated forklift-like box in sampled footage — confirm this is fixed equipment before saving a rule'));
for (const button of actions.children.slice(0, 2)) {
  assert.match(button.title, /matching forklift detections are suppressed before pairing/i);
}
globalThis.prompt = (message, initial) => {
  assert.equal(initial, 'Recurring forklift box (2026-11-04)');
  return null;
};
await actions.children[0].listeners.click();
""")
