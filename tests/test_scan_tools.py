"""Scan tooling: the throughput report and its labelled extrapolation, the demo NVR layout, the example site file."""
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path

import pytest

from conftest import make_video, needs_ffmpeg
from test_backend_badge import run_script
from tracebrief import sampling, site_config

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(job_id, duration, processing, candidates, backend="cpu", mode="keyframes", visual=(20.0,), draft=()):
    steps = [{"id": f"event-{i:03d}", "visual_check_s": v, **({"draft_s": draft[i]} if i < len(draft) else {})} for i, v in enumerate(visual)]
    stats = {"backend": backend, "sampling": {"mode": mode, "hwaccel": None}, "sampled_frames": int(duration), "detection_s": duration / 20,
             "decode_wait_s": duration / 100, "detector_s": duration / 50, "inference_s": duration / 60, "evidence_s": 0.2,
             "hash_s": 0.1, "model_load_s": 0.3, "decode_cpu_s": 0.5, "candidates": steps, "verdicts": {"confirmed": candidates}}
    return {"job_id": job_id, "duration": duration, "processing_s": processing, "candidates": candidates, "stats": json.dumps(stats)}


def test_the_report_adds_up_measured_stages_and_labels_the_extrapolation():
    report = load("scan_report")
    rows = [row("a" * 16, 3600.0, 300.0, 2, visual=(20.0, 30.0)), row("b" * 16, 1800.0, 150.0, 1, visual=(40.0,), mode="all")]
    jobs = {"a" * 16: {"result": {"hardware_label": "Host CPU · Stage I prototype"}, "drafting": {"timings": [{"id": "event-001", "draft_s": 12.0}]}}}
    out = report.summarize(rows, jobs, cameras=16, hours=12)
    measured = out["cpu"]["measured"]
    assert measured["files"] == 2 and measured["footage_s"] == 5400.0 and measured["candidates"] == 3
    assert measured["candidates_per_footage_hour"] == 2.0 and measured["realtime_factor"] == 12.0
    assert measured["per_candidate_s"] == {"visual_check_median": 30.0, "draft_median": 12.0, "drafts_overnight": 0, "drafts_on_open": 1}
    assert measured["stages_s"]["detection"] == 270.0 and measured["sampling_modes"] == {"keyframes": 1, "all": 1}
    assert measured["detection_s_per_footage_hour"] == 180.0
    # Fixed cost per file (detection minus its scaling parts), per footage hour (decode, detector, hash), per candidate.
    assert measured["per_file_overhead_s_median"] == pytest.approx((71.7 + 35.7) / 2)
    assert measured["scaling_s_per_footage_hour"] == pytest.approx((54 + 108 + 0.2) / 1.5, abs=0.1)
    extrapolation = out["cpu"]["extrapolation"]
    assert extrapolation["label"].startswith("EXTRAPOLATION, not a measurement") and extrapolation["camera_hours"] == 192
    assert extrapolation["files"] == 192 and extrapolation["detection_rate_from"] == "the scanned files themselves"
    case = extrapolation["cases"][0]
    expected = 192 * 53.7 + 192 * measured["scaling_s_per_footage_hour"] + 384 * measured["evidence_s_per_candidate"]
    assert case["candidates"] == 384 and case["detection_h"] == pytest.approx(expected / 3600, abs=0.01)
    assert case["visual_check_h"] == pytest.approx(384 * 30 / 3600, abs=0.01) and case["draft_overnight_h"] == pytest.approx(384 * 12 / 3600, abs=0.01)
    text = report.markdown(out, "2026-11-04")
    assert "EXTRAPOLATION" in text and "UGen300: not measured" in text


def test_a_long_files_record_sets_the_per_hour_rate():
    report = load("scan_report")
    record = {"video": {"path": "/x/long.mp4", "duration_s": 600.0}, "sampling": {"mode": "all"},
              "timing": {"decode_wait_s": 30.0, "detector_s": 12.0, "hash_s": 3.0, "wall_s": 50.0}}
    out = report.summarize([row("a" * 16, 60.0, 30.0, 1)], {}, cameras=4, hours=6, file_minutes=30, detection_record=record)
    extrapolation = out["cpu"]["extrapolation"]
    assert extrapolation["detection_s_per_footage_hour"] == 270.0 and extrapolation["files"] == 48
    assert extrapolation["detection_rate_from"]["file"] == "long.mp4"


def test_device_runs_are_reported_separately_with_their_hardware_label():
    report = load("scan_report")
    out = report.summarize([row("a" * 16, 600.0, 30.0, 1, backend="hailo"), row("b" * 16, 600.0, 90.0, 1)],
                           {"a" * 16: {"result": {"hardware_label": "HAILO10H (UGen300) · device 0001:01:00.0"}}})
    assert set(out) == {"hailo", "cpu"} and out["hailo"]["measured"]["hardware"] == ["HAILO10H (UGen300) · device 0001:01:00.0"]
    assert "UGen300: not measured" not in report.markdown(out, None)


def test_the_demo_export_places_every_recording_as_intended():
    demo = load("make_demo_site")
    site_file = ROOT / "config" / "site.example.json"
    site = {**site_config.load(site_file), "timezone": demo.ZONE}
    night = datetime(2026, 11, 4).date()
    days = {"d0": "20261104", "d1": "20261105"}
    placed = {}
    for name, clips, day, start, kind in demo.RECORDINGS:
        began = datetime.combine(night.replace(day=4 + day), datetime.strptime(start, "%H:%M:%S").time(), demo.ZONE)
        tag = began.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000000Z") if kind == "creation_time" else None
        info = {"duration": 10.0 * len(clips), "creation_time": tag}
        placed[name.format(**days)] = site_config.identify(name.format(**days), site, info, began.timestamp() + info["duration"])
    for name, where in placed.items():
        expected_night = None if name.endswith("_123000.mp4") else "2026-11-04"
        assert where["night"] == expected_night, name
    assert placed["CAM04/export-0001.mp4"]["start_source"] == "creation_time"
    assert placed["CAM04/export-0002.mp4"]["start_source"] == "modified_time"
    assert placed["CAM04/export-0002.mp4"]["start"] == "2026-11-05T06:30:00+08:00"
    assert {where["camera"] for where in placed.values()} == {"CAM01", "CAM02", "CAM03", "CAM04"}
    assert {kind for *_, kind in demo.RECORDINGS} >= {"copy", "gop2", "vfr", "creation_time", "mtime"}


@pytest.fixture
def demo_export(tmp_path, monkeypatch):
    demo = load("make_demo_site")
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    monkeypatch.setattr(demo, "RECORDINGS", [("CAM01.mp4", ["clip"], 0, "19:40:00", "copy")])
    samples = tmp_path / "data" / "samples"
    samples.mkdir(parents=True)
    clip = samples / "dock's camera.mp4"
    (samples / "manifest.json").write_text(json.dumps({"samples": [{"id": "clip", "path": clip.name}]}), encoding="utf-8")
    out = tmp_path / "site"
    old = out / "nvr-export" / "original.mp4"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"original recording")
    return demo, out, old, clip


def test_demo_export_keeps_existing_recordings_when_a_sample_is_missing(demo_export):
    demo, out, old, _ = demo_export
    with pytest.raises(FileNotFoundError, match="Missing sample clip"):
        demo.main(["--out", str(out)])
    assert old.read_bytes() == b"original recording"


@needs_ffmpeg
def test_demo_export_replaces_existing_recordings_with_an_apostrophe_in_a_sample_path(demo_export):
    demo, out, old, clip = demo_export
    make_video(clip, [80] * 10, codec="mpeg4")
    assert demo.main(["--out", str(out)]) == 0
    assert not old.exists()
    assert sampling.probe(old.with_name("CAM01.mp4"))["duration"] == pytest.approx(1.0)


def test_the_example_site_file_loads_with_the_default_rules():
    site = site_config.load(ROOT / "config" / "site.example.json")
    assert Path(site["watch"]) == Path("D:/NVR/export") and len(site["cameras"]) == 4  # kept as written, not under config/
    assert [r["pattern"] for r in site["rules"]] == [r["pattern"] for r in site_config.DEFAULT_RULES]


def test_the_launcher_resolves_the_site_file_from_its_config(tmp_path):
    launcher = load("run_tracebrief")
    config = tmp_path / "tracebrief.json"
    config.write_text(json.dumps({"env": {"TRACEBRIEF_SITE": "sites/night.json"}}), encoding="utf-8")
    _, env, _ = launcher.plan(launcher.parse_args(["--config", str(config)]), base={})
    assert env["TRACEBRIEF_SITE"] == str((tmp_path / "sites" / "night.json").resolve())


def test_a_late_calibration_image_does_not_clear_the_selected_images_points():
    page = (ROOT / "web" / "tools" / "calibrate.html").read_text(encoding="utf-8")
    run_script("""
const file = byId('file');
file.onchange({target: {files: [{width: 320}]}});
file.onchange({target: {files: [{width: 640}]}});
images[1].onload();
canvas.listeners.click({clientX: 100, clientY: 100});
assert.match(points.children[0].innerHTML, /100, 100/);
images[0].onload();
assert.equal(canvas.width, 640);
assert.equal(points.children.length, 1);
assert.match(points.children[0].innerHTML, /100, 100/);
""", script=page.split("<script>", 1)[1].split("</script>", 1)[0], setup="""
const images = [];
globalThis.Image = class {
  constructor() { images.push(this); }
  set src(file) { this.naturalWidth = file.width; this.naturalHeight = 480; }
};
URL.createObjectURL = file => file;
const canvas = byId('cv');
canvas.getContext = () => ({clearRect() {}, drawImage() {}, beginPath() {}, arc() {}, fill() {}, fillText() {}});
canvas.getBoundingClientRect = () => ({left: 0, top: 0, width: canvas.width, height: canvas.height});
byId('mode').value = 'rect';
const points = node();
Object.defineProperty(points, 'innerHTML', {set() { this.children = []; }});
document.querySelector = () => points;
""")
