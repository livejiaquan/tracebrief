"""scripts/hailo/compare_hef_onnx.py: the HEF-against-ONNX pair check, with stand-in detectors and no device."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def compare():
    spec = importlib.util.spec_from_file_location("compare_hef_onnx", ROOT / "scripts" / "hailo" / "compare_hef_onnx.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answers(compare, drop_pairs_in=()):
    """An analyze_video stand-in that returns the simulator boxes of every scored frame as its detections."""
    from tracebrief.vision import _pairs
    gold = compare.load(compare.GOLD)["videos"]

    def analyze(video, settings):
        Path(settings["output_dir"]).mkdir(parents=True, exist_ok=True)
        observations = []
        for index, boxes in sorted(gold[video.name]["frames"].items(), key=lambda item: int(item[0])):
            detections = [{**box, "confidence": 0.9} for box in boxes]
            pairs = [] if video.name in drop_pairs_in else _pairs(detections, settings["gap_ratio"])
            observations.append({"frame_index": int(index), "detections": detections, "proximity_pairs": pairs})
        return {"video": {"path": str(video)}, "settings": settings, "observations": observations, "events": [], "timing": {"wall_s": 0.1}}
    return analyze


@pytest.mark.parametrize("drop, code", [((), 0), (3, 1)])
def test_the_hef_passes_only_within_two_points_of_the_onnx_model(compare, monkeypatch, tmp_path, capsys, drop, code):
    from tracebrief import compact_vision, device_pipeline, server
    runs = [run["video"] for run in compare.load(compare.COHORT)["runs"]]
    for name in runs:
        (tmp_path / name).write_bytes(b"")
    dropped = runs[:drop] if drop else ()
    runtime = SimpleNamespace(models={"detector": {"file": "models/hailo/yolox_s_warehouse_v5.hef", "sha256": "0" * 64}})
    monkeypatch.setattr(server, "backend", lambda: "hailo")
    monkeypatch.setattr(server, "search_profiles", lambda: {"default": "fast", "profiles": [{"id": "fast", "settings_file": "vision-compact-v5.json"}]})
    monkeypatch.setattr(server, "device_runtime", lambda: runtime)
    monkeypatch.setattr(compact_vision, "analyze_video", answers(compare))
    monkeypatch.setattr(device_pipeline, "analyze_video", lambda rt, video, settings: answers(compare, dropped)(video, settings))

    assert compare.main(["--videos", str(tmp_path), "--output", str(tmp_path / "parity")]) == code

    printed = capsys.readouterr().out
    assert ("PASS" in printed) == (code == 0) and ("FAIL: HEF pair recall" in printed) == (code == 1)
    scores = {label: json.loads((tmp_path / "parity" / f"{label}_scores.json").read_text(encoding="utf-8")) for label in ("onnx", "hef")}
    assert scores["onnx"]["n_runs"] == scores["hef"]["n_runs"] == 9
    assert scores["onnx"]["pair_evidence"]["recall"] == 1.0
    with pytest.raises(FileExistsError):  # a second comparison needs a new output folder, so no stale prediction is scored
        compare.main(["--videos", str(tmp_path), "--output", str(tmp_path / "parity")])


def test_missing_videos_are_named_before_the_device_is_opened(compare, monkeypatch, tmp_path):
    from tracebrief import server
    monkeypatch.setattr(server, "device_runtime", lambda: pytest.fail("the device was opened"))
    with pytest.raises(SystemExit, match="Missing Stage I test videos"):
        compare.main(["--videos", str(tmp_path), "--output", str(tmp_path / "parity")])
    assert not (tmp_path / "parity").exists()
