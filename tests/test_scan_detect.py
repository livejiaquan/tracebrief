"""Scan detection: the frozen grouping on sampled frames, evidence from decoded frames, checkpoints and resume.

A stand-in detector reads the grey level of synthetic frames; one test runs the real ONNX detector
on a bundled sample when onnxruntime is installed and compares it with compact_vision.analyze_video.
"""
import gzip
import hashlib
import json
from pathlib import Path
import random

import pytest

from conftest import make_video, needs_ffmpeg
from tracebrief import compact_vision, look, sampling, scan_detect

ROOT = Path(__file__).resolve().parents[1]
# Grey level per second of a 20-second, 10 fps clip: a five-second candidate peaking at 4 s, a
# two-second one at 10-11 s, and a single frame at 15 s that is too short to count.
LEVELS = {2: 180, 3: 200, 4: 245, 5: 220, 6: 190, 10: 230, 11: 210, 15: 240}


def compact_settings(**extra):
    """The Fast search settings (the overnight scan's default search approach)."""
    profiles = json.loads((ROOT / "config" / "search_profiles.json").read_text(encoding="utf-8"))["profiles"]
    fast = next(p for p in profiles if p["id"] == "fast")
    return {**json.loads((ROOT / "config" / fast["settings_file"]).read_text(encoding="utf-8")), **extra}


class Bright:
    """The detector's stand-in: a frame brighter than 165 shows a person beside a forklift, closer when brighter."""

    def __init__(self, output_dir, batch=1, fail_after=None, **extra):
        self.cfg = scan_detect.check_settings(compact_settings(output_dir=str(output_dir), **extra))
        self.batch, self.fail_after, self.calls = batch, fail_after, 0
        self.load_s = self.inference_s = 0.0
        self.record = {"id": "stand-in", "backend": "test", "sha256": "0" * 64}

    def __call__(self, images):
        results = []
        for image in images:
            self.calls += 1
            if self.fail_after is not None and self.calls > self.fail_after:
                raise RuntimeError("power cut")
            level = float(image.mean())
            gap = (255 - level) / 10
            results.append([] if level < 165 else [
                {"class_name": "person", "confidence": 0.9, "bbox_xyxy": [10.0, 10.0, 20.0, 40.0]},
                {"class_name": "forklift", "confidence": 0.8, "bbox_xyxy": [round(20.0 + gap, 2), 10.0, 50.0, 40.0]}])
        return results


@pytest.fixture
def clip(tmp_path):
    pytest.importorskip("numpy"); pytest.importorskip("cv2")
    return make_video(tmp_path / "CAM01_20261104_221500.mkv", [LEVELS.get(n // 10, 40) for n in range(200)])


def decode_plan(video, **extra):
    info = sampling.probe(video)
    return {**sampling.plan(info, sampling.keyframes(video), 1.0), "info": info, "threads": 1, "hwaccel": None, **extra}


def summary(record):
    return [(e["start_s"], e["end_s"], e["peak_s"], [(x["time_s"], bool(x["image_path"]), x["pairs"]) for x in e["evidence"]])
            for e in record["events"]]


@needs_ffmpeg
def test_candidates_are_grouped_as_the_frozen_detector_groups_them(clip, tmp_path):
    record = scan_detect.analyze_file(clip, {}, decode_plan(clip), Bright(tmp_path / "vision"))
    assert [(e["start_s"], e["end_s"], e["peak_s"], [x["time_s"] for x in e["evidence"]]) for e in record["events"]] == [
        (1.0, 7.0, 4.0, [2.0, 3.0, 4.0, 5.0, 6.0]), (9.0, 12.0, 10.0, [10.0, 11.0])]
    observations = [json.loads(line) for line in gzip.open(tmp_path / "vision" / scan_detect.OBSERVATIONS)]
    assert [o["time_s"] for o in observations] == [float(t) for t in range(20)] and record["observations_count"] == 20
    candidates = [o for o in observations if o["proximity_pairs"]]
    for o in candidates:
        o["image_path"] = "x"
    expected = compact_vision.group_candidates(candidates, 20.0, 2.1, 2)
    assert [(e["start_s"], e["end_s"], e["peak_s"]) for e in expected] == [(e["start_s"], e["end_s"], e["peak_s"]) for e in record["events"]]
    assert record["sampling"]["mode"] in ("keyframes", "all") and record["timing"]["sampled_frames"] == 20


@needs_ffmpeg
def test_a_truncated_final_gop_finishes_with_a_warning(tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    video = make_video(tmp_path / "clip.mkv", [40] * 60, codec="mpeg4", gop=30)
    data = video.read_bytes()
    video.write_bytes(data[:3 * len(data) // 4])
    record = scan_detect.analyze_file(video, {}, decode_plan(video, mode="keyframes"), Bright(tmp_path / "vision"))
    assert record["observations_count"] == 2
    warning = record["sampling"]["tail_warning"]
    assert "Last sampled frame" in warning and "3.00" in warning and "6.00" in warning
    assert warning in record["warnings"]


@needs_ffmpeg
def test_evidence_is_cut_from_the_decoded_frames_review_uses(clip, tmp_path):
    from PIL import Image
    record = scan_detect.analyze_file(clip, {}, decode_plan(clip), Bright(tmp_path / "vision"))
    first, second = record["events"]
    # Five frames: images for the first, peak and last only (what normalize_vision shows); two frames: both.
    assert [bool(x["image_path"]) for x in first["evidence"]] == [True, False, True, False, True]
    assert [bool(x["image_path"]) for x in second["evidence"]] == [True, True]
    for evidence in first["evidence"] + second["evidence"]:
        if evidence["image_path"]:
            assert Path(evidence["image_path"]).is_file() and Image.open(evidence["source_image"]).size == (960, 720)
    peak = next(x for x in first["evidence"] if x["time_s"] == first["peak_s"])
    pair = min(peak["pairs"], key=lambda p: p["gap_px"])
    assert peak["look_crop"]["region"] == look.crop_region([pair["person_bbox"], pair["forklift_bbox"]], 64, 48)
    assert peak["look_crop"]["time_s"] == 4.0 and Path(peak["look_crop"]["path"]).is_file()
    assert sum("look_crop" in x for x in first["evidence"] + second["evidence"]) == 2  # one crop per candidate
    assert abs(float(__import__("numpy").asarray(Image.open(peak["source_image"])).mean()) - 245) < 4  # the 4 s frame


def test_crops_round_like_ffmpeg_does_on_4_2_0_video():
    assert scan_detect.chroma_aligned([101, 51, 421, 301], {"pix_fmt": "yuv420p"}) == [100, 50, 420, 300]
    assert scan_detect.chroma_aligned([101, 51, 421, 301], {"pix_fmt": "yuv444p"}) == [101, 51, 421, 301]


@needs_ffmpeg
def test_a_run_cut_off_part_way_resumes_from_its_last_checkpoint(clip, tmp_path):
    whole = scan_detect.analyze_file(clip, {}, decode_plan(clip), Bright(tmp_path / "whole", checkpoint_s=1))
    with pytest.raises(RuntimeError, match="power cut"):
        scan_detect.analyze_file(clip, {}, decode_plan(clip), Bright(tmp_path / "cut", fail_after=13, checkpoint_s=1))
    state = json.loads((tmp_path / "cut" / scan_detect.STATE).read_text(encoding="utf-8"))
    assert state["next_time"] == 10.0  # the last checkpoint with no candidate open: the second one opens at 10 s
    again = Bright(tmp_path / "cut", checkpoint_s=1)
    resumed = scan_detect.analyze_file(clip, {}, decode_plan(clip), again)
    assert again.calls == 10 and resumed["timing"]["resumed"] and resumed["sampling"]["resumed_at_s"] == [10.0]
    assert summary(resumed) == summary(whole)
    assert resumed["video"]["sha256"] == whole["video"]["sha256"] == hashlib.sha256(clip.read_bytes()).hexdigest()  # the whole file
    observations = [json.loads(line) for line in gzip.open(tmp_path / "cut" / scan_detect.OBSERVATIONS)]
    assert [o["time_s"] for o in observations] == [float(t) for t in range(20)]  # nothing lost, nothing twice


@needs_ffmpeg
def test_the_recording_is_hashed_while_it_is_scanned(clip, tmp_path):
    record = scan_detect.analyze_file(clip, {}, decode_plan(clip), Bright(tmp_path / "vision"))
    assert record["video"]["sha256"] == hashlib.sha256(clip.read_bytes()).hexdigest()
    assert record["timing"]["hash_s"] >= 0 and record["timing"]["hash_read_s"] >= 0
    assert record["sampling"]["decode_path"] == "software, keyframes only"


class Appending(Bright):
    """The detector's stand-in, while the NVR (or someone) writes more of the recording part-way through the scan."""

    def __init__(self, output_dir, video, **extra):
        super().__init__(output_dir, **extra)
        self.video = video

    def __call__(self, images):
        if self.calls == 5:
            with open(self.video, "ab") as handle:
                handle.write(b"more footage")
        return super().__call__(images)


@needs_ffmpeg
def test_a_recording_that_changes_while_it_is_scanned_fails_the_scan(clip, tmp_path):
    with pytest.raises(ValueError, match="changed while it was scanned"):
        scan_detect.analyze_file(clip, {}, decode_plan(clip), Appending(tmp_path / "vision", clip))


def test_the_streamed_hash_stays_just_ahead_of_the_decoder_and_covers_every_byte(tmp_path, monkeypatch):
    import time
    monkeypatch.setattr(scan_detect.StreamedHash, "CHUNK", 1000)
    monkeypatch.setattr(scan_detect.StreamedHash, "AHEAD", 4000)
    data = bytes(random.Random(7).getrandbits(8) for _ in range(100_000))
    (tmp_path / "clip.mp4").write_bytes(data)

    def settled(hasher, expected):
        deadline = time.monotonic() + 5
        while hasher.read < expected and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.05)
        return hasher.read
    hasher = scan_detect.StreamedHash(tmp_path / "clip.mp4", len(data), 100.0)
    assert settled(hasher, 4000) == 4000  # nothing decoded yet: only AHEAD bytes read
    hasher.advance(50.0)  # half the stream decoded
    assert settled(hasher, 54_000) == 54_000
    assert hasher.result() == hashlib.sha256(data).hexdigest() and hasher.read == len(data)
    stopped = scan_detect.StreamedHash(tmp_path / "clip.mp4", len(data), 100.0)
    stopped.stop()
    stopped.thread.join(timeout=5)
    assert not stopped.thread.is_alive() and stopped.read <= 4000


def test_a_pacing_limit_between_whole_bytes_never_ends_the_hash_early(tmp_path, monkeypatch):
    import time
    monkeypatch.setattr(scan_detect.StreamedHash, "CHUNK", 3)
    monkeypatch.setattr(scan_detect.StreamedHash, "AHEAD", 4)
    data = bytes(range(200))
    (tmp_path / "clip.mp4").write_bytes(data)
    hasher = scan_detect.StreamedHash(tmp_path / "clip.mp4", len(data), 400.0)
    hasher.advance(1.0)  # 0.5 bytes past AHEAD
    time.sleep(0.1)
    assert hasher.thread.is_alive() and hasher.read == 4
    assert hasher.result() == hashlib.sha256(data).hexdigest()


@needs_ffmpeg
def test_a_scan_failing_as_it_finishes_stops_its_hash(clip, tmp_path, monkeypatch):
    started = []
    real = scan_detect.StreamedHash

    def tracked(*args):
        started.append(real(*args))
        return started[-1]
    monkeypatch.setattr(scan_detect, "StreamedHash", tracked)
    monkeypatch.setattr(real, "AHEAD", 1)
    saves = []

    def failing(output_dir, state, lines):
        saves.append(1)
        raise OSError("disk full")
    monkeypatch.setattr(scan_detect, "save_state", failing)
    with pytest.raises(OSError, match="disk full"):
        scan_detect.analyze_file(clip, {}, decode_plan(clip), Bright(tmp_path / "vision", checkpoint_s=10_000))
    assert saves and not started[0].thread.is_alive()


@needs_ffmpeg
def test_an_evidence_image_that_cannot_be_written_fails_the_scan_before_its_checkpoint(clip, tmp_path, monkeypatch):
    def broken(image, output, filters, quality=None):
        raise OSError(f"cannot write {output.name}")
    monkeypatch.setattr(scan_detect.media, "encode_frame", broken)
    with pytest.raises(OSError, match="cannot write source_"):
        scan_detect.analyze_file(clip, {}, decode_plan(clip), Bright(tmp_path / "vision", checkpoint_s=1))
    state = json.loads((tmp_path / "vision" / scan_detect.STATE).read_text(encoding="utf-8"))
    assert state["candidates"] == []  # no checkpoint records a candidate whose images were not written


@needs_ffmpeg
def test_a_checkpoint_for_other_settings_or_another_file_is_not_reused(clip, tmp_path):
    scan_detect.analyze_file(clip, {}, decode_plan(clip), Bright(tmp_path / "vision", checkpoint_s=1))
    again = Bright(tmp_path / "vision", checkpoint_s=1, min_samples=3)
    record = scan_detect.analyze_file(clip, {}, decode_plan(clip), again)
    assert again.calls == 20 and not record["timing"]["resumed"] and len(record["events"]) == 1


@needs_ffmpeg
def test_a_verified_checkpoint_at_end_of_file_completes_without_new_frames(clip, tmp_path):
    plan = decode_plan(clip)
    output = tmp_path / "vision"
    first = scan_detect.analyze_file(clip, {}, plan, Bright(output))
    again = Bright(output)

    resumed = scan_detect.analyze_file(clip, {}, plan, again)

    assert again.calls == 0 and resumed["sampling"]["resumed_at_s"] == [20.0]
    assert resumed["observations_count"] == first["observations_count"] and summary(resumed) == summary(first)


@needs_ffmpeg
def test_a_rebuilt_hef_at_the_same_path_invalidates_a_detection_checkpoint(clip, tmp_path):
    output = tmp_path / "vision"
    first = Bright(output, checkpoint_s=1, fail_after=13, hef="detector.hef")
    with pytest.raises(RuntimeError, match="power cut"):
        scan_detect.analyze_file(clip, {}, decode_plan(clip), first)
    assert json.loads((output / scan_detect.STATE).read_text(encoding="utf-8"))["next_time"] > 0

    rebuilt = Bright(output, checkpoint_s=1, hef="detector.hef")
    rebuilt.record["sha256"] = "1" * 64
    result = scan_detect.analyze_file(clip, {}, decode_plan(clip), rebuilt)
    assert not result["timing"]["resumed"] and rebuilt.calls == 20


@needs_ffmpeg
def test_device_sized_batches_give_the_same_record(clip, tmp_path):
    one = scan_detect.analyze_file(clip, {}, decode_plan(clip), Bright(tmp_path / "one"))
    batched = scan_detect.analyze_file(clip, {}, decode_plan(clip), Bright(tmp_path / "batched", batch=6))
    assert summary(batched) == summary(one)


def test_a_hardware_decoder_failing_part_way_finishes_the_file_in_software(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy"); pytest.importorskip("cv2")
    frames = [{"pts": t, "time": float(t), "image": np.full((48, 64, 3), LEVELS.get(t, 40), dtype=np.uint8)} for t in range(20)]
    starts = []

    class Sampler:
        def __init__(self, video, info, plan, resume_at=0.0, threads=2, hwaccel=None):
            self.resume_at, self.hwaccel = resume_at, hwaccel
            self.stats = {"frames": 0, "decode_wait_s": 0.0, "decode_cpu_s": None}
            starts.append((resume_at, hwaccel))

        def __iter__(self):
            for frame in frames:
                if frame["time"] >= self.resume_at:
                    if self.hwaccel and frame["time"] == 7:
                        raise sampling.SamplingError("device lost")
                    yield frame
    monkeypatch.setattr(scan_detect.sampling, "Sampler", Sampler)
    monkeypatch.setattr(scan_detect.media, "encode_frame", lambda image, output, filters, quality=None: output)
    monkeypatch.setattr(scan_detect.sampling, "CACHE", {})
    plan = {"mode": "all", "reason": "test", "sample_fps": 1.0, "threads": 1, "hwaccel": "vaapi", "hwaccel_reason": "probe",
            "info": {"width": 64, "height": 48, "duration": 20.0, "start_time": 0.0}}
    (tmp_path / "clip.mkv").write_bytes(b"stand-in")
    record = scan_detect.analyze_file(tmp_path / "clip.mkv", {}, plan, Bright(tmp_path / "vision"))
    assert starts == [(0.0, "vaapi"), (7.0, None)]
    assert record["sampling"]["hwaccel"] is None and "vaapi failed part-way" in record["sampling"]["hwaccel_reason"]
    assert [(e["start_s"], e["end_s"], e["peak_s"]) for e in record["events"]] == [(1.0, 7.0, 4.0), (9.0, 12.0, 10.0)]


def test_the_grouping_followed_frame_by_frame_matches_group_candidates():
    rng = random.Random(7)
    for _ in range(200):
        time, observations = 0.0, []
        for index in range(rng.randint(0, 40)):
            time = round(time + rng.choice([1, 1, 1, 2, 3, 5]), 3)
            observations.append({"frame_index": index, "time_s": time, "image_path": "",
                                 "proximity_pairs": [{"gap_person_height_ratio": rng.choice([0.1, 0.2, 0.2, 0.3])}]})
        written = []
        groups = scan_detect.Candidates(2.1, 2, lambda obs, image, peak: written.append((obs["time_s"], peak)))
        for obs in observations:
            groups.idle(obs["time_s"])
            groups.add(obs, None)
        groups.idle(float("inf"))
        expected = []
        for event in compact_vision.group_candidates(observations, 1e9, 2.1, 2):
            evidence = event["evidence"]
            shown = evidence if len(evidence) <= 3 else [evidence[0], next(e for e in evidence if e["time_s"] == event["peak_s"]), evidence[-1]]
            expected += [(e["time_s"], e["time_s"] == event["peak_s"]) for e in {e["time_s"]: e for e in shown}.values()]
        assert sorted(written) == sorted(expected)


def test_scan_settings_are_checked_before_anything_is_opened(tmp_path):
    with pytest.raises(ValueError, match="compact detector"):
        scan_detect.check_settings({"backend": "grounding-dino"})
    with pytest.raises(ValueError, match="sampling rates"):
        scan_detect.analyze_file(tmp_path / "clip.mkv", {}, {"sample_fps": 2.0, "info": {}}, Bright(tmp_path))


@needs_ffmpeg
def test_the_onnx_detector_on_a_sample_matches_the_frozen_single_clip_path(tmp_path):
    pytest.importorskip("onnxruntime"); pytest.importorskip("cv2")
    sample = ROOT / "data" / "samples" / "warehouse-2.mp4"
    settings = compact_settings(output_dir=str(tmp_path / "scan"))
    record = scan_detect.analyze_file(sample, settings, decode_plan(sample))
    frozen = compact_vision.analyze_video(str(sample), {**settings, "output_dir": str(tmp_path / "frozen")})
    observations = [json.loads(line) for line in gzip.open(tmp_path / "scan" / scan_detect.OBSERVATIONS)]
    assert record["sampling"]["mode"] == "keyframes"
    assert record["model"]["sha256"] == frozen["model"]["sha256"] and record["video"]["sha256"] == frozen["video"]["sha256"]
    if decoders_agree(sample):
        assert [(o["time_s"], o["detections"]) for o in observations] == [(o["time_s"], o["detections"]) for o in frozen["observations"]]
        key = lambda events: [(e["start_s"], e["end_s"], e["peak_s"], [(x["time_s"], x["pairs"]) for x in e["evidence"]]) for e in events]
        assert key(record["events"]) == key(frozen["events"])
        return
    # OpenCV's Windows wheels (4.10 to 5.0) convert YUV to BGR differently from the ffmpeg CLI (up to 9 levels per
    # channel on the samples; on Linux the two are byte-identical), so the frozen path's pixels differ there and its
    # boxes move by up to about 13 px and its confidences by up to 0.09 on the three samples. The same objects must
    # still be found on the same frames and grouped into the same candidates.
    assert [o["time_s"] for o in observations] == [o["time_s"] for o in frozen["observations"]]
    assert ([[d["class_name"] for d in o["detections"]] for o in observations]
            == [[d["class_name"] for d in o["detections"]] for o in frozen["observations"]])
    key = lambda events: [(e["start_s"], e["end_s"], e["peak_s"], [x["time_s"] for x in e["evidence"]]) for e in events]
    assert key(record["events"]) == key(frozen["events"])


def decoders_agree(video):
    """Whether OpenCV's sequential read and the ffmpeg CLI give the same BGR pixels for the first frame."""
    import subprocess
    import cv2
    import numpy as np
    from tracebrief import media
    capture = cv2.VideoCapture(str(video))
    ok, image = capture.read()
    capture.release()
    raw = subprocess.run([media.ffmpeg(), "-hide_banner", "-loglevel", "error", "-i", str(video), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"], capture_output=True, check=True).stdout
    return ok and np.array_equal(np.frombuffer(raw, np.uint8).reshape(image.shape), image)
