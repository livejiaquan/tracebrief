"""Scan sampling: keyframe or every-frame decoding, stream timestamps, resume, and hardware decode with a logged fallback."""
import io
import subprocess
from types import SimpleNamespace

import pytest

from conftest import make_video, needs_ffmpeg
from tracebrief import media, sampling

INFO = {"fps": 30.0, "start_time": 0.0, "width": 64, "height": 48}


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(sampling, "CACHE", {})


@pytest.mark.parametrize("keys, sample_fps, mode", [
    ([0, 1, 2, 3, 4], 1.0, "keyframes"),          # a keyframe every sampling interval
    ([0, 0.5, 1, 1.5, 2], 1.0, "keyframes"),      # more often than needed
    ([0, 1.0167, 2.0], 1.0, "keyframes"),         # within half a frame of the interval
    ([0, 2, 4, 6], 1.0, "all"),                   # a 2 s GOP would halve the sampling rate
    ([0, 1, 2, 3], 2.0, "all"),                   # sampling twice a second
    ([0], 1.0, "all"),                            # cannot tell
    ([], 1.0, "all"),
])
def test_keyframes_only_when_they_are_no_further_apart_than_the_interval(keys, sample_fps, mode):
    chosen = sampling.plan(INFO, keys, sample_fps)
    assert chosen["mode"] == mode and chosen["interval_s"] == 1 / sample_fps and chosen["reason"]


def test_the_site_file_can_force_a_mode():
    assert sampling.plan(INFO, [0, 4, 8], 1.0, "keyframes")["mode"] == "keyframes"
    assert sampling.plan(INFO, [0, 1, 2], 1.0, "all")["mode"] == "all"


@pytest.mark.parametrize("time_s, sample_fps, expected", [(0.0, 1, 1.0), (0.9995, 1, 2.0), (3.4, 1, 4.0), (1.2, 2, 1.5), (7.0, 0.5, 8.0)])
def test_next_sampling_time_follows_the_select_grid(time_s, sample_fps, expected):
    assert sampling.next_time(time_s, sample_fps) == pytest.approx(expected)


def test_the_command_skips_non_keyframes_seeks_keeps_timestamps_and_downloads_hardware_frames(monkeypatch):
    monkeypatch.setattr(sampling, "passthrough", lambda: ["-fps_mode", "passthrough"])
    plan = {**sampling.plan(INFO, [0, 1, 2], 1.0), "info": INFO}
    command = sampling.command("clip.mp4", {**INFO, "start_time": 1.5}, plan, resume_at=5.0, threads=3, hwaccel="vaapi")
    before_input = command[:command.index("-i")]
    assert ["-hwaccel", "vaapi"] == before_input[before_input.index("-hwaccel"):][:2]
    assert "-skip_frame" in before_input and before_input[before_input.index("-skip_frame") + 1] == "nokey"
    assert before_input[before_input.index("-ss") + 1] == "4.000" and "-copyts" in before_input
    assert before_input[before_input.index("-threads") + 1] == "3"
    filters = command[command.index("-vf") + 1]
    assert filters.startswith("hwdownload,format=nv12,select=") and filters.endswith(",showinfo")
    assert "t-1.500000000" in filters and "max(ld(0),5.000000000)" in filters  # the grid starts at the stream start
    assert command[-7:] == ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    software = sampling.command("clip.mp4", INFO, {**plan, "mode": "all"})
    assert "-skip_frame" not in software and "-ss" not in software and "-hwaccel" not in software


def runs(replies):
    """A fake _run: reply (returncode, stdout, stderr) by the first matching word of the command."""
    def run(command, timeout=60):
        for word, (code, out, err) in replies.items():
            if word in command:
                return subprocess.CompletedProcess(command, code, stdout=out, stderr=err)
        raise AssertionError(command)
    return run


def test_hardware_decoding_falls_back_to_software_with_the_reasons(monkeypatch, capsys):
    monkeypatch.setattr(sampling.os, "name", "posix")
    monkeypatch.setattr(sampling, "_run", runs({"-hwaccels": (0, "Hardware acceleration methods:\nvaapi\nvulkan\n", ""),
                                                "vaapi": (1, "", "Device creation failed: -22.\nError opening output files")}))
    method, reason = sampling.choose_hwaccel("clip.mp4", "auto", "h264")
    assert method is None
    assert reason == "software decoding; vaapi: Error opening output files"  # qsv is never tried on its own
    assert "software decoding" in capsys.readouterr().err  # logged once
    assert sampling.choose_hwaccel("clip.mp4", "auto", "h264") == (None, reason)  # cached per codec


def test_a_hardware_decoder_that_decodes_a_test_second_is_used(monkeypatch):
    monkeypatch.setattr(sampling.os, "name", "nt")
    monkeypatch.setattr(sampling, "_run", runs({"-hwaccels": (0, "Hardware acceleration methods:\nd3d11va\nqsv\n", ""),
                                                "d3d11va": (0, "", "")}))
    assert sampling.choose_hwaccel("clip.mp4", "auto", "h264")[0] == "d3d11va"
    sampling.forget_hwaccel("d3d11va")  # after a mid-file failure later files decode in software
    assert sampling.choose_hwaccel("clip.mp4", "auto", "h264")[0] is None
    assert sampling.choose_hwaccel("clip.mp4", "off")[1] == "hardware decoding is off in the site file"


def test_every_frame_on_the_hardware_decoder_selects_before_the_download(monkeypatch):
    monkeypatch.setattr(sampling, "passthrough", lambda: ["-fps_mode", "passthrough"])
    plan = {**sampling.plan(INFO, [0, 2, 4], 1.0), "info": INFO}
    assert plan["mode"] == "all"
    command = sampling.command("clip.mp4", INFO, plan, hwaccel="d3d11va")
    filters = command[command.index("-vf") + 1]
    assert filters.startswith("select=") and filters.endswith(",hwdownload,format=nv12,showinfo")
    assert "-skip_frame" not in command and command[command.index("-hwaccel") + 1] == "d3d11va"
    software = sampling.command("clip.mp4", INFO, plan)
    assert "hwdownload" not in software[software.index("-vf") + 1]


def decoders_tried(monkeypatch, name="nt", compiled="d3d11va\nqsv\n", works=("d3d11va",)):
    """A fake ffmpeg whose test decode works for the methods in works; returns the methods test-decoded."""
    tried = []

    def run(command, timeout=60):
        if "-hwaccels" in command:
            return subprocess.CompletedProcess(command, 0, stdout="Hardware acceleration methods:\n" + compiled, stderr="")
        method = command[command.index("-hwaccel") + 1]
        tried.append(method)
        return subprocess.CompletedProcess(command, 0 if method in works else 1, stdout="", stderr="" if method in works else "failed")
    monkeypatch.setattr(sampling.os, "name", name)
    monkeypatch.setattr(sampling, "_run", run)
    return tried


@pytest.mark.parametrize("codec, keys, requested, method, path", [
    ("h264", [0, 1, 2], "auto", None, "software, keyframes only"),            # 1 s keyframes: keyframe-only software
    ("h264", [0, 2, 4], "auto", "d3d11va", "d3d11va, every frame, select before download"),  # 2 s keyframes
    ("hevc", [0, 1, 2], "auto", "d3d11va", "d3d11va, keyframes only"),        # H.265: the hardware decoder
    ("hevc", [0, 2, 4], "auto", "d3d11va", "d3d11va, every frame, select before download"),
    ("h264", [0, 1, 2], "d3d11va", "d3d11va", "d3d11va, keyframes only"),     # the site forces the hardware decoder
    ("hevc", [0, 2, 4], "off", None, "software, every frame"),                # the site forces software
])
def test_the_decoder_is_chosen_per_file_from_codec_and_keyframe_gap(monkeypatch, codec, keys, requested, method, path):
    tried = decoders_tried(monkeypatch)
    info = {**INFO, "codec": codec}
    plan = sampling.plan(info, keys, 1.0)
    chosen, reason = sampling.choose_decoder("clip.mp4", info, plan, requested)
    assert chosen == method and reason and sampling.decode_path(plan["mode"], chosen) == path
    assert "qsv" not in tried and tried == ([method] if method else [])


def test_without_a_working_hardware_decoder_the_file_is_decoded_in_software_never_on_qsv(monkeypatch):
    tried = decoders_tried(monkeypatch, works=("qsv",))
    info = {**INFO, "codec": "hevc"}
    plan = sampling.plan(info, [0, 2, 4], 1.0)
    chosen, reason = sampling.choose_decoder("clip.mp4", info, plan)
    assert chosen is None and tried == ["d3d11va"] and "d3d11va: failed" in reason
    assert sampling.decode_path(plan["mode"], chosen) == "software, every frame"
    linux = decoders_tried(monkeypatch, name="posix", compiled="vaapi\nqsv\n", works=("qsv",))
    sampling.CACHE.clear()
    assert sampling.choose_decoder("clip.mp4", info, plan)[0] is None and linux == ["vaapi"]


def test_a_quiet_fallback_to_software_does_not_count_as_hardware(monkeypatch):
    monkeypatch.setattr(sampling, "_run", runs({"vaapi": (0, "", "[h264] Failed setup for format vaapi: hwaccel initialisation returned error.\n")}))
    assert "Failed setup" in sampling.check_hwaccel("clip.mp4", "vaapi")


@needs_ffmpeg
def test_probe_reads_the_stream_and_refuses_a_file_without_video(tmp_path):
    video = make_video(tmp_path / "clip.mkv", [40] * 20, offset=1.5)
    info = sampling.probe(video)
    assert (info["width"], info["height"], info["fps"]) == (64, 48, 10.0) and info["start_time"] == pytest.approx(1.5)
    (tmp_path / "notes.mp4").write_text("not a video", encoding="utf-8")
    with pytest.raises(ValueError, match="no readable video stream"):
        sampling.probe(tmp_path / "notes.mp4")


@needs_ffmpeg
def test_keyframe_and_every_frame_decoding_keep_the_same_frames_at_the_same_times(tmp_path):
    pytest.importorskip("numpy")
    video = make_video(tmp_path / "clip.avi", [(n * 7) % 250 for n in range(60)], codec="mpeg4", gop=10)
    info = sampling.probe(video)
    plan = sampling.plan(info, sampling.keyframes(video), 1.0)
    assert plan["mode"] == "keyframes" and plan["keyframe_gap_s"] == pytest.approx(1.0)
    keyframes = list(sampling.Sampler(video, info, plan, threads=1))
    every = list(sampling.Sampler(video, info, {**plan, "mode": "all"}, threads=1))
    assert [f["time"] for f in keyframes] == [f["time"] for f in every] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert all((a["image"] == b["image"]).all() for a, b in zip(keyframes, every))
    assert keyframes[0]["image"].flags.writeable and keyframes[0]["image"].shape == (48, 64, 3)


@needs_ffmpeg
def test_frames_are_those_opencv_returns(tmp_path):
    cv2 = pytest.importorskip("cv2")
    video = make_video(tmp_path / "clip.avi", [(n * 7) % 250 for n in range(40)], codec="mpeg4", gop=10)
    capture, reference, index = cv2.VideoCapture(str(video)), [], 0
    while capture.grab():
        if index % 10 == 0:
            reference.append(capture.retrieve()[1])
        index += 1
    capture.release()
    info = sampling.probe(video)
    frames = list(sampling.Sampler(video, info, sampling.plan(info, sampling.keyframes(video), 1.0), threads=1))
    assert len(frames) == len(reference) and all((f["image"] == r).all() for f, r in zip(frames, reference))


@needs_ffmpeg
def test_variable_frame_rate_keeps_true_times_where_index_over_fps_drifts(tmp_path):
    pytest.importorskip("numpy")
    video = make_video(tmp_path / "vfr.mkv", [n * 4 for n in range(60)], drop_after=30)  # 10 fps, then 5 fps
    info = sampling.probe(video)
    frames = list(sampling.Sampler(video, info, sampling.plan(info, [], 1.0), threads=1))
    assert [f["time"] for f in frames] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    # Each kept frame is the source frame shown at that time (grey level 4 x its original index).
    assert [round(float(f["image"].mean()) / 4) for f in frames] == [0, 10, 20, 30, 40, 50]
    kept = 30 + (60 - 30) // 2
    assert kept / info["duration"] != 10  # a single fps would put the later frames at the wrong times


@needs_ffmpeg
def test_a_resumed_run_continues_with_exactly_the_remaining_frames(tmp_path):
    pytest.importorskip("numpy")
    video = make_video(tmp_path / "clip.mkv", [n * 4 for n in range(60)], offset=2.0)
    info = sampling.probe(video)
    assert info["start_time"] == pytest.approx(2.0)
    plan = {**sampling.plan(info, [], 1.0), "info": info}
    full = list(sampling.Sampler(video, info, plan, threads=1))
    resumed = list(sampling.Sampler(video, info, plan, resume_at=sampling.next_time(2.0, 1.0), threads=1))
    assert [f["time"] for f in full] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]  # from the stream start, not the 2 s offset
    assert [f["time"] for f in resumed] == [3.0, 4.0, 5.0]
    assert all((a["image"] == b["image"]).all() for a, b in zip(full[3:], resumed))


@needs_ffmpeg
def test_a_failed_decode_names_the_file(tmp_path):
    pytest.importorskip("numpy")
    video = make_video(tmp_path / "clip.mkv", [40] * 20)
    info = {**sampling.probe(video), "width": 32}  # wrong size: ffmpeg's frames do not fit
    with pytest.raises(sampling.SamplingError, match="clip.mkv"):
        list(sampling.Sampler(video, info, {**sampling.plan(info, [], 1.0)}, threads=1))


@needs_ffmpeg
def test_a_damaged_frame_is_noted_and_the_readable_frames_are_kept(tmp_path):
    pytest.importorskip("numpy")
    video = make_video(tmp_path / "clip.mkv", [40] * 30)
    info = sampling.probe(video)
    data = video.read_bytes()
    jpeg_start = data.index(b"\xff\xd8", data.index(b"\xff\xd8") + 2)
    jpeg_end = data.index(b"\xff\xd9", jpeg_start) + 2
    video.write_bytes(data[:jpeg_start] + bytes(jpeg_end - jpeg_start) + data[jpeg_end:])
    sampler = sampling.Sampler(video, info, sampling.plan(info, [], 1.0), threads=1)
    assert list(sampler)
    assert sampler.stats["decode_error"]


def test_a_successful_ffmpeg_exit_without_decoded_frames_is_an_error(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    monkeypatch.setattr(sampling, "passthrough", lambda: ["-fps_mode", "passthrough"])
    monkeypatch.setattr(sampling, "_wait", lambda process: (0, None))
    process = SimpleNamespace(stdout=io.BytesIO(), stderr=io.BytesIO(), poll=lambda: 0)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    info = {**INFO, "time_base": "1/30", "start_pts": 0, "duration": 30.0}

    with pytest.raises(sampling.SamplingError, match="No video frames.*clip.mkv"):
        list(sampling.Sampler(tmp_path / "clip.mkv", info, sampling.plan(info, [], 1.0)))


@needs_ffmpeg
def test_a_truncated_container_can_still_yield_readable_frames(tmp_path):
    pytest.importorskip("numpy")
    video = make_video(tmp_path / "clip.mkv", [40] * 200)
    data = video.read_bytes()
    video.write_bytes(data[:len(data) // 2])
    info = sampling.probe(video)

    frames = list(sampling.Sampler(video, info, sampling.plan(info, [], 1.0), threads=1))
    assert 0 < len(frames) < info["duration"]


@needs_ffmpeg
def test_forced_keyframe_sampling_accepts_a_tail_between_keyframes(tmp_path):
    pytest.importorskip("numpy")
    video = make_video(tmp_path / "clip.avi", [40] * 59, codec="mpeg4", gop=30)
    info = sampling.probe(video)
    plan = sampling.plan(info, sampling.keyframes(video), 1.0, decode="keyframes")
    assert [frame["time"] for frame in sampling.Sampler(video, info, plan, threads=1)] == [0.0, 3.0]


@needs_ffmpeg
def test_keyframe_sampling_finishes_without_decoding_the_tail_again(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    video = make_video(tmp_path / "clip.mkv", [40] * 60, codec="mpeg4", gop=30)
    info = sampling.probe(video)
    plan = sampling.plan(info, sampling.keyframes(video), 1.0, decode="keyframes")
    popen, attempts = subprocess.Popen, []

    def start(command, *args, **kwargs):
        if command[0] == media.ffmpeg() and "-i" in command:
            attempts.append(command)
        return popen(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", start)
    assert [f["time"] for f in sampling.Sampler(video, info, plan, threads=1)] == [0.0, 3.0]
    assert len(attempts) == 1


@pytest.mark.parametrize("code", [0, 1])
def test_an_empty_resume_after_the_last_timestamp_checks_the_decoder_exit(tmp_path, monkeypatch, code):
    pytest.importorskip("numpy")
    monkeypatch.setattr(sampling, "passthrough", lambda: ["-fps_mode", "passthrough"])
    monkeypatch.setattr(sampling, "resume_point", lambda *args: None)
    monkeypatch.setattr(sampling, "_wait", lambda process: (code, None))
    process = SimpleNamespace(stdout=io.BytesIO(),
                              stderr=io.BytesIO(b"Output file is empty, nothing was encoded\n"), poll=lambda: code)
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    info = {**INFO, "time_base": "1/30", "start_pts": 0, "duration": 30.0}
    plan = sampling.plan(info, [], 1.0, decode="keyframes")
    sampler = sampling.Sampler(tmp_path / "clip.mkv", info, plan, resume_at=15.0)

    if code:
        with pytest.raises(sampling.SamplingError, match="ffmpeg exited with code 1 on clip.mkv"):
            list(sampler)
    else:
        assert list(sampler) == []


@needs_ffmpeg
def test_b_frames_keep_their_presentation_times(tmp_path):
    pytest.importorskip("numpy")
    video = tmp_path / "b-frames.mp4"
    subprocess.run([media.ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x48:r=10:d=6",
                    "-c:v", "mpeg4", "-bf", "2", str(video)], check=True)
    info = sampling.probe(video)
    plan = sampling.plan(info, [], 1.0)
    assert [f["time"] for f in sampling.Sampler(video, info, plan, threads=1)] == list(range(6))
    assert list(sampling.Sampler(video, info, plan, resume_at=6.0, threads=1)) == []


@needs_ffmpeg
def test_a_held_final_frame_can_extend_past_the_last_timestamp(tmp_path):
    pytest.importorskip("numpy")
    video = tmp_path / "held-frame.mp4"
    subprocess.run([media.ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x48:r=2:d=2",
                    "-c:v", "mpeg4", "-bf", "0", "-bsf:v", r"setts=duration=if(eq(N\,3)\,6/TB\,DURATION)",
                    str(video)], check=True)
    info = sampling.probe(video)
    assert info["duration"] > 6
    plan = sampling.plan(info, [], 2.0)
    assert [f["time"] for f in sampling.Sampler(video, info, plan, threads=1)] == [0.0, 0.5, 1.0, 1.5]
    assert list(sampling.Sampler(video, info, plan, resume_at=2.0, threads=1)) == []
