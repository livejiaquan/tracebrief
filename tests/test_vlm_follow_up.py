"""The description as a follow-up turn on the look-v2-fast verdict's context (fake hailo_platform, no device).

Only the call pattern changes: the verdict and description requests are the frozen look_fast texts, and a description
that cannot be asked on the kept context is asked with the crop, as before.
"""
import pytest

from tracebrief import device_pipeline, hailo_backend, look_fast

DESCRIBE_TURN = [{"role": "user", "content": [{"type": "text", "text": look_fast.DESCRIBE_PROMPT}]}]


@pytest.fixture
def vlm(fake_hailo, tmp_path):
    pytest.importorskip("numpy")
    fake = fake_hailo()
    hef = tmp_path / "vlm.hef"
    hef.write_bytes(b"hef")
    return fake, hailo_backend.HailoVLM(hailo_backend.shared_vdevice(fake), hef)


def crop(shade=90):
    from PIL import Image
    return Image.new("RGB", (120, 80), (shade, shade, shade))


def test_a_description_right_after_its_verdict_is_a_follow_up_without_the_image(vlm):
    fake, model = vlm
    verdict = model.quick_check(crop(), keep_context=True)
    described = model.describe(crop())
    look_call, describe_call = fake.vlms[0].calls
    assert look_call["prompt"][1]["content"][1]["text"] == look_fast.PROMPT and verdict["answer"] == {"forklift": "yes", "person": "yes"}
    assert describe_call["prompt"] == DESCRIBE_TURN and describe_call["frames"] == []
    assert describe_call["max_generated_tokens"] == look_fast.DESCRIBE_TOKENS and describe_call["do_sample"] is False
    assert described["context"] == "follow-up" and described["description"] == "A worker walks beside a forklift in the aisle."
    # Cleared before the verdict, kept for the description, cleared after it.
    assert fake.vlms[0].events == ["clear", "generate", "generate", "clear"] and fake.follow_ups == 1
    assert model.kept is None


def test_a_failed_follow_up_falls_back_to_the_separate_request_with_the_crop(vlm, capsys):
    fake, model = vlm
    fake.follow_up_error = fake.HailoRTException("HAILO_INVALID_OPERATION")
    model.quick_check(crop(), keep_context=True)
    described = model.describe(crop())
    _, separate = fake.vlms[0].calls  # the follow-up was attempted (follow_ups) and raised
    assert fake.follow_ups == 1 and separate["prompt"] == model.image_prompt(look_fast.DESCRIBE_PROMPT)
    assert (separate["frames"][0] == fake.vlms[0].calls[0]["frames"][0]).all()  # the same crop
    assert described["context"] == "separate" and "HAILO_INVALID_OPERATION" in described["follow_up_error"]
    assert described["description"] == "A worker walks beside a forklift in the aisle."
    assert "follow-up description failed" in capsys.readouterr().err


def test_an_empty_follow_up_falls_back_too(vlm):
    fake, model = vlm
    model.quick_check(crop(), keep_context=True)
    reply = fake.reply
    fake.reply = lambda prompt, frames: "" if not frames else reply(prompt, frames)
    described = model.describe(crop())
    assert described["context"] == "separate" and described["follow_up_error"] == "empty reply"
    assert described["description"] == "A worker walks beside a forklift in the aisle."


@pytest.mark.parametrize("between", ["another crop", "no kept context", "a draft in between"])
def test_otherwise_the_description_is_asked_with_the_crop_as_before(vlm, between):
    fake, model = vlm
    model.quick_check(crop(), keep_context=between != "no kept context")
    if between == "a draft in between":
        model.generate([{"role": "system", "content": [{"type": "text", "text": "s"}]},
                        {"role": "user", "content": [{"type": "text", "text": "u"}]}], [], 8)
    described = model.describe(crop(200) if between == "another crop" else crop())
    call = fake.vlms[0].calls[-1]
    assert described["context"] == "separate" and "follow_up_error" not in described
    assert call["prompt"] == model.image_prompt(look_fast.DESCRIBE_PROMPT) and len(call["frames"]) == 1
    assert fake.follow_ups == 0 and fake.vlms[0].events[-1] == "clear"


def test_a_failed_verdict_keeps_no_context(vlm):
    fake, model = vlm
    fake.follow_up_error = None
    original = fake.vlms[0].generate

    def broken(**kwargs):
        raise fake.HailoRTException("USB transfer failed")
    fake.vlms[0].generate = broken
    with pytest.raises(fake.HailoRTException):
        model.quick_check(crop(), keep_context=True)
    fake.vlms[0].generate = original
    assert model.kept is None and fake.vlms[0].events[-1] == "clear"


class Runtime:
    look_mode = "fast"

    def __init__(self, model):
        self.vlm = model
        self.models = {"vlm": {"file": "vlm.hef", "sha256": "0" * 64}}


EVENT = {"id": "event-001", "vision_record": {"peak_s": 2.0, "evidence": [
    {"time_s": 2.0, "pairs": [{"person_bbox": [10, 10, 40, 70], "forklift_bbox": [30, 20, 90, 70], "gap_px": 0}]}]}}


def check(model, tmp_path, describe_now):
    import json

    def make_crop(video, seconds, region, output, fps=None):
        output.parent.mkdir(parents=True, exist_ok=True)
        crop().save(output)
        return output
    event = json.loads(json.dumps(EVENT))
    return device_pipeline.visual_check(Runtime(model), event, tmp_path / "clip.mp4", (640, 480), tmp_path / "frames",
                                        "/media/jobs/x/frames", make_crop=make_crop, describe_now=describe_now)


def test_a_check_described_now_carries_its_description_and_how_it_was_asked(vlm, tmp_path):
    fake, model = vlm
    result = check(model, tmp_path, describe_now=True)
    assert result["status"] == "confirmed" and result["description_pending"] is False
    assert result["description"] == "A worker walks beside a forklift in the aisle." and result["description_context"] == "follow-up"
    assert result["description_prompt_version"] == look_fast.DESCRIBE_VERSION and result["description_ttft_s"] is not None
    assert [len(call["frames"]) for call in fake.vlms[0].calls] == [1, 0]  # one image prefill for both
    assert not device_pipeline.needs_description({"visual_check": result})


def test_a_check_left_for_later_is_described_from_the_saved_crop_with_the_image(vlm, tmp_path):
    fake, model = vlm
    result = check(model, tmp_path, describe_now=False)
    assert result["description_pending"] is True and len(fake.vlms[0].calls) == 1 and model.kept is None
    event = {"visual_check": result}
    described = device_pipeline.describe(Runtime(model), event, tmp_path / "frames")
    assert described["description_context"] == "separate" and len(fake.vlms[0].calls[-1]["frames"]) == 1
