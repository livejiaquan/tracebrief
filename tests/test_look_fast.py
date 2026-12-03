"""look-v2-fast: the two-word verdict prompt, where reading stops, and the description request (no model is run)."""
import json
from pathlib import Path

import pytest

from tracebrief import hailo_backend, look_fast, look_prompt

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "data" / "evaluation" / "stage2" / "device" / "look-fast"


def test_the_fast_prompt_is_the_dev_selected_variant_and_look_v2_is_unchanged():
    iterations = json.loads((RECORD / "dev" / "ITERATIONS.json").read_text(encoding="utf-8"))
    chosen = next(i for i in iterations["iterations"] if i["version"] == iterations["selected"])
    assert look_fast.PROMPT == chosen["prompt"]
    meta = json.loads((RECORD / "test" / "meta.json").read_text(encoding="utf-8"))
    assert meta["prompts"]["look-v2-fast"]["text"] == look_fast.PROMPT  # the text the test run used
    assert meta["prompts"]["describe"]["text"] == look_fast.DESCRIBE_PROMPT
    assert look_prompt.PROMPT_VERSION == "look-v2" and "description" in look_prompt.PROMPT


@pytest.mark.parametrize("reply, answer", [("Yes. Yes", ("yes", "yes")), ("No, No", ("no", "no")), ("yes no", ("yes", "no")),
                                           ("Y N", ("yes", "no")), ('"no yes', ("no", "yes"))])
def test_two_word_replies_are_read(reply, answer):
    assert look_fast.parse(reply) == {"forklift": answer[0], "person": answer[1]}


@pytest.mark.parametrize("reply", ["Yes", "Yes, a forklift", "", "Maybe yes"])
def test_replies_without_two_answers_are_unreadable(reply):
    with pytest.raises(ValueError):
        look_fast.parse(reply)


def test_reading_stops_after_the_second_complete_answer():
    scan = look_fast.VerdictEnd()
    assert [scan.feed(t) for t in ["Yes", ".", " Yes"]] == [None, None, None]  # "Yes" could still become "Yesterday"
    assert scan.feed("<|im_end|>") == len("Yes. Yes")


@pytest.mark.parametrize("suffix", ["_", "1", "é"])
def test_reading_does_not_stop_inside_a_word(suffix):
    scan = look_fast.VerdictEnd()
    assert scan.feed("yes YES") is None
    assert scan.feed(suffix + " ") is None
    with pytest.raises(ValueError):
        look_fast.parse(scan.text)


def test_a_description_ends_at_its_first_sentence():
    scan = look_fast.SentenceEnd()
    text = ["A worker", " stands beside", " the forklift", ".", " The forklift", " is parked."]
    ends = [scan.feed(t) for t in text]
    assert ends[3] is None and ends[4] == len("A worker stands beside the forklift.")
    assert look_fast.describe_text("  A  worker\nstands. ") == "A worker stands."
    with pytest.raises(ValueError):
        look_fast.describe_text(" ")


class Stream:
    def __init__(self, tokens):
        self.tokens, self.read = tokens, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        for token in self.tokens:
            self.read.append(token)
            yield token


class Model:
    def clear_context(self):
        pass


def test_read_reply_takes_the_scan_that_ends_the_answer():
    stream = Stream(["Yes", ".", " No", "<|im_end|>", "never", "read"])
    reply = hailo_backend.read_reply(Model(), lambda: stream, look_fast.VerdictEnd())
    assert reply["text"] == "Yes. No" and reply["tokens"] == 4 and reply["stopped_at_object_end"] is True
    assert stream.read == ["Yes", ".", " No", "<|im_end|>"]
    default = hailo_backend.read_reply(Model(), lambda: Stream(['{"a": 1}', " trailer"]))
    assert default["text"] == '{"a": 1}'  # the JSON end, as before
