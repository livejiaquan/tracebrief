"""look-v2-fast: the look-v2 questions with a two-word answer, and look-v2's description request on its own.

The device spends about 0.25 s per generated token (UGen300 at 0.9 A), and a look-v2 answer is about 50 tokens, most
of them the description. look-v2-fast asks the same two questions (forklift visible, person visible) for a two-word
answer, so the verdict costs the prompt and image prefill plus a few tokens; the description is asked for separately,
with look-v2's description request, only when someone needs it. look_prompt.PROMPT (look-v2) is unchanged.
Chosen on dev crops under data/evaluation/stage2/device/look-fast/PREREG.json.
"""
from __future__ import annotations

import re

PROMPT_VERSION = "look-v2-fast"
PROMPT = (  # dev variant v5 (data/evaluation/stage2/device/look-fast/dev/ITERATIONS.json), fixed before the test run
    "This image is cropped from a warehouse CCTV frame. Answer two questions, each with one word.\n"
    "Is a forklift or similar powered industrial truck visible?\n"
    "Is a person visible?\n"
    "Answer each question with yes or no, in this order, separated by a space. Write nothing else, no explanation."
)
DESCRIBE_VERSION = "look-v2-describe"
# look-v2's description request (look_prompt.PROMPT, its "description" line), asked as a plain sentence.
DESCRIBE_PROMPT = (
    "This image is cropped from a warehouse CCTV frame. In one short sentence, at most 20 words, say where the person is "
    "relative to the forklift and what each is doing. Describe only what is visible."
)
VERDICT_TOKENS = 6
DESCRIBE_TOKENS = 64
ANSWER = r"(yes|no|y|n)"
TWO = re.compile(rf"^\W*{ANSWER}\b\W+{ANSWER}\b", re.I)
WORD = {"y": "yes", "yes": "yes", "n": "no", "no": "no"}


def parse(text: str) -> dict:
    """{"forklift": "yes"|"no", "person": "yes"|"no"} from a two-word reply ("yes no", "Y N", "Yes, no.")."""
    match = TWO.match(text or "")
    if not match:
        raise ValueError(f"No two yes/no answers in model output: {text!r}")
    return {"forklift": WORD[match.group(1).lower()], "person": WORD[match.group(2).lower()]}


class VerdictEnd:
    """Stop reading once a non-word character follows the second complete yes/no answer.

    Same interface as hailo_backend.ObjectEnd: feed(piece) returns the end index in the reply, or None.
    """

    PATTERN = re.compile(rf"{TWO.pattern}(?=\W)", TWO.flags)

    def __init__(self):
        self.text, self.end = "", None

    def feed(self, piece: str) -> int | None:
        if self.end is None:
            self.text += piece
            match = self.PATTERN.match(self.text)
            if match:
                self.end = match.end()
        return self.end


class SentenceEnd:
    """Stop reading a description at the end of its first sentence (the request is for one sentence).

    The end is a ".", "!" or "?" followed by whitespace or "<" (the end token), or a line break after some text. On the
    device Qwen2-VL-2B went on with more sentences to the token limit (18 s for 64 tokens on dev crops).
    """

    END = re.compile(r"\S[.!?](?=[\s<])|\S(?=\n)")

    def __init__(self):
        self.text, self.end = "", None

    def feed(self, piece: str) -> int | None:
        if self.end is None:
            self.text += piece
            match = self.END.search(self.text)
            if match:
                self.end = match.end()
        return self.end


def describe_text(text: str) -> str:
    """The description as shown: whitespace collapsed, at most 40 words (look_prompt.parse's cut)."""
    words = (text or "").replace("```", " ").split()
    if not words:
        raise ValueError("Missing description.")
    return " ".join(words[:40])
