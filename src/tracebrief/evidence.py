"""Evidence links of a brief: every sentence of its overview must point at something in the record.

The overview is split into sentences (the title is not checked). A sentence is supported when it
- restates the detector record: the sentence generation.timeline writes, or one observation's text
  word for word;
- restates the visual check, which the app shows as a model note: the wording matches when either
  text contains a negation. Otherwise most of its words are the description's, and most of the
  description's words are in it; or
- cites at least one observation ID, in brackets or not: [event-001-obs-2], or [obs-2] for short.

A supported sentence must also pass the sentence rules of generation.validate_draft: no number that
is absent from the observations and the visual check, and no asserted consequence or responsibility.
Any other sentence is listed as unsupported, with the reason, and the brief needs review: it cannot
be marked reviewed until the reviewer links or removes the sentence, or accepts it as written.
These links show where a sentence comes from; they do not prove that it is true.
"""
from __future__ import annotations

import re

from .generation import SENTENCE_END, UNSUPPORTED, numbers, terms, timeline, visual_text

VERSION = "links-v1"
# How much of the description a sentence must repeat, and how much of the sentence must be the description.
VISUAL_SHARE = 0.6
# Words that frame a restated visual check ("At 3s the visual check shows ...") rather than describe the scene.
FRAMING = {"at", "s", "second", "seconds", "visual", "check", "checked", "key", "frame", "shows", "show", "showed",
           "describes", "described", "the"}
NEGATION = re.compile(r"\b(?:not|no|never|without)\b|n['’]t\b", re.I)
CITATION = re.compile(r"\[?\b(?:event-\d+-)?obs-\d+\b\]?")
# A citation with its brackets and the space before it, as stripped from a sentence sent for translation.
QUOTED_CITATION = re.compile(r"\s*[\[(]?\b(?:event-\d+-)?obs-\d+\b[\])]?")
LETTERS = re.compile(r"[^\W\d_]")


def normalized(text: str) -> str:
    return " ".join(str(text or "").split())


def short_id(observation_id: str) -> str:
    """The form a reviewer types: "obs-2" for "event-001-obs-2"."""
    match = re.fullmatch(r"event-\d+-(obs-\d+)", observation_id)
    return match.group(1) if match else observation_id


def without_citations(sentence: str) -> str:
    """A sentence with its observation IDs taken out: "The person steps back [obs-2]." becomes "The person steps back."."""
    return normalized(QUOTED_CITATION.sub("", sentence))


def known_spans(event: dict) -> list[str]:
    """The sentences the record itself supplies, longest first: the visual-check sentence, the timeline, each observation."""
    spans = [visual_text(event), timeline(event)] + [o.get("text", "") for o in event.get("observations", [])]
    return sorted({normalized(s) for s in spans if normalized(s)}, key=len, reverse=True)


def split(summary: str, event: dict) -> list[str]:
    """The sentences of an overview; a sentence the record supplies stays whole even if it holds a full stop."""
    text, pieces = normalized(summary), []
    spans = known_spans(event)
    while text:
        found = [(text.find(s), s) for s in spans if s in text]
        index, span = min(found, key=lambda f: (f[0], -len(f[1]))) if found else (len(text), "")
        pieces += [s.strip() for s in SENTENCE_END.split(text[:index]) if s.strip()]
        if span:
            pieces.append(span)
        text = text[index + len(span):].strip()
    sentences = []
    for piece in pieces:
        # A citation written after the full stop ("... beside the rack. [obs-2]") belongs to the sentence before it.
        if sentences and not LETTERS.search(CITATION.sub("", piece)):
            sentences[-1] = f"{sentences[-1]} {piece}"
        else:
            sentences.append(piece)
    return sentences


def cited(sentence: str, event: dict) -> tuple[list[str], list[str]]:
    """The observation IDs a sentence cites, and the cited IDs that are not in the observation record."""
    found, aliases = [], {}
    for observation in event.get("observations", []):
        for alias in {observation["id"], short_id(observation["id"])}:
            aliases[alias] = observation["id"]
    for alias, observation_id in aliases.items():
        if re.search(rf"(?<![\w-]){re.escape(alias)}(?![\w-])", sentence) and observation_id not in found:
            found.append(observation_id)
    unknown = [token.strip("[]") for token in CITATION.findall(sentence) if token.strip("[]") not in aliases]
    return found, unknown


def restates_visual_check(sentence: str, event: dict) -> bool:
    visual = visual_text(event)
    if not visual:
        return False
    description = visual.split(":", 1)[1]
    plain = CITATION.sub(" ", sentence)
    if NEGATION.search(description) or NEGATION.search(plain):
        return without_citations(sentence) == without_citations(description)
    description = terms(description)
    words = terms(plain) - FRAMING
    shared = len(description & words)
    return bool(description) and bool(words) and shared >= VISUAL_SHARE * len(description) and shared >= VISUAL_SHARE * len(words)


def source_numbers(event: dict) -> set[float]:
    """The numbers a sentence may use: those of the observations and the visual check, as validate_draft allows."""
    return numbers(" ".join([o.get("text", "") for o in event.get("observations", [])] + [visual_text(event)]))


def support(sentence: str, event: dict) -> dict:
    """How one sentence is supported: its basis, the evidence it links to, or why it is unsupported."""
    text = normalized(sentence)
    observations = event.get("observations", [])
    links, unknown = cited(text, event)
    plain = CITATION.sub(" ", text)  # an ID's digits are not claims
    entry = {"text": text, "supported": False, "basis": None, "links": [], "reason": None}
    if unknown:
        entry["reason"] = f"Cites {', '.join(unknown)}, which {'is' if len(unknown) == 1 else 'are'} not in the observation record."
        return entry
    if numbers(plain) - source_numbers(event):
        entry["reason"] = "Uses a number that is not in the observations or the visual check."
        return entry
    if UNSUPPORTED.search(plain):
        entry["reason"] = "Asserts a consequence or responsibility the footage review has not established."
        return entry
    if text == normalized(timeline(event)):
        entry.update(supported=True, basis="detector-record", links=[o["id"] for o in observations])
    elif any(text == normalized(o.get("text", "")) for o in observations):
        entry.update(supported=True, basis="detector-record",
                     links=[o["id"] for o in observations if text == normalized(o.get("text", ""))])
    elif text == normalized(visual_text(event)) or restates_visual_check(text, event):
        entry.update(supported=True, basis="visual-check", links=["visual-check"] + links)
    elif links:
        entry.update(supported=True, basis="citation", links=links)
    else:
        entry["reason"] = "Not in the detector record or the visual check, and cites no observation."
    return entry


def accepted(event: dict) -> list[str]:
    """The unsupported sentences the reviewer accepted as written when marking the brief reviewed."""
    return list((event.get("unsupported_accepted") or {}).get("sentences", []))


def coverage(event: dict, summary: str | None = None) -> dict:
    """The evidence links of one brief: each sentence of the overview, the counts and the brief's state.

    state is "linked" (every sentence supported), "needs-review" (an unsupported sentence the reviewer
    has not accepted), "accepted" (unsupported sentences the reviewer accepted when marking it
    reviewed) or "empty" (no overview yet).
    """
    rows = [support(s, event) for s in split(event.get("summary", "") if summary is None else summary, event)]
    supported = sum(r["supported"] for r in rows)
    unsupported = [r["text"] for r in rows if not r["supported"]]
    taken = set(accepted(event))
    for row in rows:
        row["accepted"] = not row["supported"] and row["text"] in taken
    state = ("empty" if not rows else "linked" if not unsupported else
             "accepted" if all(text in taken for text in unsupported) else "needs-review")
    return {"version": VERSION, "sentences": rows, "total": len(rows), "supported": supported,
            "unsupported": len(unsupported), "ratio": round(supported / len(rows), 4) if rows else None, "state": state}


def summary(events: list[dict]) -> dict:
    """Totals over the briefs of a record, from each event's coverage (computed if missing)."""
    briefs = [event.get("evidence_coverage") or coverage(event) for event in events]
    total, supported = sum(b["total"] for b in briefs), sum(b["supported"] for b in briefs)
    return {"version": VERSION, "briefs": len(briefs), "sentences": total, "supported": supported,
            "ratio": round(supported / total, 4) if total else None,
            "needs_review": sum(b["state"] == "needs-review" for b in briefs),
            "accepted": sum(b["state"] == "accepted" for b in briefs)}
