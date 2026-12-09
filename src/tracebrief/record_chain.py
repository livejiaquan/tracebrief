"""The review record's edit history as a hash chain, so an exported record shows any later change.

The chain is a list of entries in result["record_chain"]. Each entry holds the SHA-256 of the entry
before it ("prev_sha256") and the SHA-256 of its own canonical JSON ("sha256": sorted keys, no spaces,
UTF-8, computed with "sha256" left out). The first entry is anchored to the source video's SHA-256,
the detector's model or HEF hashes and a hash of the record's header (source, settings, models,
camera); every entry gives, under "events", the SHA-256 of each candidate it wrote or changed, as it
was after the change. A candidate's content includes "evidence_images", the SHA-256 of every evidence
image file it links to (frames, predicted-box overlays, visual-check crops), taken when its first entry
is written. An overnight-scan record also has an event layer (result["incidents"], incidents.py): it
is part of the header, and each candidate's "ranking" part of the candidate, so both are hashed; a
record made before the layer existed has neither and verifies as before. A camera with ignore zones
(ignore_zones.py) adds result["ignore"], the zones applied and how many detections they dropped, also
to the header; a record without zones has no such block. Entries are only appended: the record's creation, a draft written on first open, each
reviewer edit and each Chinese form draft. Before every append the stored record (the job file on
disk, read inside the server's lock) is verified, images included; if any link does not hold, nothing
is appended and BrokenChain is raised, so an edit made outside the workspace is never sealed by a later
one.

verify() recomputes all of it from an exported record and reports the first link that does not
hold: an entry changed after it was written (a missing or malformed hash, or content that cannot be
hashed, such as NaN, counts as changed), an entry removed, inserted or reordered, a candidate whose
content no longer matches its last entry, an event layer that lists a candidate twice, misses one or
names one the record does not have, an evidence image whose bytes changed (when the images are
at hand), a review status that does not follow from the candidates' hashed statuses, or a header or
source hash that differs from the anchor. Three things in an export are not hashed: each candidate's evidence
links and Chinese-draft state, and the record's evidence-link totals, all derived when it is written. verify()
recomputes them from the hashed content and reports a difference, and it refuses a top-level field TraceBrief does
not write. The drafts_pending flag and the declared head's place in the file are only checked for their form; the
head itself is compared with the chain. A chain shows that a record changed after an entry was written; it does not show who wrote
an entry, and anyone can rebuild a consistent chain from scratch. Keep the head hash, which the HTML,
PDF and form exports print, somewhere the record's editor cannot change, and compare with it.

Standard library only, so scripts/verify_record.py runs without the server's environments.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys

VERSION = "chain-v1"
GENESIS = "0" * 64
CANONICAL = "JSON with sorted keys, no whitespace, UTF-8, the entry's own sha256 field left out"
# The parts of a record that are fixed when it is created; the candidates are hashed one by one.
HEADER_KEYS = ("id", "title", "video_url", "duration", "source_label", "source_url", "source_sha256", "method_label",
               "warnings", "analysis_seconds", "hardware_label", "backend", "generated_at", "evidence_version",
               "vision_timing", "vision_model", "vision_implementation", "requested_vision_settings", "search_profile",
               "vision_settings", "source", "device", "schedule", "scan", "incidents", "ignore", "side_files")
# The job's files beside the record that its event layer and the night's suggestions are computed from (a scan
# record only): their SHA-256 sit in the hashed header, so an edit to one fails verification. Older records have none.
SIDE_FILES_VERSION = "side-files-v1"
SIDE_FILES = ("vision-output.json", "vision/observations.ndjson.gz")
# Derived when a record is shown or exported, so not part of a candidate's content; verify() recomputes them.
DERIVED_EVENT_KEYS = ("evidence_coverage", "translation_state")
# Every top-level field TraceBrief writes into a record or its export; verify() refuses any other.
RECORD_KEYS = frozenset(HEADER_KEYS) | {"events", "review_status", "drafts_pending", "record_chain", "record_head", "evidence_coverage"}
DETECTOR_KEYS = ("id", "revision", "sha256", "hef", "onnx_sha256", "backend")
ROOT = Path(__file__).resolve().parents[2]
SHA256 = re.compile(r"[0-9a-f]{64}")
JOB_ID = re.compile(r"[a-f0-9]{16}")
IMAGE_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.jpg")
IMAGE_URL = re.compile(r"/media/jobs/[a-f0-9]{16}/frames/([A-Za-z0-9_-][A-Za-z0-9_.-]*\.jpg)")
IMAGES = "evidence_images"  # a candidate's {image file name: SHA-256 or None when the file was missing}
REVIEWED = {"reviewed", "approved", "dismissed"}


class BrokenChain(ValueError):
    """The stored record no longer matches its hash chain, so no entry is appended to it."""


class NotJSON(ValueError):
    """NaN or Infinity in a record: not JSON, and never written by TraceBrief."""


def reject_constant(name):
    raise NotJSON(f"{name} is not a JSON value; a TraceBrief record never contains it")


def loads(text: str):
    """Parse a record, rejecting NaN and Infinity, which Python's json module would otherwise accept."""
    return json.loads(text, parse_constant=reject_constant)


def is_sha256(value) -> bool:
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def portable_event(event: dict) -> dict:
    """A candidate as exported: machine-specific inference image paths become file names."""
    value = json.loads(json.dumps(event))
    for evidence in (value.get("vision_record") or {}).get("evidence", []):
        if isinstance(evidence, dict) and "image_path" in evidence:
            evidence["image_file"] = Path(evidence.pop("image_path")).name
    return value


def image_names(event: dict) -> list:
    """The evidence image files a candidate links to: frames, overlays and crops under its job's frames folder."""
    found = set()

    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key != IMAGES:
                    walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, str):
            match = IMAGE_URL.fullmatch(value)
            if match:
                found.add(match[1])
    walk(event)
    return sorted(found)


def file_sha256(path: Path) -> str | None:
    value = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                value.update(chunk)
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        return None
    return value.hexdigest()


def runtime() -> Path:
    """The workspace's runtime folder: the server's when it is loaded (it can be moved), else TRACEBRIEF_RUNTIME or .runtime."""
    server = sys.modules.get(f"{__package__}.server")
    if server is not None:
        return Path(server.RUNTIME)
    return Path(os.environ.get("TRACEBRIEF_RUNTIME", ROOT / ".runtime")).resolve()


VOICE_NAME = re.compile(r"[0-9a-f]{64}(?:\.16k\.wav|\.[a-z0-9]{2,5})")


def voice_files(note) -> list[tuple[str | None, str]]:
    """A spoken supervisor note's two files in the job's voice folder, as (file name or None, SHA-256 the note names):
    the recording as uploaded and the 16 kHz WAV the device heard. A typed note has none."""
    if not isinstance(note, dict) or note.get("source") != "voice":
        return []
    audio, original = note.get("audio_sha256"), note.get("audio_file")
    files = [(original if isinstance(original, str) and VOICE_NAME.fullmatch(original) else None, audio)]
    if is_sha256(note.get("wav_sha256")) and is_sha256(audio):
        files.append((f"{audio}.16k.wav", note["wav_sha256"]))
    return files


def side_files(folder: Path) -> dict | None:
    """The record's side_files block for a job folder: {"version", "files": {relative name: SHA-256}}, None without any."""
    found = {name: file_sha256(Path(folder) / name) for name in SIDE_FILES}
    found = {name: value for name, value in found.items() if value is not None}
    return {"version": SIDE_FILES_VERSION, "files": found} if found else None


def job_folder(record: dict) -> Path | None:
    job = record.get("id") if isinstance(record, dict) else None
    return runtime() / "jobs" / job if isinstance(job, str) and JOB_ID.fullmatch(job) else None


def hash_images(result: dict, events: list):
    """Put the SHA-256 of each linked evidence image into a candidate that has none yet; it is then part of its content."""
    folder = job_folder(result)
    for event in events:
        names = image_names(event)
        if folder is not None and names and IMAGES not in event:
            event[IMAGES] = {name: file_sha256(folder / "frames" / name) for name in names}


def review_status(events: list) -> str:
    """The record's review status as the review sets it from its candidates' statuses."""
    reviewed = sum(isinstance(e, dict) and isinstance(e.get("status"), str) and e["status"] in REVIEWED for e in events)
    return "reviewed" if events and reviewed == len(events) else "partially-reviewed" if reviewed else "unreviewed"


def portable(result: dict) -> dict:
    """The exported record: the result with each candidate in its portable form."""
    value = json.loads(json.dumps(result))
    value["events"] = [portable_event(e) for e in value.get("events", [])]
    return value


def event_sha256(event: dict) -> str:
    content = {k: v for k, v in portable_event(event).items() if k not in DERIVED_EVENT_KEYS}
    return digest(content)


def derived(event: dict) -> dict | None:
    """What an export adds to a candidate, recomputed from its hashed content: its evidence links and the state of its
    Chinese form draft. None when the content no longer has a shape they can be computed from."""
    from . import evidence, near_miss  # standard library only, like this module
    content = {k: v for k, v in event.items() if k not in DERIVED_EVENT_KEYS}
    try:
        return {"evidence_coverage": evidence.coverage(content), "translation_state": near_miss.translation_state(content)}
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RecursionError):
        return None


def header_sha256(result: dict) -> str:
    return digest({k: result[k] for k in HEADER_KEYS if k in result})


def unique_models(events: list, pick) -> list:
    found = {}
    for event in events:
        model = pick(event) or {}
        if model.get("model_sha256"):
            found[model["model_sha256"]] = {"file": model.get("model_file"), "sha256": model["model_sha256"]}
    return sorted(found.values(), key=lambda m: m["sha256"])


def anchor(result: dict) -> dict:
    """What the first entry is anchored to: the source video, the detector and the record's header."""
    events = result.get("events", [])
    detector = result.get("vision_model") or {}
    value = {"job": result.get("id"), "source_sha256": result.get("source_sha256"), "header_sha256": header_sha256(result),
             "detector": {k: detector[k] for k in DETECTOR_KEYS if isinstance(detector, dict) and k in detector},
             "visual_check_models": unique_models(events, lambda e: e.get("visual_check")),
             "draft_models": unique_models(events, lambda e: (e.get("generation_provenance") or {}).get("raw_model_output"))}
    hefs = (result.get("device") or {}).get("hefs") or {}  # a UGen300 run: the detector and VLM HEFs it loaded
    if hefs:
        value["device_hefs"] = {name: (entry or {}).get("sha256") for name, entry in sorted(hefs.items())}
    return value


def entries(result: dict) -> list:
    chain = result.get("record_chain")
    found = chain.get("entries") if isinstance(chain, dict) else None
    return found if isinstance(found, list) else []


def head(result: dict) -> str | None:
    found = entries(result)
    return found[-1].get("sha256") if found and isinstance(found[-1], dict) else None


def seal(entry: dict) -> dict:
    entry["sha256"] = digest({k: v for k, v in entry.items() if k != "sha256"})
    return entry


def unique_ids(events: list):
    ids = [e["id"] for e in events]
    if len(ids) != len(set(ids)):
        raise ValueError("Two candidates of the record have the same ID.")


def start(result: dict, at: str, action: str = "record-created", note: str | None = None) -> dict:
    """Begin the chain of a record with its anchored first entry; returns that entry."""
    unique_ids(result.get("events", []))
    hash_images(result, result.get("events", []))
    entry = {"seq": 0, "at": at, "action": action, "anchor": anchor(result),
             "events": {e["id"]: event_sha256(e) for e in result.get("events", [])}, "prev_sha256": GENESIS}
    if note:
        entry["note"] = note
    result["record_chain"] = {"version": VERSION, "algorithm": "sha256", "canonical": CANONICAL, "entries": [seal(entry)]}
    return entry


def ensure(result: dict, at: str) -> bool:
    """Give a record made before chains existed its first entry, from its state now; True if one was added.

    Earlier reviewer edits stay in each candidate's history but are not hash-linked; the entry says how many.
    """
    if "record_chain" in result:
        return False
    earlier = sum(len(e.get("history", [])) for e in result.get("events", []))
    start(result, at, "chain-started", f"Hash chain started on an existing record; {earlier} earlier history "
                                       f"entr{'y is' if earlier == 1 else 'ies are'} not hash-linked.")
    return True


def next_seq(result: dict) -> int:
    return len(entries(result))


def stored_problems(result: dict) -> list:
    """What does not hold in the stored copy of this record (its job file), before an entry is appended to it.

    Callers append inside the server's lock, after reading the job file and changing their candidates in
    memory, so the file is still the state the chain last recorded; checking it rather than the changed
    copy catches an edit made outside the workspace even to the candidate being edited now. A record
    with no job file, or whose stored copy has no chain yet (the chain starts with this change), has
    nothing to check.
    """
    folder = job_folder(result)
    path = folder / "job.json" if folder is not None else None
    if path is None or not path.is_file():
        return []
    try:
        stored = loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [{"kind": "chain", "entry": None, "reason": f"The stored record is not valid JSON: {exc}."}]
    stored = stored.get("result") if isinstance(stored, dict) else None
    if not isinstance(stored, dict) or "record_chain" not in stored:
        return []
    return verify(stored, frames=folder / "frames")["problems"]


def append(result: dict, at: str, action: str, events: list, **fields) -> dict:
    """Append one entry for the candidates it wrote or changed, each hashed as it is now; returns the entry.

    Raises BrokenChain, appending nothing, when the stored record no longer matches its chain.
    """
    problems = stored_problems(result)
    if problems:
        raise BrokenChain(f"This record no longer matches its hash chain, so the change was not recorded: {problems[0]['reason']} "
                          "It was edited outside the review workspace; check an export with scripts/verify_record.py.")
    chain = entries(result)
    if not chain:
        raise ValueError("The record has no hash chain; start one first.")
    hash_images(result, events)
    entry = {"seq": len(chain), "at": at, "action": action, **fields,
             "events": {e["id"]: event_sha256(e) for e in events}, "prev_sha256": chain[-1]["sha256"]}
    chain.append(seal(entry))
    return entry


def short(value) -> str:
    return str(value or "")[:12]


def safe_sha256(compute, value) -> str | None:
    """A hash of hand-edited content that may no longer have the expected shape; None when it cannot be computed."""
    try:
        return compute(value)
    except (AttributeError, TypeError, ValueError, RecursionError):
        return None


def holds(computed, recorded) -> bool:
    """A recorded hash matches: both are SHA-256 hex strings and equal. A missing hash or one that cannot be computed never does."""
    return computed is not None and is_sha256(recorded) and computed == recorded


AUTO = object()


def verify(record: dict, video_sha256: str | None = None, expected_head: str | None = None, frames=AUTO) -> dict:
    """Check an exported record against its chain; "broken" is the first link that does not hold, or None.

    video_sha256, the SHA-256 of a video file, is compared with the anchored source; expected_head,
    a head hash kept elsewhere (the printed form), with the chain's last entry. frames, the folder of
    the record's evidence images, is used to compare each candidate's image hashes with the files; by
    default the record's own job folder in the runtime, when it exists, and None skips it. Problems are reported
    in this order: the chain's own links (an entry changed, removed, inserted or reordered), then the
    anchor and the header, then the candidates, since a candidate's last recorded entry is only
    meaningful while the links hold.
    """
    problems = []

    def problem(kind, entry, reason):
        problems.append({"kind": kind, "entry": entry, "reason": reason})

    found = entries(record) if isinstance(record, dict) else []
    if not found:
        reason = ("The record's hash chain has no valid entries." if isinstance(record, dict) and "record_chain" in record
                  else "The record has no hash chain.")
        missing = {"kind": "chain", "entry": None, "reason": reason}
        return {"ok": False, "version": None, "entries": 0, "head": None, "events": 0, "broken": missing, "problems": [missing]}
    chain = record["record_chain"]
    if chain.get("version") != VERSION:
        problem("chain", None, f"Unknown chain version {chain.get('version')!r}; this verifier reads {VERSION}.")
    latest = {}
    for index, entry in enumerate(found):
        if not isinstance(entry, dict):
            problem("chain", index, f"Entry {index} is not an object.")
            continue
        if entry.get("seq") != index:
            problem("chain", index, f"Entry {index} is numbered {entry.get('seq')!r}: an entry was removed, inserted or reordered.")
        before = found[index - 1] if index else None
        expected_prev = GENESIS if index == 0 else before.get("sha256") if isinstance(before, dict) else None
        if not (entry.get("prev_sha256") == expected_prev and (index == 0 or is_sha256(expected_prev))):
            problem("chain", index, f"Entry {index} does not follow entry {index - 1}: an entry before it was rewritten, removed "
                                    "or inserted." if index else "Entry 0 does not start the chain.")
        computed = safe_sha256(digest, {k: v for k, v in entry.items() if k != "sha256"})
        if not holds(computed, entry.get("sha256")):
            why = ("its content cannot be hashed (a value that is not plain JSON, such as NaN)" if computed is None else
                   "its SHA-256 is missing or malformed" if not is_sha256(entry.get("sha256")) else
                   "its SHA-256 does not match its content")
            problem("chain", index, f"Entry {index} ({entry.get('action', 'unknown action')}) was changed after it was written: {why}.")
        changed = entry.get("events")
        if not isinstance(changed, dict):
            problem("chain", index, f"Entry {index} has no candidate hashes.")
            continue
        for event_id, value in changed.items():
            latest[event_id] = (index, value)
    first = found[0] if isinstance(found[0], dict) else {}
    pinned = first.get("anchor") if isinstance(first.get("anchor"), dict) else {}
    if not pinned:
        problem("anchor", 0, "Entry 0 has no anchor.")
    if pinned.get("source_sha256") != record.get("source_sha256"):
        problem("anchor", 0, f"The record's source video SHA-256 ({short(record.get('source_sha256'))}...) is not the anchored "
                             f"one ({short(pinned.get('source_sha256'))}...).")
    if not holds(safe_sha256(header_sha256, record), pinned.get("header_sha256")):
        problem("anchor", 0, "The record's header (source, settings, models or camera) differs from the one the chain was "
                             "anchored to.")
    detector = record.get("vision_model") if isinstance(record.get("vision_model"), dict) else {}
    if pinned.get("detector") != {k: detector[k] for k in DETECTOR_KEYS if k in detector}:
        problem("anchor", 0, "The record's detector model differs from the anchored one.")
    device = record.get("device") if isinstance(record.get("device"), dict) else {}
    hefs = device.get("hefs") if isinstance(device.get("hefs"), dict) else {}
    if pinned.get("device_hefs", {}) != {name: entry.get("sha256") if isinstance(entry, dict) else None
                                         for name, entry in sorted(hefs.items())}:
        problem("anchor", 0, "The record's UGen300 HEF hashes differ from the anchored ones.")
    if video_sha256 is not None and video_sha256 != pinned.get("source_sha256"):
        problem("anchor", 0, f"The video file's SHA-256 ({short(video_sha256)}...) is not the anchored source "
                             f"({short(pinned.get('source_sha256'))}...).")
    events = record.get("events") if isinstance(record.get("events"), list) else []
    automatic = frames is AUTO
    if automatic:
        folder = job_folder(record)
        frames = folder / "frames" if folder is not None and (folder / "frames").is_dir() else None
    images = Path(frames) if frames is not None else None
    # A spoken note's recordings are checked where the job keeps them (beside its frames), when that folder is here.
    voices = images.parent if images is not None else job_folder(record) if automatic else None
    voices = voices / "voice" if voices is not None and voices.is_dir() else None
    checked = checked_audio = checked_side = 0
    present = set()
    recomputed = []  # each candidate's evidence links, for the record's totals
    block = record.get("side_files")
    if block is not None:
        listed = block.get("files") if isinstance(block, dict) and block.get("version") == SIDE_FILES_VERSION else None
        if not isinstance(listed, dict):
            problem("anchor", 0, "The record's side_files block is malformed: it was edited outside the review workspace.")
        else:
            folder = images.parent if images is not None else job_folder(record) if automatic else None
            for name, recorded in sorted(listed.items()) if folder is not None and folder.is_dir() else []:
                if name not in SIDE_FILES:
                    problem("anchor", 0, f"The record lists an unknown side file {name!r}.")
                    continue
                checked_side += 1
                actual = file_sha256(folder / name)
                if actual != recorded:
                    problem("anchor", 0, f"The scan's {name} {'is missing' if actual is None else 'differs from the one hashed into the record'}: "
                                         "the detections behind its event layer were replaced or edited after the record was made.")
    for event in events:
        event_id = event.get("id") if isinstance(event, dict) else None
        if not isinstance(event_id, str):
            problem("candidate", None, f"A candidate has no valid ID ({event_id!r}): the record was edited outside the review workspace.")
            continue
        if event_id in present:
            problem("candidate", None, f"Candidate {event_id} appears more than once in the record.")
            continue
        present.add(event_id)
        if event_id not in latest:
            problem("candidate", None, f"Candidate {event_id} is not in the chain: it was added after the record was made.")
            continue
        index, value = latest[event_id]
        if "status" in event and not isinstance(event["status"], str):
            problem("candidate", index, f"Candidate {event_id} has an invalid status: expected text.")
        if not holds(safe_sha256(event_sha256, event), value):
            problem("candidate", index, f"Candidate {event_id} differs from its last recorded state, entry {index}: it was "
                                        "edited outside the review workspace.")
            continue
        # The export's additions are not hashed, so they are recomputed from the content that is.
        again = derived(event) if any(key in event for key in DERIVED_EVENT_KEYS) else None
        recomputed.append((again or {}).get("evidence_coverage"))
        for key, name, verb in (("evidence_coverage", "evidence links", "do"), ("translation_state", "Chinese-draft state", "does")):
            if key in event and (again is None or event[key] != again[key]):
                problem("candidate", index, f"The {name} of candidate {event_id} {verb} not follow from its recorded content: "
                                            "the export was edited after it was written, or written by another version of TraceBrief.")
        if images is not None and isinstance(event.get(IMAGES), dict):
            for name, recorded in sorted(event[IMAGES].items()):
                checked += 1
                actual = file_sha256(images / name) if isinstance(name, str) and IMAGE_NAME.fullmatch(name) else None
                if actual is None or actual != recorded:  # a missing image fails even where the chain recorded no digest
                    problem("candidate", index, f"Evidence image {name} of candidate {event_id} "
                                                f"{'is missing' if actual is None else 'differs from the one hashed into the record'}: "
                                                "it was replaced or edited after the record was made.")
        for name, recorded in voice_files(event.get("supervisor_note")) if voices is not None else []:
            checked_audio += 1
            actual = file_sha256(voices / name) if name else None
            if actual != recorded:
                problem("candidate", index, f"The recording of candidate {event_id}'s voice note ({name or 'unnamed'}) "
                                            f"{'is missing' if actual is None else 'differs from the one its note names'}: "
                                            "it was replaced or deleted after the note was saved.")
    for event_id, (index, _) in sorted(latest.items(), key=lambda item: str(item[0])):
        if event_id not in present:
            problem("candidate", index, f"Candidate {event_id}, recorded in entry {index}, is missing from the record.")
    from . import ignore_zones, incidents  # standard library only, like this module
    for reason in incidents.problems(record) + ignore_zones.problems(record):
        problem("candidate", None, f"{reason} It was edited outside the review workspace.")
    if "review_status" in record and record.get("review_status") != review_status(events):
        problem("candidate", None, f"The record's review status {record.get('review_status')!r} does not follow from its "
                                   f"candidates' recorded statuses ({review_status(events)!r}): it was edited outside the review workspace.")
    if "evidence_coverage" in record:
        from . import evidence  # standard library only, like this module
        briefs = [links if links is not None else (derived(event) or {}).get("evidence_coverage")
                  for event, links in zip(events, recomputed)] if len(recomputed) == len(events) else [None]
        if None in briefs or record["evidence_coverage"] != evidence.summary([{"evidence_coverage": links} for links in briefs]):
            problem("candidate", None, "The record's evidence-link totals do not follow from its candidates' recorded content: "
                                       "the export was edited after it was written, or written by another version of TraceBrief.")
    if "drafts_pending" in record and not isinstance(record["drafts_pending"], bool):
        problem("candidate", None, f"The record's drafts_pending flag is {record['drafts_pending']!r}, not true or false: "
                                   "it was edited outside the review workspace.")
    unknown = sorted(str(key) for key in record if key not in RECORD_KEYS)
    if unknown:
        problem("candidate", None, f"The record has {'a field' if len(unknown) == 1 else 'fields'} that TraceBrief does not write: "
                                   f"{', '.join(repr(key) for key in unknown)}. It was added outside the review workspace.")
    last = found[-1].get("sha256") if isinstance(found[-1], dict) else None
    declared = record.get("record_head")
    if "record_head" in record and not isinstance(declared, dict):
        problem("chain", len(found) - 1, f"The record's declared head is {declared!r}, not an entry count and a SHA-256: "
                                         "it was edited outside the review workspace.")
    if isinstance(declared, dict) and (declared.get("sha256"), declared.get("entries")) != (last, len(found)):
        problem("chain", len(found) - 1, f"The record declares a head of {declared.get('entries')!r} entries "
                                         f"({short(declared.get('sha256'))}...), but its chain has {len(found)} ending in "
                                         f"{short(last)}...: entries were removed or the head was edited.")
    if expected_head is not None and expected_head.strip().lower() != str(last or ""):
        problem("chain", len(found) - 1, f"The chain's head ({short(last)}...) is not the expected head ({short(expected_head)}...): "
                                         "the chain was rebuilt or entries were removed.")
    order = {"chain": 0, "anchor": 1, "candidate": 2}
    ordered = sorted(problems, key=lambda p: (order[p["kind"]], p["entry"] is None, p["entry"] if p["entry"] is not None else 0))
    return {"ok": not problems, "version": chain.get("version"), "entries": len(found), "head": last,
            "events": len(events), "images_checked": checked, "audio_checked": checked_audio, "observations_checked": checked_side, "anchor": pinned, "broken": ordered[0] if ordered else None, "problems": ordered}
