"""The record's hash chain: entries appended by the review, an exported record that verifies, and hand edits that do not.

If a word in the exported JSON is changed, scripts/verify_record.py identifies the affected entry.
"""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import pytest

from tracebrief import device_pipeline, record_chain, server

ROOT = Path(__file__).resolve().parents[1]
JOB = "bbbbbbbbbbbbbbbb"
VIDEO = b"fixture video bytes"


def make_event(index=1):
    event_id = f"event-{index:03d}"
    return {"id": event_id, "start": 1.0, "end": 6.0, "peak": 3.0, "status": "draft", "title": "Interaction awaiting review",
            "summary": "", "notes": "", "history": [], "uncertainties": [], "review_questions": [],
            "observations": [{"id": f"{event_id}-obs-1", "time": 3.0, "text": "At 3s: Predicted person and forklift boxes overlap in the image."}],
            "vision_record": {"evidence": [{"time_s": 3.0, "image_path": "/private/runtime/frame_000003.jpg"}]}}


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "RUNTIME", tmp_path / "runtime")
    monkeypatch.delenv("TRACEBRIEF_LLM_MODEL", raising=False)
    monkeypatch.delenv("TRACEBRIEF_BACKEND", raising=False)
    upload = tmp_path / "runtime" / "uploads" / "0123456789abcdef.mp4"
    upload.parent.mkdir(parents=True)
    upload.write_bytes(VIDEO)
    return tmp_path / "runtime"


def completed(runtime, events=2, chain=True):
    """A completed review of an uploaded video, as process_job leaves it."""
    source = {"name": "Fixture", "source_label": "User-provided video · locally stored", "video_url": "/media/uploads/0123456789abcdef.mp4"}
    result = {"id": JOB, "title": "Fixture", "video_url": source["video_url"], "duration": 10.0, "source_label": source["source_label"],
              "source_sha256": hashlib.sha256(VIDEO).hexdigest(), "method_label": "fixture", "warnings": [], "hardware_label": "Host CPU",
              "backend": "cpu", "generated_at": "2026-11-05T00:00:00+00:00", "evidence_version": "1.0",
              "vision_model": {"id": "YOLOX-s-warehouse-person-forklift-v4-S", "sha256": "d" * 64, "backend": "YOLOX ONNXRuntime CPU"},
              "vision_settings": {"confidence": 0.25}, "search_profile": {"id": "fast", "label": "Fast search"}, "source": source,
              "review_status": "unreviewed", "events": [make_event(i + 1) for i in range(events)]}
    if chain:
        record_chain.start(result, "2026-11-05T00:00:01+00:00")
    server.write_json(server.job_path(JOB), {"id": JOB, "status": "completed", "source": source, "result": result})
    return result


def handler(path, body=None, command="GET"):
    value = object.__new__(server.Handler)
    value.path, value.command, value.headers = path, command, {}
    value.responses, value.sent = [], []
    value.json_response = lambda answer, status=200: value.responses.append((status, answer))
    value.send_response = lambda status: value.sent.append(("status", status))
    value.send_header = lambda name, content: value.sent.append((name, content))
    value.end_headers = lambda: None
    value.wfile = io.BytesIO()
    value.read_json = lambda limit=None: body if body is not None else {}
    return value


def patch(event_id, body):
    request = handler(f"/api/jobs/{JOB}/events/{event_id}", body, "PATCH")
    request.do_PATCH()
    assert request.responses[-1][0] == 200, request.responses[-1]
    return request.responses[-1][1]


def exported():
    request = handler(f"/api/jobs/{JOB}/export?format=json")
    request.do_GET()
    assert ("status", 200) in request.sent
    return json.loads(request.wfile.getvalue().decode("utf-8"))


def reviewed(runtime):
    completed(runtime)
    patch("event-001", {"summary": "The person steps back from the forks [obs-1].", "status": "draft"})
    patch("event-001", {"status": "reviewed"})
    patch("event-002", {"status": "dismissed", "dismiss_reason": "shelf-rack"})
    return exported()


def verify_cli(path, *extra):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_record.py"), str(path), *extra],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)


def test_canonical_json_ignores_key_order_and_keeps_unicode():
    assert record_chain.canonical({"b": 1, "a": "堆高機"}) == '{"a":"堆高機","b":1}'.encode("utf-8")
    assert record_chain.digest({"b": 1, "a": "堆高機"}) == record_chain.digest({"a": "堆高機", "b": 1})


def test_a_completed_job_starts_its_chain_anchored_to_the_video_and_the_detector(runtime, monkeypatch):
    video = runtime / "uploads" / "0123456789abcdef.mp4"
    raw = {"video": {"path": str(video), "sha256": hashlib.sha256(VIDEO).hexdigest(), "duration_s": 10.0},
           "model": {"id": "fixture-detector", "sha256": "e" * 64}, "events": [{}]}
    monkeypatch.setattr(server, "run_vision_process", lambda *args: raw)
    monkeypatch.setattr(server, "normalize_vision", lambda raw, job_id, path: [make_event()])
    monkeypatch.setattr(server, "review_candidates", lambda *args, **kwargs: None)
    server.write_json(server.job_path(JOB), {"id": JOB, "status": "queued"})
    server.process_job(JOB, video, {"name": "Fixture", "source_label": "Fixture", "video_url": "/media/uploads/0123456789abcdef.mp4"},
                       {"backend": "compact-onnx"})
    result = server.read_job(JOB)["result"]
    first, = record_chain.entries(result)
    assert first["seq"] == 0 and first["action"] == "record-created" and first["prev_sha256"] == "0" * 64
    assert first["anchor"]["source_sha256"] == hashlib.sha256(VIDEO).hexdigest() == result["source_sha256"]
    assert first["anchor"]["detector"] == {"id": "fixture-detector", "sha256": "e" * 64}
    assert first["events"] == {"event-001": record_chain.event_sha256(result["events"][0])}
    assert record_chain.verify(record_chain.portable(result))["ok"]


def test_each_edit_appends_a_linked_entry_and_the_export_verifies(runtime):
    record = reviewed(runtime)
    entries = record["record_chain"]["entries"]
    assert [e["action"] for e in entries] == ["record-created", "reviewer-edit", "reviewer-edit", "reviewer-edit"]
    assert all(e["prev_sha256"] == entries[i - 1]["sha256"] for i, e in enumerate(entries) if i)
    assert [h["chain_seq"] for h in record["events"][0]["history"]] == [1, 2] and record["events"][1]["history"][0]["chain_seq"] == 3
    assert entries[3]["changes"]["dismiss_reason"]["after"]["code"] == "shelf-rack"
    report = record_chain.verify(record)
    assert report["ok"] and report["entries"] == 4 and report["head"] == entries[-1]["sha256"] == record["record_head"]["sha256"]
    # The exported frames carry file names, not this machine's paths, and the hashes still hold.
    assert record["events"][0]["vision_record"]["evidence"][0] == {"time_s": 3.0, "image_file": "frame_000003.jpg"}


def test_a_hand_edited_export_fails_at_the_right_entry(runtime, tmp_path):
    record = reviewed(runtime)
    path = tmp_path / f"TraceBrief-{JOB}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = verify_cli(path, "--video", str(runtime / "uploads" / "0123456789abcdef.mp4"))
    assert ok.returncode == 0 and "verified. 4 chain entries, 2 candidates" in ok.stdout and "The video matches" in ok.stdout
    # Someone opens the JSON in a text editor and softens the reviewed overview of event-001.
    text = path.read_text(encoding="utf-8").replace('"summary": "The person steps back from the forks [obs-1]."',
                                                    '"summary": "The person stays well clear of the forks [obs-1]."', 1)
    path.write_text(text, encoding="utf-8")
    broken = verify_cli(path)
    assert broken.returncode == 1
    assert "First broken link at entry 2: Candidate event-001 differs from its last recorded state, entry 2" in broken.stdout
    # The same edit made inside the history entry instead breaks that entry's own hash.
    record["record_chain"]["entries"][1]["changes"]["summary"]["after"] = "The person stays well clear of the forks [obs-1]."
    report = record_chain.verify(record)
    assert not report["ok"] and report["broken"]["entry"] == 1 and "was changed after it was written" in report["broken"]["reason"]


def test_a_removed_or_rewritten_entry_breaks_the_next_link(runtime):
    record = reviewed(runtime)
    removed = json.loads(json.dumps(record))
    del removed["record_chain"]["entries"][1]
    assert record_chain.verify(removed)["broken"]["entry"] == 1
    rewritten = json.loads(json.dumps(record))
    entry = rewritten["record_chain"]["entries"][1]
    entry["new_status"] = "reviewed"
    record_chain.seal(entry)  # its own hash recomputed, so the break shows at the entry after it
    report = record_chain.verify(rewritten)
    assert report["broken"]["entry"] == 2 and "does not follow entry 1" in report["broken"]["reason"]


def test_a_chain_rebuilt_from_scratch_is_caught_by_the_head_on_the_signed_form(runtime):
    record = reviewed(runtime)
    printed = record["record_head"]["sha256"]
    forged = json.loads(json.dumps(record))
    forged["events"][0]["summary"] = "The person stays well clear of the forks [obs-1]."
    record_chain.start(forged, "2026-11-05T00:00:01+00:00")
    assert not record_chain.verify({**forged, "record_head": {"entries": 1, "sha256": record_chain.head(forged)}})["ok"]  # stale links
    forged = server.present(forged)  # a careful forger also rewrites the evidence links and the declared head
    assert record_chain.verify(forged)["ok"]  # consistent in itself: a chain does not show who wrote it
    report = record_chain.verify(forged, expected_head=printed)
    assert not report["ok"] and "is not the expected head" in report["broken"]["reason"]


def test_a_removed_entry_is_blamed_on_the_link_not_on_an_earlier_candidate_state(runtime):
    record = reviewed(runtime)
    del record["record_chain"]["entries"][2]  # an edit of event-001, after which only event-002 changed
    report = record_chain.verify(record)
    assert report["broken"]["kind"] == "chain" and report["broken"]["entry"] == 2
    assert any(p["kind"] == "candidate" for p in report["problems"])  # event-001 no longer matches, reported after the link


@pytest.mark.parametrize("edit", [
    lambda r: r["record_chain"]["entries"][1].update(events=["bad"]),
    lambda r: r["record_chain"]["entries"][0].update(anchor=["bad"]),
    lambda r: r["events"].append("not a candidate"),
    lambda r: r.update(events={"event-001": {}}),
    lambda r: r.update(vision_model=["bad"], device="bad"),
])
def test_a_malformed_edit_is_reported_not_raised(runtime, edit):
    record = reviewed(runtime)
    edit(record)
    report = record_chain.verify(record)
    assert not report["ok"] and report["broken"]["reason"]


def test_a_duplicated_candidate_or_an_edited_declared_head_fails(runtime):
    record = reviewed(runtime)
    head = record["record_head"]["sha256"]
    copied = json.loads(json.dumps(record))
    copied["events"].append(copied["events"][0])
    report = record_chain.verify(copied, expected_head=head)
    assert not report["ok"] and "appears more than once" in report["broken"]["reason"]
    trimmed = json.loads(json.dumps(record))
    del trimmed["record_chain"]["entries"][-1]  # the last edit, as if it never happened
    trimmed["events"][1] = json.loads(json.dumps(record["events"][1]))
    report = record_chain.verify(trimmed)
    assert not report["ok"] and "declares a head of 4 entries" in " ".join(p["reason"] for p in report["problems"])
    with pytest.raises(ValueError):
        record_chain.start({"events": [{"id": "event-001"}, {"id": "event-001"}]}, server.now())


def test_the_anchor_catches_another_source_video_or_detector(runtime):
    record = reviewed(runtime)
    assert not record_chain.verify(record, video_sha256="f" * 64)["ok"]
    other = json.loads(json.dumps(record))
    other["source_sha256"] = "f" * 64
    report = record_chain.verify(other)
    assert report["broken"]["entry"] == 0 and "source video SHA-256" in report["broken"]["reason"]
    other = json.loads(json.dumps(record))
    other["vision_model"]["sha256"] = "0" * 64
    assert {p["reason"] for p in record_chain.verify(other)["problems"]} >= {"The record's detector model differs from the anchored one."}
    added = json.loads(json.dumps(record))
    added["events"].append(make_event(3))
    assert any("event-003 is not in the chain" in p["reason"] for p in record_chain.verify(added)["problems"])


def test_a_device_record_is_anchored_to_its_hef_hashes(runtime):
    result = completed(runtime, events=1, chain=False)
    result["device"] = {"backend": "hailo", "hefs": {"detector": {"file": "det.hef", "sha256": "1" * 64},
                                                     "vlm": {"file": "vlm.hef", "sha256": "2" * 64}}}
    record_chain.start(result, server.now())
    assert record_chain.entries(result)[0]["anchor"]["device_hefs"] == {"detector": "1" * 64, "vlm": "2" * 64}
    record = record_chain.portable(result)
    assert record_chain.verify(record)["ok"]
    record["device"]["hefs"]["vlm"]["sha256"] = "3" * 64
    reasons = [p["reason"] for p in record_chain.verify(record)["problems"]]
    assert "The record's UGen300 HEF hashes differ from the anchored ones." in reasons


def test_a_record_made_before_chains_gets_its_first_entry_once(runtime):
    result = completed(runtime, chain=False)
    result["events"][0]["history"] = [{"action": "reviewer-edit"}]
    server.write_json(server.job_path(JOB), {**server.read_job(JOB), "result": result})
    first = exported()
    entry, = first["record_chain"]["entries"]
    assert entry["action"] == "chain-started" and "1 earlier history entry is not hash-linked" in entry["note"]
    assert exported()["record_chain"] == first["record_chain"] and record_chain.verify(first)["ok"]


@pytest.mark.parametrize("chain", [None, [], "bad", {}, {"entries": []}, {"entries": {}}, {"entries": "bad"},
                                   {"entries": [None]}, {"entries": [{"events": 1}]}])
def test_verify_and_export_keep_a_broken_chain_as_written(runtime, chain):
    completed(runtime, events=1)
    job = server.read_job(JOB)
    job["result"]["record_chain"] = chain
    server.write_json(server.job_path(JOB), job)

    request = handler(f"/api/jobs/{JOB}/verify")
    request.do_GET()
    status, report = request.responses[0]
    assert status == 200 and not report["ok"] and report["broken"]["kind"] == "chain"
    record = exported()
    assert record["record_chain"] == chain and not record_chain.verify(record)["ok"]
    request = handler(f"/api/jobs/{JOB}/export?format=html")
    request.do_GET()
    assert ("status", 200) in request.sent
    assert b"The recorded hash chain is malformed." in request.wfile.getvalue()
    request = handler(f"/api/jobs/{JOB}/events/event-001", {"notes": "Checked against camera 2."}, "PATCH")
    request.do_PATCH()
    status, answer = request.responses[0]
    assert status == 409 and answer["chain_broken"]
    assert server.read_job(JOB) == job


def test_a_draft_written_on_first_open_is_an_entry(runtime):
    result = completed(runtime, events=1)
    result["drafts_pending"] = True
    server.write_json(server.job_path(JOB), {**server.read_job(JOB), "result": result})
    server.draft_pending(JOB)
    result = server.read_job(JOB)["result"]
    assert [e["action"] for e in record_chain.entries(result)] == ["record-created", "draft-written"]
    assert record_chain.entries(result)[1]["method"] == "fixed-template"  # no language model configured
    assert record_chain.verify(server.export_record(result))["ok"]


def test_the_description_is_hash_linked_when_a_reviewer_edits_during_drafting(runtime, monkeypatch):
    result = completed(runtime, events=1, chain=False)
    result["drafts_pending"] = True
    result["events"][0]["visual_check"] = {"status": "confirmed", "time": 3.0, "description_pending": True}
    record_chain.start(result, server.now())
    server.write_json(server.job_path(JOB), {**server.read_job(JOB), "result": result})
    monkeypatch.setattr(server, "backend", lambda: "hailo")
    monkeypatch.setattr(server, "device_runtime", object)

    def generate(device, event, directory):
        patch(event["id"], {"summary": "The person steps back [obs-1].", "status": "reviewed"})
        device_pipeline.add_description(event["visual_check"], {"description": "A worker beside a forklift.", "seconds": 0.1})
        return {"description_seconds": 0.1}

    monkeypatch.setattr(device_pipeline, "generate", generate)
    server.draft_pending(JOB)
    job = server.read_job(JOB)
    assert job["drafting"]["status"] == "completed"
    record = exported()
    event, = record["events"]
    assert event["summary"] == "The person steps back [obs-1]." and event["status"] == "reviewed"
    assert event["visual_check"]["description"] == "A worker beside a forklift."
    assert record_chain.verify(record)["ok"]
    assert [entry["action"] for entry in record_chain.entries(record)] == ["record-created", "reviewer-edit", "description-written"]


def test_the_verify_endpoints(runtime):
    record = reviewed(runtime)
    request = handler(f"/api/jobs/{JOB}/verify?video=1")
    request.do_GET()
    status, report = request.responses[0]
    assert status == 200 and report["ok"] and report["video_checked"] is True
    record["events"][1]["dismiss_reason"]["code"] = "duplicate"
    request = handler("/api/verify", record, "POST")
    request.do_POST()
    status, report = request.responses[0]
    assert status == 200 and not report["ok"] and report["broken"]["entry"] == 3
    request = handler("/api/verify", {"events": []}, "POST")
    request.do_POST()
    assert request.responses[0][1]["broken"]["reason"] == "The record has no hash chain."


def test_the_cli_reports_an_unreadable_file(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    assert verify_cli(path).returncode == 2


# Tampering that a chain must not absorb

def test_a_removed_entry_hash_or_a_nan_value_never_verifies(runtime, tmp_path):
    record = reviewed(runtime)
    del record["record_head"]  # the declared head would give it away; the chain itself must
    removed = json.loads(json.dumps(record))
    del removed["record_chain"]["entries"][-1]["sha256"]
    report = record_chain.verify(removed)
    assert not report["ok"] and report["broken"]["entry"] == 3 and "missing or malformed" in report["broken"]["reason"]
    # The hash removed and a value that cannot be hashed put in: nothing can be computed, and that is a broken link.
    nan = json.loads(json.dumps(removed))
    nan["record_chain"]["entries"][-1]["new_status"] = float("nan")
    report = record_chain.verify(nan)
    assert not report["ok"] and report["broken"]["entry"] == 3 and "cannot be hashed" in report["broken"]["reason"]
    nan["events"][1]["status"] = float("inf")
    assert any("event-002 differs" in p["reason"] for p in record_chain.verify(nan)["problems"])
    path = tmp_path / "nan.json"
    path.write_text(json.dumps(nan), encoding="utf-8")  # Python writes NaN and Infinity, which are not JSON
    result = verify_cli(path)
    assert result.returncode == 1 and "NOT verified" in result.stdout and "not a JSON value" in result.stdout
    with pytest.raises(record_chain.NotJSON):
        record_chain.loads('{"a": NaN}')


def test_an_edit_made_outside_the_workspace_is_not_sealed_by_the_next_review_edit(runtime):
    completed(runtime)
    patch("event-001", {"status": "reviewed", "summary": "The person steps back from the forks [obs-1]."})
    stored = server.read_job(JOB)
    stored["result"]["events"][0]["summary"] = "The person stays well clear of the forks [obs-1]."  # a text editor
    server.write_json(server.job_path(JOB), stored)
    # The reviewer then edits the same candidate in the UI: the change is refused, not appended over the edit.
    request = handler(f"/api/jobs/{JOB}/events/event-001", {"notes": "Checked against camera 2."}, "PATCH")
    request.do_PATCH()
    status, answer = request.responses[-1]
    assert status == 409 and answer["chain_broken"] and "no longer matches its hash chain" in answer["error"] and "event-001 differs" in answer["error"]
    after = server.read_job(JOB)
    assert len(record_chain.entries(after["result"])) == 2 and after["result"]["events"][0]["notes"] == ""
    assert not record_chain.verify(exported())["ok"]
    # An edit of another candidate is refused too, and so is a draft written on first open.
    request = handler(f"/api/jobs/{JOB}/events/event-002", {"status": "reviewed"}, "PATCH")
    request.do_PATCH()
    assert request.responses[-1][0] == 409
    after["result"]["drafts_pending"] = True
    after["result"]["events"][1]["history"] = []
    server.write_json(server.job_path(JOB), after)
    server.draft_pending(JOB)
    job = server.read_job(JOB)
    assert job["drafting"]["status"] == "failed" and "no longer matches its hash chain" in job["drafting"]["error"]
    assert len(record_chain.entries(job["result"])) == 2


def with_frame(runtime):
    """A completed review whose first candidate links an evidence frame, a predicted-box overlay and a crop."""
    result = completed(runtime, chain=False)
    frames = runtime / "jobs" / JOB / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    for name, data in (("event-001-1.jpg", b"frame"), ("event-001-1-predicted.jpg", b"overlay"), ("event-001-look.jpg", b"crop")):
        (frames / name).write_bytes(data)
    observation = result["events"][0]["observations"][0]
    observation["original_frame_url"] = f"/media/jobs/{JOB}/frames/event-001-1.jpg"
    observation["frame_url"] = f"/media/jobs/{JOB}/frames/event-001-1-predicted.jpg"
    result["events"][0]["visual_check"] = {"status": "confirmed", "time": 3.0, "description": "A worker beside a forklift.",
                                           "forklift": "yes", "person": "yes", "crop_url": f"/media/jobs/{JOB}/frames/event-001-look.jpg"}
    record_chain.start(result, server.now())
    server.write_json(server.job_path(JOB), {"id": JOB, "status": "completed", "source": result["source"], "result": result})
    return frames


def test_every_evidence_image_is_hashed_into_its_candidate(runtime, tmp_path):
    frames = with_frame(runtime)
    event = server.read_job(JOB)["result"]["events"][0]
    assert event["evidence_images"] == {name: hashlib.sha256(data).hexdigest() for name, data in (
        ("event-001-1.jpg", b"frame"), ("event-001-1-predicted.jpg", b"overlay"), ("event-001-look.jpg", b"crop"))}
    record = exported()
    report = record_chain.verify(record)
    assert report["ok"] and report["images_checked"] == 3, report["problems"]
    (frames / "event-001-1-predicted.jpg").write_bytes(b"an overlay with the boxes moved")
    report = record_chain.verify(record)
    assert not report["ok"] and "Evidence image event-001-1-predicted.jpg of candidate event-001 differs" in report["broken"]["reason"]
    assert record_chain.verify(record, frames=None)["ok"]  # without the images only the recorded hashes are checked
    path = tmp_path / "record.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    assert verify_cli(path, "--frames", str(frames)).returncode == 1
    request = handler(f"/api/jobs/{JOB}/events/event-002", {"status": "reviewed"}, "PATCH")
    request.do_PATCH()
    assert request.responses[-1][0] == 409 and "event-001-1-predicted.jpg" in request.responses[-1][1]["error"]
    (frames / "event-001-look.jpg").unlink()
    (frames / "event-001-1-predicted.jpg").write_bytes(b"overlay")
    assert "is missing" in record_chain.verify(record)["broken"]["reason"]


def test_a_live_review_whose_frames_folder_is_missing_does_not_verify(runtime):
    frames = with_frame(runtime)
    request = handler(f"/api/jobs/{JOB}/verify")
    request.do_GET()
    assert request.responses[0][1]["ok"] and request.responses[0][1]["images_checked"] == 3
    record = exported()
    for image in frames.iterdir():
        image.unlink()
    frames.rmdir()  # an incomplete copy of the runtime folder: the job record without its frames
    request = handler(f"/api/jobs/{JOB}/verify")
    request.do_GET()
    status, report = request.responses[0]
    assert status == 200 and not report["ok"] and report["images_checked"] == 3
    assert all("of candidate event-001 is missing" in p["reason"] for p in report["problems"]) and len(report["problems"]) == 3
    # An exported record checked on its own still verifies its hashes; only the images it can find are compared.
    request = handler("/api/verify", record, "POST")
    request.do_POST()
    assert request.responses[0][1]["ok"] and request.responses[0][1]["images_checked"] == 0



def test_a_review_made_before_chains_whose_frames_are_missing_does_not_verify(runtime):
    result = completed(runtime, chain=False)  # a record from before hash chains, copied without its frames folder
    observation = result["events"][0]["observations"][0]
    observation["original_frame_url"] = f"/media/jobs/{JOB}/frames/event-001-1.jpg"
    observation["frame_url"] = f"/media/jobs/{JOB}/frames/event-001-1-predicted.jpg"
    server.write_json(server.job_path(JOB), {"id": JOB, "status": "completed", "source": result["source"], "result": result})
    request = handler(f"/api/jobs/{JOB}/verify")
    request.do_GET()
    status, report = request.responses[0]
    assert status == 200 and not report["ok"] and report["images_checked"] == 2
    assert all("of candidate event-001 is missing" in p["reason"] for p in report["problems"]) and len(report["problems"]) == 2

def test_the_review_status_follows_from_the_hashed_candidate_statuses(runtime):
    completed(runtime)
    patch("event-001", {"status": "reviewed", "summary": "The person steps back from the forks [obs-1]."})
    record = exported()
    assert record["review_status"] == "partially-reviewed" and record_chain.verify(record)["ok"]
    record["review_status"] = "reviewed"
    report = record_chain.verify(record)
    assert not report["ok"] and "review status 'reviewed' does not follow" in report["broken"]["reason"]
    stored = server.read_job(JOB)
    stored["result"]["review_status"] = "reviewed"
    server.write_json(server.job_path(JOB), stored)
    request = handler(f"/api/jobs/{JOB}/events/event-002", {"notes": "Seen."}, "PATCH")
    request.do_PATCH()
    assert request.responses[-1][0] == 409 and "review status" in request.responses[-1][1]["error"]


@pytest.mark.parametrize("value", [[], {}, None, 7])
def test_a_candidate_id_that_is_not_text_is_reported_not_raised(runtime, value):
    record = reviewed(runtime)
    record["events"][0]["id"] = value
    report = record_chain.verify(record)
    assert not report["ok"] and any("no valid ID" in p["reason"] for p in report["problems"])
    request = handler("/api/verify", record, "POST")
    request.read_json = lambda limit=None: record
    request.do_POST()
    assert request.responses[0][0] == 200 and request.responses[0][1]["ok"] is False


def test_a_candidate_status_that_is_not_text_is_reported_by_the_api_and_cli(runtime, tmp_path):
    record = reviewed(runtime)
    record["events"][0]["status"] = ["reviewed"]
    request = handler("/api/verify", record, "POST")
    request.do_POST()
    status, report = request.responses[0]
    assert status == 200 and not report["ok"]
    assert any(p["kind"] == "candidate" and "event-001 has an invalid status" in p["reason"] for p in report["problems"])

    job = server.read_job(JOB)
    job["result"]["events"][0]["status"] = ["reviewed"]
    server.write_json(server.job_path(JOB), job)
    request = handler(f"/api/jobs/{JOB}/verify")
    request.do_GET()
    assert request.responses[0][0] == 200 and not request.responses[0][1]["ok"]

    path = tmp_path / "record.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    check = verify_cli(path)
    assert check.returncode == 1 and "event-001 has an invalid status" in check.stdout and not check.stderr


def test_a_record_made_before_side_files_still_verifies(runtime):
    record = reviewed(runtime)
    assert "side_files" not in record
    report = record_chain.verify(record)
    assert report["ok"] and report["observations_checked"] == 0
    for block in ({"version": "side-files-v9", "files": {}}, {"version": "side-files-v1", "files": {"../job.json": "0" * 64}}):
        changed = {**record, "side_files": block}
        assert not record_chain.verify(changed)["ok"]


FIXTURE = ROOT / "tests" / "fixtures" / "record-scan-chain-v1.json"


def flip_candidate_links(record):
    links = record["events"][0]["evidence_coverage"]
    links["state"] = "needs-review" if links["state"] == "linked" else "linked"


def flip_record_links(record):
    record["evidence_coverage"]["needs_review"] += 1


def flip_form_state(record):
    record["events"][0]["translation_state"] = "current" if record["events"][0]["translation_state"] != "current" else "missing"


@pytest.mark.parametrize("edit, reason", [
    (flip_candidate_links, "evidence links of candidate event-001 do not follow"),
    (flip_record_links, "evidence-link totals do not follow"),
    (flip_form_state, "Chinese-draft state of candidate event-001 does not follow"),
    (lambda r: r.update(reviewer_signature="Approved by the safety manager"), "a field that TraceBrief does not write: 'reviewer_signature'"),
    (lambda r: r.update(drafts_pending="no"), "drafts_pending"),
    (lambda r: r.update(record_head="e0f7"), "declared head"),
])
def test_an_export_whose_derived_or_unknown_fields_were_edited_does_not_verify(runtime, tmp_path, edit, reason):
    """What an export adds outside the hashed content (the evidence links, the form's draft state) is recomputed, and
    a top-level field TraceBrief never writes is refused."""
    record = reviewed(runtime)
    assert record_chain.verify(record)["ok"]
    assert record["events"][0]["evidence_coverage"]["state"] == "linked" and record["evidence_coverage"]["briefs"] == 2
    edit(record)
    report = record_chain.verify(record)
    assert not report["ok"] and reason in report["broken"]["reason"], report["broken"]
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    check = verify_cli(path)
    assert check.returncode == 1 and "NOT verified" in check.stdout and reason in check.stdout


@pytest.mark.parametrize("edit", [flip_candidate_links, flip_record_links, flip_form_state,
                                  lambda r: r.update(reviewer_signature="Approved by the safety manager")])
def test_the_shipped_fixture_fails_once_a_derived_or_unknown_field_is_edited(edit):
    record = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert record_chain.verify(record, frames=None)["ok"]
    edit(record)
    assert not record_chain.verify(record, frames=None)["ok"]


def test_a_stored_record_without_the_exports_derived_fields_still_verifies(runtime):
    reviewed(runtime)
    stored = server.read_job(JOB)["result"]
    assert "evidence_coverage" not in stored and "record_head" not in stored and "evidence_coverage" not in stored["events"][0]
    assert record_chain.verify(stored)["ok"] and record_chain.stored_problems(stored) == []
