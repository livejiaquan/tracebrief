"""Evidence links of a brief: each sentence of the overview restates the record or cites an observation.

These check how sentences are linked (src/tracebrief/evidence.py) and that a brief with an unlinked
sentence is never marked reviewed silently; they do not judge whether a sentence is true.
"""
import io
import json

import pytest

from tracebrief import evidence, server
from tracebrief.generation import baseline, compose

JOB = "aaaaaaaaaaaaaaaa"


def make_event(**overrides):
    event = {"id": "event-001", "start": 1.0, "end": 9.0, "status": "draft", "title": "Fixture", "summary": "", "notes": "",
             "history": [], "uncertainties": ["No physical distance has been established."], "review_questions": [],
             "observations": [{"id": "event-001-obs-1", "time": 2.0, "text": "At 2s: Predicted person and forklift boxes are close but do not overlap in the image."},
                              {"id": "event-001-obs-2", "time": 3.0, "text": "At 3s: Predicted person and forklift boxes overlap in the image."}],
             "visual_check": {"status": "confirmed", "time": 3.0, "description": "A worker walks beside a forklift in the aisle.",
                              "forklift": "yes", "person": "yes"}}
    event.update(overrides)
    return event


def drafted(summary):
    """The overview a model draft becomes after generation.compose."""
    event = make_event()
    draft = {"title": "Person beside forklift", "summary": summary, "review_questions": ["Is another camera view available?"],
             "evidence_ids": ["event-001-obs-1", "event-001-obs-2"]}
    event["summary"] = compose(draft, event)["summary"]
    return event


def test_a_composed_model_draft_is_fully_linked():
    event = drafted("At 3s a worker walks beside a forklift in the aisle.")
    coverage = evidence.coverage(event)
    assert coverage["state"] == "linked" and coverage["total"] == 2 and coverage["ratio"] == 1.0
    visual, record = coverage["sentences"]
    assert visual["basis"] == "visual-check" and visual["links"] == ["visual-check"]
    assert record["basis"] == "detector-record" and record["links"] == ["event-001-obs-1", "event-001-obs-2"]
    assert record["text"] == "Detector record: predicted person and forklift boxes are close at 2s and overlap at 3s."


@pytest.mark.parametrize("affirmative, negative", [
    ("A person walks beside a forklift in the aisle.", "A person does not walk beside a forklift in the aisle."),
    ("A person walks beside a forklift.", "A person never walks beside a forklift."),
    ("A person walks beside a forklift.", "No person walks beside a forklift."),
    ("A person walks beside a forklift carrying a box.", "A person walks beside a forklift without carrying a box."),
    ("A person walks beside a forklift in the aisle.", "A person doesn’t walk beside a forklift in the aisle."),
])
def test_opposite_negation_does_not_link_to_the_visual_check(affirmative, negative):
    event = make_event()
    for description, sentence in [(affirmative, negative), (negative, affirmative)]:
        event["visual_check"]["description"] = description
        row = evidence.coverage(event, sentence)["sentences"][0]
        assert not row["supported"] and row["links"] == []
        assert evidence.support(f"{sentence} [obs-1]", event)["basis"] == "citation"


def test_negation_cannot_move_to_a_different_claim_in_the_visual_check():
    description = "The person did not stop but the forklift moved."
    event = make_event(visual_check={"status": "confirmed", "time": 3.0, "description": description})
    row = evidence.support("The person stopped but the forklift did not move.", event)
    assert not row["supported"] and row["links"] == []
    row = evidence.support("The person  did not stop but the forklift moved [obs-1].", event)
    assert row["basis"] == "visual-check" and row["links"] == ["visual-check", "event-001-obs-1"]
    event["visual_check"]["description"] = "The person did not stop but the forklift moved [obs-2]."
    assert evidence.support(description, event)["basis"] == "visual-check"


def test_the_fixed_template_links_each_observation_to_its_own_sentence():
    event = make_event()
    event["summary"] = baseline(event)["summary"]
    coverage = evidence.coverage(event)
    assert coverage["state"] == "linked" and [r["basis"] for r in coverage["sentences"]] == ["visual-check", "detector-record", "detector-record"]
    assert [r["links"] for r in coverage["sentences"][1:]] == [["event-001-obs-1"], ["event-001-obs-2"]]


@pytest.mark.parametrize("extra", ["The driver seems distracted by a phone.",
                                   # Most of the description, plus a claim it does not make, is not a restatement.
                                   "A worker walks beside a forklift in the aisle and then runs toward the dock carrying two heavy crates."])
def test_a_model_sentence_beyond_the_record_needs_review(extra):
    event = drafted(f"A worker walks beside a forklift in the aisle. {extra}")
    coverage = evidence.coverage(event)
    unlinked = [r for r in coverage["sentences"] if not r["supported"]]
    assert coverage["state"] == "needs-review" and coverage["unsupported"] == 1 and coverage["total"] == 3
    assert unlinked[0]["text"] == extra and "cites no observation" in unlinked[0]["reason"]
    assert evidence.summary([{**event, "evidence_coverage": coverage}])["needs_review"] == 1


@pytest.mark.parametrize("summary", ["The person steps back from the forks [obs-2].", "The person steps back from the forks (event-001-obs-2).",
                                     "The person steps back from the forks. [obs-2]"])
def test_a_reviewer_sentence_is_linked_by_citing_an_observation(summary):
    coverage = evidence.coverage(make_event(summary=summary))
    assert coverage["total"] == 1 and coverage["state"] == "linked"  # a citation after the full stop belongs to the sentence
    assert coverage["sentences"][0]["basis"] == "citation" and coverage["sentences"][0]["links"] == ["event-001-obs-2"]


@pytest.mark.parametrize("sentence, reason", [
    ("The person steps back [obs-9].", "obs-9, which is not in the observation record"),
    ("The forklift was 2.5 m from the person [obs-1].", "number that is not in the observations"),
    ("The person was struck by the forklift [obs-2].", "consequence or responsibility"),
])
def test_citations_numbers_and_claims_are_checked(sentence, reason):
    row = evidence.coverage(make_event(summary=sentence))["sentences"][0]
    assert not row["supported"] and reason in row["reason"]


def test_an_observation_id_is_not_a_number_and_the_time_of_an_observation_is():
    coverage = evidence.coverage(make_event(summary="At 3s the person waves [event-001-obs-2]."))
    assert coverage["state"] == "linked"


def test_a_visual_check_with_a_full_stop_stays_one_sentence():
    event = make_event()
    event["visual_check"]["description"] = "A worker walks beside a forklift. He carries a box."
    event["summary"] = baseline(event)["summary"]
    coverage = evidence.coverage(event)
    assert coverage["total"] == 3 and coverage["state"] == "linked"
    assert coverage["sentences"][0]["text"] == "Visual check at 3s: A worker walks beside a forklift. He carries a box."


def test_chinese_sentences_are_split_and_linked():
    coverage = evidence.coverage(make_event(summary="人員在堆高機旁邊走過 [obs-1]。駕駛員沒有停車。"))
    assert [r["supported"] for r in coverage["sentences"]] == [True, False]


def test_an_empty_overview_has_no_ratio():
    coverage = evidence.coverage(make_event(summary="  "))
    assert coverage == {**coverage, "state": "empty", "total": 0, "ratio": None}


# The review workspace

def write_job(tmp_path, monkeypatch, summary):
    monkeypatch.setattr(server, "RUNTIME", tmp_path)
    result = {"id": JOB, "title": "Fixture", "source_label": "Fixture", "source_sha256": "a" * 64, "generated_at": "2026-11-05T00:00:00+00:00",
              "hardware_label": "test", "review_status": "unreviewed", "events": [make_event(summary=summary)]}
    server.record_chain.start(result, server.now())
    server.write_json(server.job_path(JOB), {"id": JOB, "status": "completed", "result": result})


def handler(path, body=None, command="PATCH"):
    value = object.__new__(server.Handler)
    value.path, value.command, value.headers = path, command, {}
    value.responses, value.sent = [], []
    value.json_response = lambda answer, status=200: value.responses.append((status, answer))
    value.send_response = lambda status: value.sent.append(("status", status))
    value.send_header = lambda name, content: value.sent.append((name, content))
    value.end_headers = lambda: None
    value.wfile = io.BytesIO()
    value.read_json = lambda limit=None: body or {}
    return value


def patch(body):
    request = handler(f"/api/jobs/{JOB}/events/event-001", body)
    request.do_PATCH()
    return request.responses[-1]


def test_a_brief_with_an_unlinked_sentence_is_not_marked_reviewed_silently(tmp_path, monkeypatch):
    write_job(tmp_path, monkeypatch, "A worker walks beside a forklift in the aisle. The driver seems distracted.")
    before = server.job_path(JOB).read_bytes()
    status, answer = patch({"status": "reviewed"})
    assert status == 409 and answer["unsupported"] == ["The driver seems distracted."] and answer["confirm"] == "accept_unsupported"
    assert server.job_path(JOB).read_bytes() == before
    assert patch({"status": "draft", "notes": "Saved as a draft."})[0] == 200  # a draft may hold it
    status, answer = patch({"status": "reviewed", "accept_unsupported": True})
    assert status == 200 and answer["event"]["evidence_coverage"]["state"] == "accepted"
    event = server.read_job(JOB)["result"]["events"][0]
    assert event["unsupported_accepted"]["sentences"] == ["The driver seems distracted."]
    assert event["history"][-1]["accepted_unsupported"] == ["The driver seems distracted."]
    assert patch({"status": "reviewed", "notes": "Same sentences."})[0] == 200  # already accepted
    status, answer = patch({"status": "reviewed", "summary": event["summary"] + " The person waves."})
    assert status == 409 and answer["unsupported"] == ["The person waves."]
    assert patch({"status": "draft"})[0] == 200 and "unsupported_accepted" not in server.read_job(JOB)["result"]["events"][0]


def test_a_linked_brief_is_marked_reviewed_at_once(tmp_path, monkeypatch):
    write_job(tmp_path, monkeypatch, "The person steps back [obs-2].")
    status, answer = patch({"status": "reviewed"})
    assert status == 200 and answer["event"]["evidence_coverage"]["state"] == "linked"
    assert answer["result"]["evidence_coverage"]["supported"] == 1


def test_the_coverage_of_an_edit_is_checked_without_saving(tmp_path, monkeypatch):
    write_job(tmp_path, monkeypatch, "Old text.")
    before = server.job_path(JOB).read_bytes()
    request = handler(f"/api/jobs/{JOB}/events/event-001/coverage", {"summary": "New text [obs-1]. Unlinked text."}, "POST")
    request.do_POST()
    status, coverage = request.responses[0]
    assert status == 200 and [r["supported"] for r in coverage["sentences"]] == [True, False]
    assert server.job_path(JOB).read_bytes() == before
    # An edited observation changes the detector timeline the overview must restate.
    request = handler(f"/api/jobs/{JOB}/events/event-001/coverage", {
        "summary": "Detector record: predicted person and forklift boxes overlap at 2s and 3s.",
        "observations": [{"id": "event-001-obs-1", "text": "At 2s: Predicted person and forklift boxes overlap in the image."}]}, "POST")
    request.do_POST()
    assert request.responses[0][1]["state"] == "linked"
    request = handler(f"/api/jobs/{JOB}/events/event-001/coverage", {"summary": 3}, "POST")
    request.do_POST()
    assert request.responses[0][0] == 400


def test_the_workspace_and_the_exports_show_each_briefs_links(tmp_path, monkeypatch):
    write_job(tmp_path, monkeypatch, "A worker walks beside a forklift in the aisle. <b>Unlinked</b> claim.")
    request = handler(f"/api/jobs/{JOB}", command="GET")
    request.do_GET()
    shown = request.responses[0][1]["result"]
    assert shown["events"][0]["evidence_coverage"]["state"] == "needs-review" and shown["record_head"]["entries"] == 1
    result = server.read_job(JOB)["result"]
    page = server.export_html(server.present(result))
    assert "Evidence links · Needs review · 1 of 2 sentences linked" in page
    assert "&lt;b&gt;Unlinked&lt;/b&gt; claim. <small>No evidence link:" in page and "<b>Unlinked" not in page
    assert "href='#event-001-look'>visual check</a>" in page and "id='event-001-look'" in page
    assert "Evidence links: 1 of 2 sentences in 1 brief · 1 brief need review" in page
    record = server.export_record(result)
    assert record["events"][0]["evidence_coverage"]["unsupported"] == 1
    assert record["evidence_coverage"] == {"version": "links-v1", "briefs": 1, "sentences": 2, "supported": 1, "ratio": 0.5,
                                           "needs_review": 1, "accepted": 0}
    assert json.loads(json.dumps(record)) == record
