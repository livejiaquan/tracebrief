"""Dismiss reason codes: required to dismiss, kept in the record and its exports, and the same list everywhere."""
import io
import json
from pathlib import Path
import re

import pytest

from tracebrief import near_miss, record_chain, server

ROOT = Path(__file__).resolve().parents[1]
JOB = "cccccccccccccccc"


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "RUNTIME", tmp_path)
    result = {"id": JOB, "title": "Fixture", "source_label": "Fixture", "source_sha256": "a" * 64, "generated_at": "2026-11-05T00:00:00+00:00",
              "hardware_label": "test", "review_status": "unreviewed",
              "events": [{"id": "event-001", "start": 0.0, "end": 4.0, "status": "draft", "title": "Fixture", "summary": "", "notes": "",
                          "observations": [], "uncertainties": [], "review_questions": [], "history": []}]}
    record_chain.start(result, server.now())
    server.write_json(server.job_path(JOB), {"id": JOB, "status": "completed", "result": result})
    return JOB


def patch(body):
    request = object.__new__(server.Handler)
    request.headers = {}
    request.path, responses = f"/api/jobs/{JOB}/events/event-001", []
    request.read_json = lambda limit=None: body
    request.json_response = lambda answer, status=200: responses.append((status, answer))
    request.do_PATCH()
    return responses[-1]


@pytest.mark.parametrize("code", sorted(set(server.DISMISS_REASONS) - {"other"}))
def test_each_code_dismisses_without_a_note(job, code):
    status, answer = patch({"status": "dismissed", "dismiss_reason": code})
    assert status == 200 and answer["event"]["dismiss_reason"] == {"code": code, "label": server.DISMISS_REASONS[code]}


@pytest.mark.parametrize("body, error", [({"status": "dismissed"}, "Choose a reason"), ({"status": "dismissed", "dismiss_reason": "boring"}, "Choose a reason"),
                                         ({"status": "dismissed", "dismiss_reason": ["shelf-rack"]}, "Choose a reason"),
                                         ({"status": "dismissed", "dismiss_reason": "other", "notes": " "}, "reviewer note")])
def test_a_dismissal_without_a_valid_reason_is_refused_and_nothing_is_written(job, body, error):
    before = server.job_path(JOB).read_bytes()
    status, answer = patch(body)
    assert status == 400 and error in answer["error"] and server.job_path(JOB).read_bytes() == before


def test_the_reason_is_kept_until_the_candidate_is_reopened(job):
    patch({"status": "dismissed", "dismiss_reason": "parked-no-person"})
    status, answer = patch({"status": "dismissed", "notes": "Checked camera 2 as well."})  # an update keeps the code
    assert status == 200 and answer["event"]["dismiss_reason"]["code"] == "parked-no-person"
    status, answer = patch({"status": "draft"})
    event = server.read_job(JOB)["result"]["events"][0]
    assert "dismiss_reason" not in event and event["history"][-1]["changes"]["dismiss_reason"]["before"]["code"] == "parked-no-person"
    assert record_chain.verify(server.export_record(server.read_job(JOB)["result"]))["ok"]


def test_saving_text_keeps_the_recorded_dismissal_explanation(job):
    status, dismissed = patch({"status": "dismissed", "dismiss_reason": "other", "notes": "The worker is behind a barrier."})
    assert status == 200
    status, saved = patch({"notes": "Checked a second camera."})
    assert status == 200
    assert saved["event"]["status"] == "dismissed"
    assert saved["event"]["notes"] == "Checked a second camera."
    assert saved["event"]["dismiss_reason"] == dismissed["event"]["dismiss_reason"]


def test_exports_show_the_reason(job):
    patch({"status": "dismissed", "dismiss_reason": "operator-on-board"})
    result = server.read_job(JOB)["result"]
    assert "Dismissed: The person is the operator on board" in server.export_html(result)
    assert server.export_record(result)["events"][0]["dismiss_reason"]["code"] == "operator-on-board"
    form = near_miss.form_html(server.present(result), "zh")
    assert "人員為車上操作員" in form and "虛驚事件通報單" in form and "class='page'><header>" not in form  # listed, not reported


def test_the_page_the_script_and_the_form_list_the_same_codes():
    page = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    select = page[page.index('<select id="dismiss-reason"'):page.index("</select>", page.index('<select id="dismiss-reason"'))]
    options = dict(re.findall(r'<option value="([a-z-]+)">([^<]+)</option>', select))
    assert options == server.DISMISS_REASONS
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    shorts = script[script.index("const SHORT_REASONS"):script.index("};", script.index("const SHORT_REASONS"))]
    assert set(server.DISMISS_REASONS) <= {key.strip("'") for key in re.findall(r"^\s+('?[a-z-]+'?):", shorts, re.M)}
    assert set(near_miss.DISMISS_ZH) == set(server.DISMISS_REASONS)
    assert json.loads(json.dumps(server.DISMISS_REASONS)) == server.DISMISS_REASONS
