"""The near-miss report form (繁體中文 or English): its fields, what is marked as a model draft, and the translation path.

The translation runs on the drafting worker with a stub llama_cpp (tests/conftest.py); these tests
check what is sent, what is printed and what is refused, not the quality of a real translation.
"""
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from test_backend_badge import run_script
from tracebrief import cpu_pipeline, near_miss, record_chain, server, translate_prompt, workers

ROOT = Path(__file__).resolve().parents[1]
JOB = "dddddddddddddddd"
VISUAL = "A worker walks beside a forklift in the aisle."
MODEL_SENTENCE = "At 3s a worker walks beside a forklift in the aisle."
TIMELINE = "Detector record: predicted person and forklift boxes are close at 2s and overlap at 3s."


def make_event(index=1, **overrides):
    event_id = f"event-{index:03d}"
    event = {"id": event_id, "start": 1.0, "end": 9.0, "status": "reviewed", "title": "Person beside forklift in aisle",
             "summary": f"{MODEL_SENTENCE} {TIMELINE}", "notes": "Checked against camera 2.", "history": [],
             "generation_method": "local-qwen-draft", "uncertainties": [], "review_questions": [],
             "observations": [{"id": f"{event_id}-obs-1", "time": 2.0, "text": "At 2s: Predicted person and forklift boxes are close but do not overlap in the image."},
                              {"id": f"{event_id}-obs-2", "time": 3.0, "text": "At 3s: Predicted person and forklift boxes overlap in the image."}],
             "visual_check": {"status": "confirmed", "time": 3.0, "description": VISUAL, "forklift": "yes", "person": "yes"}}
    event.update(overrides)
    return event


def make_result(events=None, **overrides):
    result = {"id": JOB, "title": "Warehouse interaction 01", "source_label": "Synthetic warehouse", "source_sha256": "a" * 64,
              "generated_at": "2026-11-05T13:44:01+00:00", "hardware_label": "Host CPU", "events": events or [make_event()]}
    result.update(overrides)
    record_chain.start(result, "2026-11-05T13:44:02+00:00")
    return result


def translated(event, zh="第 3 秒，一名人員走在走道上的堆高機旁。"):
    return {**event, "translation_zh": {"prompt_version": translate_prompt.PROMPT_VERSION, "source_sha256": near_miss.source_sha256(event),
                                        "sentences": [{"en": MODEL_SENTENCE, "zh": zh, "errors": []}], "method": "local-qwen-translation"}}


def test_the_chinese_form_has_every_field_and_marks_the_model_text(monkeypatch):
    monkeypatch.delenv("TRACEBRIEF_LLM_MODEL", raising=False)
    result = make_result([translated(make_event())])
    form = near_miss.form_html(server.present(result), "zh")
    for label in ("虛驚事件通報單（堆高機）", "發生日期時間", "地點／攝影機", "作業類別", "堆高機作業", "涉及人員（不記名）", "事件經過",
                  "可能原因", "改善建議", "證據影格", "影片 SHA-256", "紀錄雜湊（雜湊鏈最新一筆）", "審查人", "主管確認", "簽名"):
        assert label in form, label
    assert "第 3 秒，一名人員走在走道上的堆高機旁。" in form and "模型草稿，待主管確認" in form
    # The detector timeline has a fixed translation, the English kept beside it; neither is a model draft.
    assert "偵測紀錄：預測的人員框與堆高機框在第 2 秒接近，在第 3 秒重疊。" in form and "固定譯文（偵測紀錄）" in form
    assert f"<small class='en'>{TIMELINE}</small>" in form
    assert "a" * 64 in form and record_chain.head(result) in form and "已審查" in form and "TB-dddddddd-event-001" in form
    assert "〔<a href='#event-001-look'>視覺檢查</a>〕" in form and "2／2 句皆有證據連結" in form
    assert "（由主管填寫）" in form and "錄影時間未記錄；影片第 00:02–00:03" in form and "2026-11-05 13:44:01 UTC" in form


def test_without_a_checked_translation_the_model_sentence_stays_in_english(monkeypatch):
    monkeypatch.delenv("TRACEBRIEF_LLM_MODEL", raising=False)
    form = near_miss.form_html(server.present(make_result()), "zh")
    assert f"{MODEL_SENTENCE} <span class='refs'>" in form and "英文原文（未翻譯）" in form
    assert "本機語言模型未設定，模型撰寫的句子以英文原文呈現" in form
    # A translation of an earlier overview is not used once the overview changes.
    event = translated(make_event())
    event["summary"] = event["summary"].replace("worker", "person")
    assert near_miss.translation_state(event) == "stale"
    assert "一名人員走在走道上的堆高機旁" not in near_miss.form_html(server.present(make_result([event])), "zh")


def test_a_template_brief_needs_no_model(monkeypatch):
    from tracebrief.generation import baseline
    event = make_event(generation_method="fixed-template", visual_check={"status": "unavailable", "reason": "Not configured."})
    event["summary"] = baseline(event)["summary"]
    assert near_miss.translation_state(event) == "not-needed"
    form = near_miss.form_html(server.present(make_result([event])), "zh")
    assert "第 2 秒：影像中預測的人員框與堆高機框接近，但未重疊。" in form and "模型草稿" not in form


def test_the_english_form_and_the_scan_camera_and_wall_clock():
    event = make_event(wall_clock={"start": "2026-11-04T22:15:01+08:00", "end": "2026-11-04T22:15:09+08:00", "peak": "2026-11-04T22:15:03+08:00"})
    result = make_result([event], scan={"site_name": "Taoyuan DC", "camera_name": "Dock 1 east", "zone": "Loading dock",
                                        "start": "2026-11-04T22:15:00+08:00", "start_source": "filename"})
    stored = json.dumps(result)
    form = near_miss.form_html(result, "en")
    assert "Near-miss report (forklift)" in form and "Taoyuan DC · Dock 1 east · Loading dock" in form
    assert "2026-11-04 22:15:02 (UTC+08:00)" in form and f"{MODEL_SENTENCE} <span class='refs'>" in form
    assert json.dumps(result) == stored
    assert "Model draft, to be confirmed by the supervisor" in form and "<html lang='en'>" in form


def test_the_review_and_exports_show_the_same_observed_incident_time():
    event = make_event(wall_clock={"start": "2026-11-04T22:15:01+08:00"})
    result = make_result([event], scan={"camera_name": "Dock 1 east", "start": "2026-11-04T22:15:00+08:00",
                                        "start_source": "filename"})
    for document in (server.export_html(result), server.export_form(result, "en")):
        assert "2026-11-04 22:15:02 (UTC+08:00)" in document
        assert "00:02–00:03 into the recording" in document
    assert "Playback window" in server.export_html(result)
    run_script("""
state.result = RESULT;
selectEvent(RESULT.events[0].id);
assert.match($('event-range').textContent, /Observed incident time · 22:15:02–22:15:03/);
assert.match($('event-range').textContent, /Playback window · 00:01–00:09/);
""", setup=f"const RESULT = {json.dumps(result)};")


@pytest.mark.parametrize("lang, speed, countdown", [
    ("en", "Forklift speed toward person", "time to contact"),
    ("zh", "堆高機朝向人員的速度", "預估接觸時間"),
])
def test_the_form_shows_estimated_speed_without_a_contact_countdown(lang, speed, countdown):
    ranking = {"distance_m": 0.8, "closing_mps": 1.2, "ttc_s": 0.7, "forklift_moving": True}
    form = near_miss.form_html(make_result([make_event(ranking=ranking)]), lang)
    assert speed in form and "1.2" in form
    assert countdown not in form


def test_the_form_cites_only_the_two_regulations_in_sources():
    sources = (ROOT / "docs" / "SOURCES.md").read_text(encoding="utf-8")
    assert "| S26 |" in sources and "N0060027" in sources and "| S27 |" in sources and "1910.178" in sources
    for lang in near_miss.LANGUAGES:
        text = near_miss.REFERENCES[lang]
        citations = re.findall(r"(?:\bArticles?\s+|第\s*)(\d+(?:-\d+)?)|"
                               r"(?:\bCFR\s+|(?=\b\d+\.\d+))(\d+(?:\.\d+)*(?:\([a-z0-9]+\))*)", text)
        assert [article or cfr for article, cfr in citations] == ["12-1", "1910.178(l)(4)"]
    assert "職業安全衛生管理辦法" in near_miss.REFERENCES["zh"] and "非法定表單" in near_miss.REFERENCES["zh"]


def test_dismissed_candidates_are_listed_not_reported():
    events = [make_event(1), make_event(2, status="dismissed", dismiss_reason={"code": "duplicate", "label": "Duplicate"})]
    form = near_miss.form_html(server.present(make_result(events)), "zh")
    assert form.count("<section class='page'>") == 1 and "event-002 · 00:02–00:03 · 與其他候選重複" in form
    every = near_miss.form_html(server.present(make_result([make_event(1, status="dismissed")])), "en")
    assert "This record has no candidate to report" in every


def test_an_all_dismissed_form_keeps_each_explanation_and_every_form_ends_with_the_record_hash():
    explained = {"code": "other", "label": server.DISMISS_REASONS["other"], "text": "The worker is <behind> a barrier."}
    result = make_result([make_event(1, status="dismissed", dismiss_reason=explained),
                          make_event(2, status="dismissed", dismiss_reason={"code": "duplicate", "label": "Duplicate"})])
    for lang in near_miss.LANGUAGES:
        form = near_miss.form_html(server.present(result), lang)
        assert "class='page'><header>" not in form  # nothing reported
        footer = form[form.rindex("<footer>"):]
        assert "The worker is &lt;behind&gt; a barrier." in footer and "event-002" in footer
        assert record_chain.head(result) in footer and "a" * 64 in footer
    reported = make_result()
    footer = near_miss.form_html(server.present(reported), "zh")
    assert record_chain.head(reported) in footer[footer.rindex("<footer>"):]


def test_review_text_is_escaped():
    event = make_event(summary="<script>x()</script> [obs-1].", notes="<img src=x>")
    form = near_miss.form_html(server.present(make_result([event])), "zh")
    assert "<script>x()" not in form and "&lt;script&gt;" in form and "<img src=x>" not in form
    with pytest.raises(ValueError):
        near_miss.form_html(make_result(), "fr")


@pytest.mark.parametrize("chinese, error", [
    ("第 3 秒，一名人員走在堆高機旁。", None),
    ("一名人員走在堆高機旁。", "number"),
    ("第 3 秒，一名人員走在堆高机旁。", "simplified"),
    ("第 3 秒，一名人員 walking beside 堆高機。", "English words"),
    ("第 3 秒，人員walking在堆高機旁。", "English words"),
    ("第 3 秒，一名人員與堆高機相撞。", "consequence"),
    ("At 3s a worker walks beside a forklift.", "no Chinese text"),
])
def test_a_translated_sentence_is_checked(chinese, error):
    errors = translate_prompt.check("At 3s a worker walks beside a forklift.", chinese)
    assert (not errors) if error is None else any(error in e for e in errors), errors


def test_a_repeated_number_must_be_kept_as_often_as_in_the_english():
    errors = translate_prompt.check("At 3s, 3 workers wait.", "第 3 秒，人員在等待。")
    assert errors == ["The translation changed, added or dropped a number."]
    assert translate_prompt.check("At 3s, 3 workers wait.", "第 3 秒，3 名人員在等待。") == []
    assert translate_prompt.check("At 3s on CAM02 the NVR shows a worker.", "第 3 秒，CAM02 的 NVR 畫面有一名人員。") == []  # codes may stay


def test_a_translation_can_express_a_negative_claim_in_affirmative_words():
    assert translate_prompt.check("No one was hurt.", "所有人都平安。") == []


def test_citations_are_not_sent_to_the_model_and_come_back_after(tmp_path):
    event = make_event(summary="The person steps back [obs-2]. The forklift waits (event-001-obs-1).")
    sent = []

    def run(sentences, root, directory, name):
        sent.extend(sentences)
        return {"raw_text": json.dumps({"sentences": ["人員往後退。", "堆高機在等待。"]}, ensure_ascii=False), "model_sha256": "b" * 64}
    record = near_miss.translate(event, ROOT, tmp_path, run=run)
    assert sent == ["The person steps back.", "The forklift waits."]
    assert [s["zh"] for s in record["sentences"]] == ["人員往後退。 [obs-2]", "堆高機在等待。 event-001-obs-1"]
    assert record["method"] == "local-qwen-translation" and record["model_sha256"] == "b" * 64


def test_a_failed_translation_keeps_the_english(tmp_path):
    def run(sentences, root, directory, name):
        raise workers.WorkerUnavailable("not started")
    record = near_miss.translate(make_event(), ROOT, tmp_path, run=run)
    assert record["method"] == "english-original" and "not started" in record["errors"][0]
    assert record["sentences"] == [{"en": MODEL_SENTENCE, "zh": None, "model_text": None, "errors": ["Not translated."]}]


@pytest.fixture
def llm(tmp_path, monkeypatch, stub_llama):
    model = tmp_path / "models" / "llm.gguf"
    model.parent.mkdir()
    model.write_bytes(b"llm" * 1000)
    monkeypatch.setenv("TRACEBRIEF_LLM_MODEL", str(model))
    monkeypatch.setenv("TRACEBRIEF_LLM_PYTHON", sys.executable)
    monkeypatch.delenv("TRACEBRIEF_CPU_WORKERS", raising=False)
    return model


def test_the_drafting_worker_translates_with_the_sentence_count_fixed(tmp_path, llm):
    output = cpu_pipeline.translate(["At 3s a worker walks beside a forklift.", "The person waits."], ROOT, tmp_path, "event-001")
    assert output["prompt_version"] == "zh-form-v1" and output["model_sha256"] == workers.sha256(llm)
    assert translate_prompt.parse(output["raw_text"], 2) == ["第 3 秒，人員在堆高機旁。", "第 秒，人員在堆高機旁。"]
    request = json.loads((tmp_path / "translation-event-001-input.json").read_text(encoding="utf-8"))
    assert request["task"] == "translate-zh" and (tmp_path / "translation-event-001.log").is_file()
    audit = cpu_pipeline.generate(make_event(summary=""), ROOT, tmp_path)  # the same resident worker drafts too
    assert audit["method"] == "local-qwen-draft" and workers.WORKERS["draft"].starts == 1


def handler(path, command="POST"):
    value = object.__new__(server.Handler)
    value.path, value.command, value.headers = path, command, {}
    value.responses, value.sent = [], []
    value.json_response = lambda answer, status=200: value.responses.append((status, answer))
    value.send_response = lambda status: value.sent.append(("status", status))
    value.send_header = lambda name, content: value.sent.append((name, content))
    value.end_headers = lambda: None
    value.wfile = io.BytesIO()
    value.read_json = lambda limit=None: {}
    return value


def test_translations_are_stored_as_chain_entries(tmp_path, monkeypatch, llm):
    monkeypatch.setattr(server, "RUNTIME", tmp_path / "runtime")
    result = make_result([make_event(1), make_event(2, status="dismissed", dismiss_reason={"code": "duplicate"})])
    server.write_json(server.job_path(JOB), {"id": JOB, "status": "completed", "result": result})
    queued = []
    monkeypatch.setattr(server, "POOL", type("Pool", (), {"submit": lambda self, *args: queued.append(args)})())
    request = handler(f"/api/jobs/{JOB}/translations")
    request.do_POST()
    assert request.responses[0][0] == 202 and server.read_job(JOB)["translating"]["status"] == "queued"
    function, *args = queued[0]
    function(*args)
    job = server.read_job(JOB)
    first, second = job["result"]["events"]
    assert job["translating"]["status"] == "completed" and job["translating"]["total"] == 1  # the dismissed one is not translated
    assert near_miss.translation_state(first) == "current" and first["translation_zh"]["method"] == "local-qwen-translation"
    assert "translation_zh" not in second
    entries = record_chain.entries(job["result"])
    assert entries[-1]["action"] == "translation-drafted" and entries[-1]["prompt_version"] == "zh-form-v1"
    assert record_chain.verify(server.export_record(job["result"]))["ok"]
    request = handler(f"/api/jobs/{JOB}/export?format=form&lang=zh", "GET")
    request.do_GET()
    assert ('Content-Disposition', f'attachment; filename="TraceBrief-{JOB}.form-zh.html"') in request.sent
    assert "第 3 秒，人員在堆高機旁。" in request.wfile.getvalue().decode("utf-8")
    request = handler(f"/api/jobs/{JOB}/export?format=form&lang=fr", "GET")
    request.do_GET()
    assert request.responses[0][0] == 400


def test_a_worker_that_does_not_answer_stores_nothing_so_the_brief_can_be_drafted_again(tmp_path, monkeypatch, llm):
    monkeypatch.setattr(server, "RUNTIME", tmp_path / "runtime")
    server.write_json(server.job_path(JOB), {"id": JOB, "status": "completed", "result": make_result()})

    def unavailable(sentences, root, directory, name):
        raise workers.WorkerUnavailable("The resident draft worker did not start")
    monkeypatch.setattr(cpu_pipeline, "translate", unavailable)
    server.translate_pending(JOB)
    job = server.read_job(JOB)
    assert job["translating"]["status"] == "failed" and "did not start" in job["translating"]["error"]
    assert near_miss.translation_state(job["result"]["events"][0]) == "missing" and len(record_chain.entries(job["result"])) == 1


def test_a_translation_that_falls_back_to_english_can_be_retried(tmp_path, monkeypatch, llm):
    monkeypatch.setattr(server, "RUNTIME", tmp_path / "runtime")
    english = "At 3s the forklift stops."
    event = make_event(summary=english)
    server.write_json(server.job_path(JOB), {"id": JOB, "status": "completed", "result": make_result([event])})
    replies = iter(["第 4 秒，堆高機停下。", "第 3 秒，堆高機停下。"])

    def translate(sentences, root, directory, name):
        assert sentences == [english]
        return {"raw_text": json.dumps({"sentences": [next(replies)]})}

    monkeypatch.setattr(cpu_pipeline, "translate", translate)
    server.translate_pending(JOB)
    job = server.present_job(server.read_job(JOB))
    event, = job["result"]["events"]
    assert event["translation_zh"]["method"] == "english-original"
    assert event["translation_state"] == "fallback"
    form = near_miss.form_html(job["result"], "zh")
    assert english in form and "英文原文（未翻譯）" in form and "第 4 秒，堆高機停下。" not in form

    server.translate_pending(JOB)
    job = server.present_job(server.read_job(JOB))
    event, = job["result"]["events"]
    assert event["translation_state"] == "current"
    assert "第 3 秒，堆高機停下。" in near_miss.form_html(job["result"], "zh")
    assert record_chain.verify(job["result"])["ok"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_the_form_shows_english_fallback_and_offers_a_retry():
    script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    functions = [re.search(rf"^function {name}\(.*?^\}}", script, re.S | re.M).group(0) for name in ("plural", "formStatus")]
    program = "\n".join(functions) + """
const elements = { 'prepare-form': {}, 'form-status': {} };
const $ = (id) => elements[id];
const state = { result: { events: [{ status: 'reviewed', translation_state: 'fallback' }] },
  formLang: 'zh', formModel: true, translating: false };
formStatus();
process.stdout.write(JSON.stringify(elements));
"""
    elements = json.loads(subprocess.run(["node", "-e", program], capture_output=True, encoding="utf-8", check=True).stdout)
    assert elements["prepare-form"]["hidden"] is False and elements["prepare-form"]["disabled"] is False
    assert "fell back to English" in elements["form-status"]["textContent"]


def test_a_mixed_chinese_draft_keeps_the_accepted_sentence_and_reports_english(tmp_path):
    english = "At 3s the person steps back."
    rejected = "At 4s the forklift stops."
    chinese = "第 3 秒，人員後退。"
    event = make_event(summary=f"{english} {rejected}", observations=[])
    event["translation_zh"] = near_miss.translate(event, ROOT, tmp_path, run=lambda *args: {
        "raw_text": json.dumps({"sentences": [chinese, "第 5 秒，堆高機停下。"]}),
    })
    shown = server.present(make_result([event]))
    assert shown["events"][0]["translation_state"] == "partial"
    form = near_miss.form_html(shown, "zh")
    assert chinese in form and "模型草稿，待主管確認" in form
    assert rejected in form and "英文原文（未翻譯）" in form and "第 5 秒，堆高機停下。" not in form

    run_script("""
state.formLang = 'zh';
state.formModel = true;
state.result = {events: [EVENT]};
formStatus();
assert.match($('form-status').textContent, /Some sentences print in English/);
assert.equal($('prepare-form').hidden, true);
state.result.events.push({status: 'draft', translation_state: 'missing'});
formStatus();
assert.match($('form-status').textContent, /Some sentences print in English/);
assert.match($('form-status').textContent, /1 brief.*need a Chinese draft/);
assert.equal($('prepare-form').hidden, false);
""", setup=f"const EVENT = {json.dumps(shown['events'][0])};")


def test_without_a_model_the_translation_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "RUNTIME", tmp_path / "runtime")
    monkeypatch.delenv("TRACEBRIEF_LLM_MODEL", raising=False)
    server.write_json(server.job_path(JOB), {"id": JOB, "status": "completed", "result": make_result()})
    server.translate_pending(JOB)
    job = server.read_job(JOB)
    assert job["translating"]["status"] == "unavailable" and "translation_zh" not in job["result"]["events"][0]


def test_a_long_unbroken_note_wraps_inside_the_page(monkeypatch):
    monkeypatch.delenv("TRACEBRIEF_LLM_MODEL", raising=False)
    note = "https://nvr.example/camera2/" + "x" * 400  # a pasted link or ID with no space to break at
    form = near_miss.form_html(server.present(make_result([make_event(notes=note)])), "en")
    assert note in form
    assert ".form th,.form td{" in form and "overflow-wrap:anywhere" in form.split(".form th,.form td{", 1)[1].split("}", 1)[0]
