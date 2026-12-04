"""The near-miss report form (繁體中文虛驚事件通報單, or the same form in English) of a review record.

One print-ready A4 page per candidate that was not dismissed, laid out like the near-miss
(虛驚事件／未遂事件) report a Taiwanese site files: date and time, location and camera, work type,
the people involved (not named), what happened, possible causes and corrective actions (left blank
for the supervisor), the evidence frames, the video and record hashes and the sign-off. It is an
internal report format, not a statutory form; the only regulations it names are the two in
docs/SOURCES.md (S26, S27), as background.

The "Supervisor note" (主管備註) row prints the candidate's supervisor note as the supervisor saved it: a spoken
note transcribed on the UGen300 and checked by the supervisor, or typed text, with a line saying which, the model,
the language and whether the transcript was edited (voice_note). It is printed in the language it was spoken in.

A candidate from a camera with a floor calibration (site file, cameras.<id>.ground) also gets an
"estimated distance" row: the approximate floor distance and the forklift's motion (ground.py),
marked as an estimate from the camera image. Without a calibration the row is
left out; no distance is ever printed without one.

"What happened" is the brief's overview, sentence by sentence, each with its evidence links. In the
Chinese form the sentences the record supplies (the detector timeline, the observations) have fixed
translations; the others are translated by the local Qwen2.5-1.5B (translate_prompt, zh-form-v1) and
marked 模型草稿，待主管確認. A sentence without a checked translation, or every sentence when the
language model is not configured, is printed in English with a note.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import html
import os
from pathlib import Path
import re
import time

from . import evidence, record_chain, translate_prompt, voice_note
from .generation import timeline

LANGUAGES = ("zh", "en")
# Chinese labels of the dismiss reason codes (server.DISMISS_REASONS has the English ones).
DISMISS_ZH = {"shelf-rack": "貨架／料架，非堆高機", "other-vehicle": "托板車或其他車輛", "parked-no-person": "停放的堆高機，附近無人",
              "operator-on-board": "人員為車上操作員", "duplicate": "與其他候選重複", "camera-artefact": "攝影機畫面異常",
              "other": "其他（見審查備註）"}
STATUS = {"zh": {"draft": "草稿，尚未審查", "reviewed": "已審查", "approved": "已審查", "dismissed": "已駁回"},
          "en": {"draft": "Draft, not yet reviewed", "reviewed": "Reviewed", "approved": "Reviewed", "dismissed": "Dismissed"}}
VERDICT = {"zh": {"confirmed": "看到人員與堆高機", "check-suggested": "未同時看到人員與堆高機，請確認是否為誤報"},
           "en": {"confirmed": "Person and forklift seen", "check-suggested": "Did not see both; check for a false candidate"}}
TEXT = {
    "zh": {"title": "虛驚事件通報單（堆高機）", "form": "表單編號", "when": "發生日期時間", "where": "地點／攝影機",
           "work": "作業類別", "work_value": "堆高機作業", "people": "涉及人員（不記名）",
           "people_value": "□ 堆高機操作人員　□ 行人／作業人員　□ 其他：＿＿＿＿＿　（依影像勾選，不填姓名）",
           "what": "事件經過", "draft_note": "模型草稿，待主管確認", "fixed_note": "固定譯文（偵測紀錄）",
           "english_note": "英文原文（未翻譯）", "look": "視覺檢查（模型註記）", "links": "證據連結檢查",
           "causes": "可能原因", "actions": "改善建議", "fill": "（由主管填寫）", "frames": "證據影格",
           "hashes": "影片雜湊與紀錄雜湊", "video": "影片 SHA-256", "record": "紀錄雜湊（雜湊鏈最新一筆）",
           "status": "審查狀態", "notes": "審查備註", "sign": "簽名", "reviewer": "審查人", "supervisor": "主管確認",
           "name": "姓名", "date": "日期", "signature": "簽名", "none": "此紀錄沒有待通報的候選事件；這不代表影片中沒有風險。",
           "dismissed": "已駁回、不列為虛驚事件的候選", "boundary": "影像中的接近不代表實際距離、接觸、過失或安全違規；以上內容須由主管核對原始影片後確認。",
           "basis": "背景參考（非法律意見）", "produced": "TraceBrief 於本機產生", "entries": "筆", "unknown_time": "錄影時間未記錄",
           "into": "影片第", "created": "紀錄建立", "unavailable": "未執行", "ground": "估計距離（影像推算）",
           "voice": "主管備註"},
    "en": {"title": "Near-miss report (forklift)", "form": "Form ID", "when": "Date and time", "where": "Location / camera",
           "work": "Work type", "work_value": "Forklift operation", "people": "People involved (not named)",
           "people_value": "□ Forklift operator   □ Pedestrian / worker   □ Other: ________   (tick from the footage; no names)",
           "what": "What happened", "draft_note": "Model draft, to be confirmed by the supervisor", "fixed_note": "Detector record",
           "english_note": "", "look": "Visual check (model note)", "links": "Evidence links", "causes": "Possible causes",
           "actions": "Corrective actions", "fill": "(for the supervisor)", "frames": "Evidence frames", "hashes": "Video and record hashes",
           "video": "Video SHA-256", "record": "Record hash (last hash-chain entry)", "status": "Review status", "notes": "Reviewer notes",
           "sign": "Sign-off", "reviewer": "Reviewer", "supervisor": "Supervisor", "name": "Name", "date": "Date", "signature": "Signature",
           "none": "This record has no candidate to report. This does not establish that the footage is free of risk.",
           "dismissed": "Candidates dismissed, not reported as near misses", "boundary": "Image proximity does not establish physical distance, "
           "contact, fault or a safety violation; the supervisor confirms this report against the original footage.",
           "basis": "Background (not legal advice)", "produced": "Produced locally by TraceBrief", "entries": "entries",
           "unknown_time": "Recording time not recorded", "into": "into the recording", "created": "Record created", "unavailable": "Not run",
           "ground": "Estimated distance (from the image)", "voice": "Supervisor note"},
}
# The two references in docs/SOURCES.md (S26, S27); nothing else is cited.
REFERENCES = {
    "zh": ("職業安全衛生管理辦法第 12-1 條（民國 115 年 6 月 29 日修正）：職業安全衛生管理計畫應包括「職業災害、虛驚事故、影響身心健康事件之調查處理及統計分析」。"
           "OSHA 29 CFR 1910.178(l)(4)：堆高機操作人員發生事故或虛驚事故後，應接受再訓練。本表為內部通報格式，非法定表單，亦不代表符合任何法規。"),
    "en": ("Taiwan's Occupational Safety and Health Management Regulations, Article 12-1 (amended 2026-06-29): the safety and health "
           "management plan includes the investigation and statistical analysis of occupational accidents and near misses. OSHA 29 CFR "
           "1910.178(l)(4): refresher training after a powered industrial truck operator is involved in an accident or a near-miss "
           "incident. This is an internal report format, not a statutory form, and does not establish compliance with any regulation."),
}
CLOSE = "Predicted person and forklift boxes are close but do not overlap in the image."
OVERLAP = "Predicted person and forklift boxes overlap in the image."
# The fixed sentences of server.normalize_vision, in Chinese.
FIXED = {
    CLOSE: "影像中預測的人員框與堆高機框接近，但未重疊。",
    OVERLAP: "影像中預測的人員框與堆高機框重疊。",
    "A person and a forklift were detected in the configured candidate region.": "在設定的候選區域內偵測到人員與堆高機。",
    "The detector reported a person and a forklift in an image-space proximity candidate.": "偵測器在影像中標出人員與堆高機相互接近的候選畫面。",
    "This candidate was selected by the configured image-space rule; physical distance and contact have not been established.":
        "此候選依設定的影像規則選出；實際距離與是否接觸尚未確認。",
}


def seconds_zh(times: list[str]) -> str:
    labels = [f"第 {t} 秒" for t in times]
    return labels[0] if len(labels) == 1 else "、".join(labels[:-1]) + "與" + labels[-1]


def timeline_zh(event: dict) -> str:
    """generation.timeline in Chinese: the same times, the same order."""
    close, overlap = [], []
    for o in event.get("observations", []):
        (overlap if "boxes overlap" in o["text"] else close).append(f"{o['time']:g}")
    parts = ([f"在{seconds_zh(close)}接近"] if close else []) + ([f"在{seconds_zh(overlap)}重疊"] if overlap else [])
    return f"偵測紀錄：預測的人員框與堆高機框{'，'.join(parts)}。" if parts else ""


def fixed_zh(sentence: str, event: dict) -> str | None:
    """The fixed Chinese of a sentence the record supplies, or None for a sentence the model must translate."""
    text = evidence.normalized(sentence)
    if text and text == evidence.normalized(timeline(event)):
        return timeline_zh(event)
    match = re.fullmatch(r"At (\d+(?:\.\d+)?)s: (.+)", text)
    body, prefix = (match.group(2), f"第 {match.group(1)} 秒：") if match else (text, "")
    if body in FIXED and any(text == evidence.normalized(o.get("text", "")) for o in event.get("observations", [])):
        return prefix + FIXED[body]
    return None


def source_sha256(event: dict) -> str:
    """What a stored translation was made from: the overview as it was."""
    return hashlib.sha256(evidence.normalized(event.get("summary", "")).encode("utf-8")).hexdigest()


def translation_state(event: dict) -> str:
    """The draft state: current, partial, stale, missing, fallback to English, or covered by fixed translations."""
    if not model_sentences(event):
        return "not-needed"
    stored = event.get("translation_zh")
    if not stored:
        return "missing"
    same = stored.get("source_sha256") == source_sha256(event) and stored.get("prompt_version") == translate_prompt.PROMPT_VERSION
    if not same:
        return "stale"
    if stored.get("method") == "english-original":
        return "fallback"
    if {bool(row.get("zh")) for row in stored.get("sentences", [])} == {True, False}:
        return "partial"
    return "current"


def model_sentences(event: dict) -> list[str]:
    return [s for s in evidence.split(event.get("summary", ""), event) if fixed_zh(s, event) is None]


def model_configured() -> bool:
    model = os.environ.get("TRACEBRIEF_LLM_MODEL")
    return bool(model and Path(model).is_file())


def translate(event: dict, root: Path, directory: Path, run=None) -> dict:
    """The zh-form-v1 translation of a brief's model-translated sentences, each checked; the record to store on the event.

    A sentence goes to the model without its citations ([obs-2]), which are added back to the checked
    Chinese. run(sentences, root, directory, name) returns the worker's output record
    (cpu_pipeline.translate by default).
    """
    if run is None:
        from .cpu_pipeline import translate as run
    started = time.monotonic()
    sentences = model_sentences(event)
    plain = [evidence.without_citations(s) for s in sentences]
    record = {"prompt_version": translate_prompt.PROMPT_VERSION, "source_sha256": source_sha256(event), "sentences": [],
              "model_file": None, "model_sha256": None, "prompt_sha256": None, "raw_text": None, "errors": []}
    try:
        output = run(plain, root, directory, event["id"])
        record.update({k: output.get(k) for k in ("model_file", "model_sha256", "prompt_sha256", "raw_text", "runtime")})
        translated = translate_prompt.parse(output["raw_text"], len(plain))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        record["errors"].append(f"Local translation unavailable: {exc}")
        translated = [None] * len(plain)
    except Exception as exc:  # a stuck worker (subprocess.TimeoutExpired) or a crash: the English stays
        record["errors"].append(f"Local translation unavailable: {type(exc).__name__}: {exc}")
        translated = [None] * len(plain)
    for english, sent, chinese in zip(sentences, plain, translated):
        errors = translate_prompt.check(sent, chinese) if chinese is not None else ["Not translated."]
        citations = " ".join(evidence.CITATION.findall(english))
        accepted = f"{chinese} {citations}".strip() if not errors else None
        record["sentences"].append({"en": english, "zh": accepted, "model_text": chinese, "errors": errors})
    record["method"] = "local-qwen-translation" if any(s["zh"] for s in record["sentences"]) else "english-original"
    record["seconds"] = round(time.monotonic() - started, 3)
    return record


# The form

def esc(text) -> str:
    return html.escape(str(text))


def observed_span(event: dict) -> tuple:
    """The observed offsets in the recording, with a fallback for records without observation times."""
    times = [o["time"] for o in event.get("observations", []) if o.get("time") is not None]
    return (min(times), max(times)) if times else (event.get("start"), event.get("end"))


def when(event: dict, result: dict, lang: str) -> str:
    """The site's wall-clock time of an overnight-scan candidate; otherwise its place in the recording and the record's creation."""
    t = TEXT[lang]
    first, last = observed_span(event)
    offsets = f"{clock(first)}–{clock(last)}"
    into = f"{t['into']} {offsets}" if lang == "zh" else f"{offsets} {t['into']}"
    scan = result.get("scan") or {}
    wall = (event.get("wall_clock") or {}).get("start")
    if scan.get("start") and first is not None:
        wall = (datetime.fromisoformat(scan["start"]) + timedelta(seconds=first)).isoformat()
    if wall:
        shown = stamp(datetime.fromisoformat(wall))
        source = scan.get("start_source", "").replace("_", " ")
        return f"{esc(shown)}<br><small>{esc(into)}{' · ' + esc(source) if source else ''}</small>"
    created = str(result.get("generated_at", ""))
    try:
        created = stamp(datetime.fromisoformat(created))
    except ValueError:
        pass
    separator = "；" if lang == "zh" else "; "
    return f"{esc(t['unknown_time'])}{separator}{esc(into)}<br><small>{esc(t['created'])}: {esc(created)}</small>"


def stamp(moment: datetime) -> str:
    """A date and time with its UTC offset, never a zone abbreviation such as CST, which reads differently by country."""
    zone = moment.strftime("%z")
    offset = "" if not zone else " UTC" if zone == "+0000" else f" (UTC{zone[:3]}:{zone[3:]})"
    return moment.strftime("%Y-%m-%d %H:%M:%S") + offset


def clock(seconds) -> str:
    s = max(0, float(seconds or 0))
    return f"{int(s // 60):02d}:{int(s % 60):02d}"


def where(result: dict) -> str:
    scan = result.get("scan")
    if scan:
        return esc(" · ".join(x for x in (scan.get("site_name"), scan.get("camera_name"), scan.get("zone")) if x))
    return f"{esc(result.get('title', ''))}<br><small>{esc(result.get('source_label', ''))}</small>"


def link_labels(row: dict, event: dict, lang: str) -> str:
    """A sentence's evidence links, each to its frame on the form, or the mark of a sentence without one."""
    if not row["supported"]:
        accepted = ("（審查人已接受）" if lang == "zh" else " (accepted by the reviewer)") if row.get("accepted") else ""
        return f"<span class='gap'>{'無證據連結' if lang == 'zh' else 'no evidence link'}{accepted}</span>"
    times = {o["id"]: o["time"] for o in event.get("observations", [])}
    anchors = []
    for link in row["links"]:
        if link == "visual-check":
            target, label = f"{event['id']}-look", "視覺檢查" if lang == "zh" else "visual check"
        elif link in times:
            target, label = link, f"第 {times[link]:g} 秒" if lang == "zh" else f"{times[link]:g}s"
        else:
            continue
        anchors.append(f"<a href='#{esc(target)}'>{esc(label)}</a>")
    return f"<span class='refs'>〔{'、'.join(anchors)}〕</span>" if lang == "zh" else f"<span class='refs'>[{', '.join(anchors)}]</span>"


def narrative(event: dict, lang: str) -> str:
    """"What happened": each sentence of the overview, its translation's provenance and its evidence links."""
    t = TEXT[lang]
    coverage = event.get("evidence_coverage") or evidence.coverage(event)
    stored = event.get("translation_zh") if translation_state(event) in ("current", "partial") else None
    translated = {s["en"]: s["zh"] for s in (stored or {}).get("sentences", []) if s.get("zh")}
    items, kinds = [], set()
    for row in coverage["sentences"]:
        fixed = fixed_zh(row["text"], event) if lang == "zh" else None
        if lang == "en":
            text, kind = row["text"], "en"
        elif fixed:
            text, kind = fixed, "fixed"
        elif row["text"] in translated:
            text, kind = translated[row["text"]], "model"
        else:
            text, kind = row["text"], "english"
        kinds.add(kind)
        mark = {"fixed": f"<span class='mark fixed'>{esc(t['fixed_note'])}</span>", "model": f"<span class='mark model'>{esc(t['draft_note'])}</span>",
                "english": f"<span class='mark english'>{esc(t['english_note'])}</span>"}.get(kind, "")
        original = f"<br><small class='en'>{esc(row['text'])}</small>" if kind in ("fixed", "model") else ""
        items.append(f"<li class='{'' if row['supported'] else 'unlinked'}'>{esc(text)} {link_labels(row, event, lang)} {mark}{original}</li>")
    if not items:
        return f"<p class='blank'>{esc(t['fill'])}</p>"
    notes = []
    if lang == "zh" and "english" in kinds:
        notes.append("部分句子未經本機模型翻譯，或譯文未通過檢查（數字、簡體字、未譯的英文、原文未述及的後果），以英文原文呈現，請主管確認。"
                     if model_configured() else "本機語言模型未設定，模型撰寫的句子以英文原文呈現，請主管確認。")
    model_written = event.get("generation_method") in ("local-qwen-draft", "ugen300-qwen2-vl-draft", "ugen300-qwen2.5-draft")
    if lang == "zh" and (model_written or "model" in kinds):
        notes.insert(0, "事件經過由本機模型草擬" + ("並翻譯" if "model" in kinds else "") + "，屬模型草稿，待主管核對影像後確認。")
    if lang == "en" and model_written:
        notes.insert(0, "The overview was drafted by a local model: a model draft, to be confirmed by the supervisor against the footage.")
    banner = f"<p class='banner'>{esc(t['draft_note'])}</p>" if model_written or "model" in kinds else ""
    return banner + f"<ol class='what'>{''.join(items)}</ol>" + "".join(f"<p class='note'>{esc(n)}</p>" for n in notes)


GROUND_NOTE = {
    "zh": "由攝影機影像與此攝影機的地面校正估算，只用於排序，不是實際量測；合成資料測試中，腳部可見時的典型誤差約 ±0.3 公尺，腳部被遮擋或離校正區域較遠時可達 1–2 公尺。",
    "en": "Estimated from the camera image with this camera's floor calibration: a ranking hint, not a measurement. On synthetic "
          "tests the typical error was about ±0.3 m with the feet visible, and 1–2 m with hidden feet or far from the calibrated area.",
}


def ground_parts(ranking: dict, lang: str) -> list[str]:
    """The approximate distance and motion of a candidate from a floor-calibrated camera; [] otherwise."""
    if not isinstance(ranking, dict) or "distance_m" not in ranking:
        return []
    zh = lang == "zh"
    distance, closing, moving = (ranking.get(k) for k in ("distance_m", "closing_mps", "forklift_moving"))
    if distance is None:
        parts = ["未能估算（地面接觸點不在畫面內）" if zh else "not estimated (the floor contact is not in view)"]
    else:
        uncertain = ranking.get("distance_uncertain")
        parts = [f"約 {distance:.1f} 公尺" + ("（腳部可能被遮擋，不確定）" if uncertain else "") if zh else
                 f"approx. {distance:.1f} m" + (" (uncertain: the feet may be hidden)" if uncertain else "")]
    if closing is not None and closing >= 0.05:
        parts.append(f"堆高機朝向人員的速度約 {closing:.1f} 公尺／秒" if zh else f"Forklift speed toward person approx. {closing:.1f} m/s")
    elif closing is not None and closing <= -0.05:
        parts.append("堆高機正在遠離" if zh else "forklift moving away")
    if moving is not None:
        parts.append(("堆高機移動中" if moving else "堆高機停放") if zh else ("forklift moving" if moving else "forklift parked"))
    return parts


def ground_row(event: dict, lang: str) -> str | None:
    parts = ground_parts(event.get("ranking"), lang)
    if not parts:
        return None
    return f"{esc(('、' if lang == 'zh' else ' · ').join(parts))}<br><small>{esc(GROUND_NOTE[lang])}</small>"


def look_row(event: dict, lang: str) -> str:
    check = event.get("visual_check") or {}
    if check.get("status") not in ("confirmed", "check-suggested"):
        return esc(TEXT[lang]["unavailable"])
    verdict = VERDICT[lang][check["status"]]
    seconds = f"第 {check['time']:g} 秒" if lang == "zh" else f"{check['time']:g}s"
    original = "（英文原文，模型註記）" if lang == "zh" else ""
    return f"{esc(seconds)} · {esc(verdict)}<br>{esc(check.get('description', ''))} <small>{esc(original)}</small>"


def voice_row(event: dict, lang: str) -> str:
    """The supervisor's note as saved (a transcript the supervisor checked, or typed text) and where it came from."""
    note = event.get("supervisor_note") or {}
    if not note.get("text"):
        return "—"
    return f"<div class='note-text'>{esc(note['text'])}</div><small>{esc(voice_note.provenance(note, lang))}</small>"


def links_row(event: dict, lang: str) -> str:
    coverage = event.get("evidence_coverage") or evidence.coverage(event)
    total, supported = coverage["total"], coverage["supported"]
    if lang == "zh":
        text = {"linked": f"{supported}／{total} 句皆有證據連結", "empty": "尚無事件經過",
                "accepted": f"{supported}／{total} 句有證據連結；{total - supported} 句由審查人確認後接受",
                "needs-review": f"需要審查：{total - supported} 句沒有證據連結"}[coverage["state"]]
    else:
        text = {"linked": f"{supported} of {total} sentences linked to evidence", "empty": "No overview yet",
                "accepted": f"{supported} of {total} linked; {total - supported} accepted as written by the reviewer",
                "needs-review": f"Needs review: {total - supported} sentence{'s' if total - supported != 1 else ''} without an evidence link"}[coverage["state"]]
    return f"<span class='badge {esc(coverage['state'])}'>{esc(text)}</span>"


def frames(event: dict, lang: str, frame) -> str:
    figures = []
    for o in event.get("observations", [])[:3]:
        caption = f"第 {o['time']:g} 秒 · {o['id']}" if lang == "zh" else f"{o['time']:g}s · {o['id']}"
        figures.append(f"<div id='{esc(o['id'])}'>{frame(o.get('frame_url'), caption, caption)}</div>")
    check = event.get("visual_check") or {}
    if check.get("crop_url") and check.get("status") in ("confirmed", "check-suggested"):
        caption = (f"第 {check['time']:g} 秒 · 視覺檢查裁切圖" if lang == "zh" else f"{check['time']:g}s · visual-check crop")
        figures.append(f"<div id='{esc(event['id'])}-look'>{frame(check['crop_url'], caption, caption)}</div>")
    return f"<div class='frames'>{''.join(figures)}</div>" if figures else ""


def sign_table(lang: str) -> str:
    t = TEXT[lang]
    colon = "：" if lang == "zh" else ":"
    row = lambda who: (f"<tr><th>{esc(who)}</th><td>{esc(t['name'])}{colon}</td><td>{esc(t['date'])}{colon}</td>"
                       f"<td>{esc(t['signature'])}{colon}</td></tr>")
    return f"<table class='sign'>{row(t['reviewer'])}{row(t['supervisor'])}</table>"


def page(event: dict, result: dict, lang: str, frame, created: str) -> str:
    t = TEXT[lang]
    job = result.get("id", "")
    entries = len(record_chain.entries(result))
    head = record_chain.head(result) or "—"
    notes = event.get("notes", "").strip() or "—"
    rows = [
        (t["when"], when(event, result, lang)), (t["where"], where(result)), (t["work"], esc(t["work_value"])),
        (t["people"], esc(t["people_value"])), (t["what"], narrative(event, lang)), (t["look"], look_row(event, lang)),
        (t["links"], links_row(event, lang)), (t["voice"], voice_row(event, lang)),
        (t["causes"], f"<div class='blank'>{esc(t['fill'])}</div>"),
        (t["actions"], f"<div class='blank'>{esc(t['fill'])}</div>"), (t["frames"], frames(event, lang, frame) or "—"),
        (t["status"], f"{esc(STATUS[lang].get(event.get('status'), event.get('status')))}<br><small>{esc(t['notes'])}: {esc(notes)}</small>"),
        (t["hashes"], f"{esc(t['video'])}<br><code>{esc(result.get('source_sha256', '—'))}</code><br>{esc(t['record'])}"
                      f"（{entries} {esc(t['entries'])}）<br><code>{esc(head)}</code>" if lang == "zh" else
                      f"{esc(t['video'])}<br><code>{esc(result.get('source_sha256', '—'))}</code><br>{esc(t['record'])} "
                      f"({entries} {esc(t['entries'])})<br><code>{esc(head)}</code>"),
        (t["sign"], sign_table(lang)),
    ]
    estimate = ground_row(event, lang)
    if estimate:  # only with the camera's floor calibration
        rows.insert(2, (t["ground"], estimate))
    table = "".join(f"<tr><th>{esc(label)}</th><td>{value}</td></tr>" for label, value in rows)
    return (f"<section class='page'><header><p class='label'>TraceBrief</p><h1>{esc(t['title'])}</h1>"
            f"<p class='meta'>{esc(t['form'])}: TB-{esc(job[:8])}-{esc(event['id'])} · {esc(t['produced'])} {esc(created)}</p></header>"
            f"<table class='form'>{table}</table><p class='boundary'>{esc(t['boundary'])}</p>"
            f"<p class='basis'><strong>{esc(t['basis'])}</strong>: {esc(REFERENCES[lang])}</p></section>")


STYLE = ("@page{size:A4;margin:14mm}body{font:12px/1.55 'Noto Sans TC','Microsoft JhengHei','PingFang TC','WenQuanYi Zen Hei',Arial,sans-serif;"
         "color:#20313a;max-width:820px;margin:24px auto;padding:0 16px}h1{font-size:22px;margin:2px 0 4px}.label{text-transform:uppercase;"
         "font-size:10px;letter-spacing:1px;color:#146b62;margin:0}.meta,small{color:#65747a;font-size:10px}.page{padding-bottom:18px}"
         ".page+.page{break-before:page;border-top:1px solid #cbd5d8;padding-top:18px}table{border-collapse:collapse;width:100%}"
         ".form th,.form td{border:1px solid #9fb0b3;padding:6px 8px;vertical-align:top;text-align:left;overflow-wrap:anywhere}.form th{width:150px;"
         "background:#f1f5f4;font-weight:600}.blank{min-height:54px;color:#93a091}.what{margin:4px 0;padding-left:18px}"
         ".what li{margin-bottom:4px}.what li.unlinked{color:#8a6339}.refs a{color:#146b62;text-decoration:none}.gap{color:#a13d30;"
         "font-size:10px}.mark{display:inline-block;font-size:9px;border:1px solid #d6e5d9;border-radius:3px;padding:0 4px;"
         "color:#146b62;background:#eaf2ed}.mark.model,.mark.english{color:#8a6339;border-color:#e7d8bf;background:#fff8ed}"
         ".note-text{white-space:pre-wrap}.mark:empty{display:none}.banner{font-weight:700;color:#8a6339;margin:0 0 4px}.note{font-size:10px;color:#8a6339;margin:4px 0 0}"
         ".badge{font-weight:600;color:#146b62}.badge.needs-review{color:#a13d30}.badge.accepted{color:#8a6339}"
         ".frames{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}.frames figure{margin:0}.frames img{width:100%;"
         "border:1px solid #cbd5d8}figcaption{font-size:9px;color:#65747a}code{font-size:9px;word-break:break-all}"
         ".sign th,.sign td{border:1px solid #9fb0b3;padding:14px 8px;text-align:left;width:25%}.boundary,.basis{font-size:10px;"
         "color:#65747a;margin:8px 0 0}.en{color:#7d8b8f}footer{font-size:10px;color:#65747a;margin-top:16px}"
         "@media print{body{margin:0;max-width:none;padding:0;font-size:10.5px}.form th,.form td{padding:4px 6px}.blank{min-height:44px}"
         ".sign th,.sign td{padding:10px 6px}h1{font-size:19px}}")


def form_html(result: dict, lang: str = "zh", frame=None) -> str:
    """The form of every candidate that was not dismissed, then the list of dismissed ones; frame(url, alt, caption) embeds an image."""
    if lang not in LANGUAGES:
        raise ValueError("The form language must be zh or en")
    t = TEXT[lang]
    frame = frame or (lambda url, alt, caption: "")
    events = result.get("events", [])
    reported = [e for e in events if e.get("status") != "dismissed"]
    dismissed = [e for e in events if e.get("status") == "dismissed"]
    created = stamp(datetime.now().astimezone().replace(microsecond=0))
    pages = "".join(page(e, result, lang, frame, created) for e in reported) or \
        f"<section class='page'><h1>{esc(t['title'])}</h1><p>{esc(t['none'])}</p><p class='meta'>{esc(t['produced'])} {esc(created)}</p></section>"
    colon = "：" if lang == "zh" else ": "
    footer = ""
    if dismissed:
        label = lambda e: (DISMISS_ZH if lang == "zh" else {}).get((e.get("dismiss_reason") or {}).get("code"),
                                                                    (e.get("dismiss_reason") or {}).get("label", "—"))
        # The explanation recorded with the dismissal ("other" requires one), as the reviewer wrote it.
        text = lambda e: (e.get("dismiss_reason") or {}).get("text")
        explained = lambda e: f"{colon}{text(e).strip()}" if isinstance(text(e), str) and text(e).strip() else ""
        listed = "".join(f"<li>{esc(e['id'])} · {'–'.join(map(clock, observed_span(e)))} · {esc(label(e) + explained(e))}</li>"
                         for e in dismissed)
        footer += f"<strong>{esc(t['dismissed'])}</strong><ul>{listed}</ul>"
    # The record's hashes once for the whole document, also when no candidate page carries them.
    entries = len(record_chain.entries(result))
    counted = f"（{entries} {t['entries']}）" if lang == "zh" else f" ({entries} {t['entries']})"
    footer += (f"<p><strong>{esc(t['hashes'])}</strong><br>{esc(t['video'])}{colon}<code>{esc(result.get('source_sha256', '—'))}</code>"
               f"<br>{esc(t['record'] + counted)}{colon}<code>{esc(record_chain.head(result) or '—')}</code></p>")
    pages += f"<footer>{footer}</footer>"
    return (f"<!doctype html><html lang='{'zh-Hant-TW' if lang == 'zh' else 'en'}'><meta charset='utf-8'>"
            f"<title>{esc(t['title'])} — {esc(result.get('title', ''))}</title><style>{STYLE}</style>{pages}</html>")

