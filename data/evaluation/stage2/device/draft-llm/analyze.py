"""The LLM HEF's device drafts against the VLM-text drafts and the CPU drafts, and PREREG.json's rules applied.

Run from the repository root (standard library and TraceBrief only):

    PYTHONPATH=src python data/evaluation/stage2/device/draft-llm/analyze.py

Reads the runs in this folder (llm_drafts*.json, from draft_llm_device.py) and, from ../look-agreement, the 20 candidates,
the VLM-text drafts after the early-stop fix (device_drafts_fixed.json) and the CPU drafts (cpu_drafts.json). Each draft
is assessed by ../look-agreement/analyze.py (assess, totals), so every count means what it meant there. Writes
comparison.json.
"""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import re
import statistics

HERE = Path(__file__).resolve().parent
LOOK = HERE.parent / "look-agreement"
spec = importlib.util.spec_from_file_location("look_analyze", LOOK / "analyze.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.MODEL_METHODS = base.MODEL_METHODS | {"ugen300-qwen2.5-draft"}

# name: (file, folder); the LLM runs are this study's, the other two the look-agreement study's.
RUNS = {"llm": ("llm_drafts.json", HERE), "llm_device1_selection": ("llm_drafts_device1_selection.json", HERE),
        "llm_device2_selection": ("llm_drafts_device2_selection.json", HERE),
        "llm_device1_held_out": ("llm_drafts_device1_held_out.json", HERE),
        "llm_device2_held_out": ("llm_drafts_device2_held_out.json", HERE),
        "llm_switch": ("llm_switch.json", HERE),
        "vlm_text": ("device_drafts_fixed.json", LOOK), "cpu": ("cpu_drafts.json", LOOK)}
PROBES = ("swapback_no_draft.json", "swapback_no_detector.json", "swapback_settle10.json", "swapback_no_llm.json")
SUBJECT = re.compile(r"\b(person|people|worker|operator|pedestrian|man|woman|forklift|truck)s?\b", re.I)
DEMO_NIGHT_DRAFTS = 9


def titles(entries):
    """Raw-reply titles: those naming neither a person nor a forklift, and the most repeated one."""
    raw = [e["raw_title"] for e in entries if e.get("raw_title") is not None]
    common = Counter(raw).most_common(1)
    return {"readable": len(raw), "no_person_or_forklift": sum(not SUBJECT.search(t) for t in raw),
            "most_repeated": {"title": common[0][0], "count": common[0][1]} if common else None,
            "distinct": len(set(raw))}


def questions(text, draft):
    """The review questions under whatever key the reply used (the source checks read only "review_questions")."""
    keys = sorted(set(re.findall(r'"(review_questions|reviewQuestions|evidenceIds)"\s*:', text)))
    found = []
    if draft:
        for key in ("review_questions", "reviewQuestions"):
            for item in draft.get(key) or [] if isinstance(draft.get(key), list) else []:
                found.append(item.get("question", "") if isinstance(item, dict) else str(item))
    return {"keys": keys, "objects_with_answers": bool(draft) and any(isinstance(i, dict) and "answer" in i for k in ("review_questions", "reviewQuestions")
                                                                  for i in (draft.get(k) if isinstance(draft.get(k), list) else [])),
            "camera_view": any(re.search(r"\bcamera\b|\bview\b", q, re.I) for q in found),
            "site_procedure": any(re.search(r"\bprocedure", q, re.I) for q in found)}


def question_totals(chosen):
    rows = [e["questions"] for e in chosen]
    return {"replies": len(rows), "used_review_questions": sum("review_questions" in r["keys"] for r in rows),
            "used_reviewQuestions": sum("reviewQuestions" in r["keys"] for r in rows),
            "used_evidenceIds": sum("evidenceIds" in r["keys"] for r in rows),
            "questions_as_objects_with_answers": sum(r["objects_with_answers"] for r in rows),
            "asks_about_another_camera_view_any_key": sum(r["camera_view"] for r in rows),
            "asks_about_site_procedure_any_key": sum(r["site_procedure"] for r in rows)}


def run_entries(events, record):
    rows = {d["key"]: d for d in record["drafts"]}
    entries = {}
    for row in events:
        if row["key"] not in rows:
            continue
        audit = rows[row["key"]]["audit"]
        entry = base.assess(audit, row["event"])
        output = audit.get("model_output") or {}
        draft = output.get("draft") if isinstance(output.get("draft"), dict) else None
        entry["raw_title"] = draft.get("title") if draft and isinstance(draft.get("title"), str) else None
        entry["questions"] = questions(output.get("raw_text") or "", draft)
        entry["ttft_s"] = output.get("ttft_s")
        entry["tokens_per_s"] = output.get("tokens_per_s")
        entries[row["key"]] = entry
    return entries


def summarize(events, entries):
    out = {}
    for part in ("all", "selection", "held-out"):
        chosen = [entries[r["key"]] for r in events if r["key"] in entries and part in ("all", r["split"])]
        if not chosen:
            continue
        out[part] = {**base.totals(chosen), "titles": titles(chosen), "questions": question_totals(chosen),
                     "ttft_s": base.spread([e["ttft_s"] for e in chosen]),
                     "tokens_per_s": base.spread([e["tokens_per_s"] for e in chosen])}
    return out


def selection(summary, prereg):
    """PREREG.json's format-hint rule on the selection half (as ../look-agreement/SELECTION.json, LLM baseline)."""
    def row(part):
        return {"accepted": part["model_draft_accepted"]["numerator"], "shown_unsupported": part["shown_unsupported_sentences"],
                "format_checks_met": sum(v["numerator"] for v in part["raw_follows_format"].values()),
                "median_generation_s": part["generation_seconds"]["median"]}
    baseline = row(summary["llm"]["selection"])
    rows = {}
    for name, version in (("llm_device1_selection", "draft-v2-device1"), ("llm_device2_selection", "draft-v2-device2")):
        if name in summary:
            rows[version] = row(summary[name]["selection"])
            rows[version]["eligible"] = (rows[version]["accepted"] >= baseline["accepted"]
                                         and rows[version]["shown_unsupported"] <= baseline["shown_unsupported"])

    def order(r):
        return (r["accepted"], r["format_checks_met"], -r["median_generation_s"])
    better = [v for v, r in rows.items() if r["eligible"] and order(r) > order(baseline)]
    chosen = max(better, key=lambda v: order(rows[v])) if better else "draft-v2-device"
    return {"rule": prereg["format_hints"]["rule"], "baseline": {"version": "draft-v2-device", **baseline}, "candidates": rows,
            "chosen": chosen}


def swaps(records, probes):
    """Every swap in the device runs: VLM released and LLM loaded, then LLM released and the VLM loaded again."""
    cycles = [dict(c, run=name) for name, record in records.items() if name.startswith("llm") for c in record.get("cycles") or []]
    back = [c for c in cycles if "llm_release_s" in c]  # the LLM was released, so the VLM was asked to load again
    failed = [c for c in back if "vlm_load_s" not in c]
    errors = {name: record.get("errors") for name, record in records.items() if name.startswith("llm") and record.get("errors")}
    out = {"swaps_to_llm": len([c for c in cycles if "llm_load_s" in c]),
           **{key: base.spread([c[key] for c in cycles if key in c]) for key in ("vlm_release_s", "llm_load_s", "first_draft_ttft_s",
                                                                                   "llm_release_s", "vlm_load_s", "round_trip_s")},
           "swap_to_llm_s": base.spread([round(c["vlm_release_s"] + c["llm_load_s"], 3) for c in cycles if "llm_load_s" in c]),
           "swaps_back_attempted": len(back), "swaps_back_failed": len(failed),
           "swap_back_failures": [{"run": c["run"], "cycle": c["cycle"]} for c in failed], "run_errors": errors}
    first = records["llm"]["check_before"] if "llm" in records else None
    out["check_before"] = {k: first[k] for k in ("seconds", "ttft_s", "tokens")} if first else None
    out["load_s"] = {name: {"detector": r.get("detector_load_s"), "vlm": r.get("vlm_load_s"), "hash_llm_s": r["hefs"]["llm"]["hash_s"]}
                     for name, r in records.items() if name.startswith("llm")}
    out["probes"] = probes
    return out


def decide(summary, seconds_by_run, chosen, swap, prereg):
    """PREREG.json's decision rule, on the chosen hint's held-out half and its 20 drafts."""
    ref = prereg["references"]
    if chosen == "draft-v2-device":
        held, seconds = summary["llm"]["held-out"], summary["llm"]["all"]["seconds_per_draft"]["median"]
    else:
        name = {"draft-v2-device1": "llm_device1", "draft-v2-device2": "llm_device2"}[chosen]
        held = summary[f"{name}_held_out"]["held-out"]
        seconds = round(statistics.median(seconds_by_run[f"{name}_selection"] + seconds_by_run[f"{name}_held_out"]), 3)
    vlm_seconds = ref["vlm_text"]["median_seconds_per_draft_all_20"]
    round_trip = swap["round_trip_s"]["median"]
    accepted, unsupported = held["model_draft_accepted"]["numerator"], held["shown_unsupported_sentences"]
    saving = round(DEMO_NIGHT_DRAFTS * (vlm_seconds - seconds), 3)
    checks = {
        "held_out_accepted_at_least_8": {"value": accepted, "met": accepted >= 8},
        "held_out_shown_unsupported_at_most_2": {"value": unsupported, "met": unsupported <= 2},
        "median_seconds_per_draft_below_41.891": {"value": seconds, "met": seconds < vlm_seconds},
        # No round trip completed when every swap back failed: the swap cannot pay for itself.
        "swap_pays_for_itself_in_9_drafts": {"value": {"round_trip_median_s": round_trip, "saving_over_9_drafts_s": saving,
                                                        "swaps_back_failed": f"{swap['swaps_back_failed']} of {swap['swaps_back_attempted']}"},
                                              "met": round_trip is not None and round_trip < saving},
    }
    return {"rule": prereg["decision_rule"], "format": chosen, "checks": checks, "adopt": all(c["met"] for c in checks.values()),
            "drafts_to_recover_one_round_trip": round(round_trip / (vlm_seconds - seconds), 2) if round_trip and vlm_seconds > seconds else None}


def main():
    prereg = json.loads((HERE / "PREREG.json").read_text(encoding="utf-8"))
    events = json.loads((LOOK / "draft_events.json").read_text(encoding="utf-8"))["events"]
    summary, records, seconds_by_run, per_event = {}, {}, {}, []
    for name, (file, folder) in RUNS.items():
        path = folder / file
        if not path.is_file():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        records[name] = record
        entries = run_entries(events, record)
        summary[name] = {"file": str(path.relative_to(HERE.parent)), "format": record.get("format", "draft-v2 (JSON grammar)"),
                         **summarize(events, entries)}
        seconds_by_run[name] = [e["seconds"] for e in entries.values()]
        per_event += [{"run": name, "key": key, **entry} for key, entry in entries.items()]
    chosen = selection(summary, prereg)
    probes = {}
    for file in PROBES:
        if (HERE / file).is_file():
            probe = json.loads((HERE / file).read_text(encoding="utf-8"))
            probes[file] = {"variant": probe["variant"], "swap_back": probe["swap_back"],
                            "steps": [{k: st.get(k) for k in ("step", "seconds", "error") if k in st} for st in probe["steps"]]}
    swap = swaps(records, probes)
    decision = decide(summary, seconds_by_run, chosen["chosen"], swap, prereg)
    result = {"prereg_written_utc": prereg["written_utc"], "conditions": prereg["conditions"], "runs": summary,
              "format_selection": chosen, "swap": swap, "decision": decision, "per_event": per_event}
    (HERE / "comparison.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"format_selection": {k: chosen[k] for k in ("baseline", "candidates", "chosen")}, "decision": decision}, indent=1))


if __name__ == "__main__":
    main()
