"""Compare the UGen300 records in this folder with the published CPU answers and the CPU drafts.

Run from the repository root (standard library and TraceBrief only):

    PYTHONPATH=src python data/evaluation/stage2/device/look-agreement/analyze.py [--cpu-usage <Stage I test-output.json>]

Writes look_agreement.json (device visual check against data/evaluation/look/results.json, and the Stage I metrics
recomputed with the device answers) and draft_comparison.json (device and CPU drafts of draft_events.json).
--cpu-usage adds the CPU answers' completion tokens, which the published results.json does not carry; the Stage I
run's raw output (test-output.json, not in this repository) has them.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "src"))
from tracebrief import evidence, generation, look, look_prompt  # noqa: E402

PUBLISHED = ROOT / "data" / "evaluation" / "look" / "results.json"
MODEL_METHODS = {"local-qwen-draft", "ugen300-qwen2-vl-draft"}
# The draft runs: CPU worker; device draft-v2-device read to the end of the stream; the two stricter hints on the
# selection half; draft-v2-device again after HailoVLM leaves the stream at the end of the JSON object.
RUNS = {"cpu": "cpu_drafts.json", "device": "device_drafts.json",
        "device1_selection": "device_drafts_device1_selection.json", "device2_selection": "device_drafts_device2_selection.json",
        "device_fixed": "device_drafts_fixed.json"}
WORDS = re.compile(r"\S+")


def frac(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "rate": round(numerator / denominator, 4) if denominator else None}


def quantile(values, q):
    """Linear interpolation between closest ranks (numpy's default)."""
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (position - low), 3)


def spread(values):
    values = [v for v in values if v is not None]
    return {"n": len(values), "median": quantile(values, 0.5), "p95": quantile(values, 0.95),
            "min": min(values) if values else None, "max": max(values) if values else None,
            "mean": round(sum(values) / len(values), 3) if values else None}


def words(text):
    return len(WORDS.findall(text or ""))


def first_object_end(text):
    """Index just past the first complete top-level JSON object in text (braces inside strings ignored), or None."""
    depth, quoted, escaped, start = 0, False, False, text.find("{")
    if start < 0:
        return None
    for index in range(start, len(text)):
        char = text[index]
        if quoted:
            escaped, quoted = (False, quoted) if escaped else (char == "\\", char != '"')
        elif char == '"':
            quoted = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def trailing(text):
    """The text after the first complete JSON object, stripped of whitespace and code fences."""
    end = first_object_end(text or "")
    return None if end is None else text[end:].replace("```", "").strip()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verdict(answer):
    return look.verdict(answer) if isinstance(answer, dict) else "unavailable"


def stage1_metrics(items, answer_of):
    """The Stage I measures of data/evaluation/look/README.md, with answer_of(item) as the model answer."""
    confirmed = lambda i: verdict(answer_of(i)) == "confirmed"
    flagged = lambda i: verdict(answer_of(i)) == "check-suggested"
    by = lambda status: [i for i in items if i["gold_status"] == status]
    routine = by("routine")
    readable = [i for i in items if isinstance(answer_of(i), dict)]
    field = {key: frac(sum(answer_of(i)[key] == i["visual_label"][key] for i in readable), len(readable))
             for key in ("forklift", "person")}
    return {
        "gold_tp_confirmed": frac(sum(map(confirmed, by("tp"))), len(by("tp"))),
        "gold_tp_flagged": frac(sum(map(flagged, by("tp"))), len(by("tp"))),
        "gold_fp_flagged": frac(sum(map(flagged, by("fp"))), len(by("fp"))),
        "routine_nonforklift_box_flagged": frac(sum(flagged(i) for i in routine if i["visual_label"]["forklift"] == "no"),
                                                sum(i["visual_label"]["forklift"] == "no" for i in routine)),
        "routine_real_forklift_box_confirmed": frac(sum(confirmed(i) for i in routine if i["visual_label"]["forklift"] == "yes"),
                                                    sum(i["visual_label"]["forklift"] == "yes" for i in routine)),
        "unscorable_run_confirmed": frac(sum(map(confirmed, by("unscorable"))), len(by("unscorable"))),
        "all_flagged": frac(sum(map(flagged, items)), len(items)),
        "unreadable": frac(len(items) - len(readable), len(items)),
        "agreement_with_visual_labels": {**field, "both_fields_exact_all_items": frac(
            sum(isinstance(answer_of(i), dict) and all(answer_of(i)[k] == i["visual_label"][k] for k in ("forklift", "person"))
                for i in items), len(items))},
    }


def look_agreement(cpu_usage=None):
    published = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    items = published["items"]
    device = {r["id"]: r for r in read_jsonl(HERE / "device_answers.jsonl")}
    meta = json.loads((HERE / "device_meta.json").read_text(encoding="utf-8"))
    if set(device) != {i["id"] for i in items}:
        raise SystemExit("device_answers.jsonl does not cover the 148 published crops")
    if any(device[i["id"]]["crop_sha256"] != i["crop_sha256"] for i in items):
        raise SystemExit("a device crop hash differs from the published one")
    cpu_answer = lambda i: i["model_answer"] if isinstance(i.get("model_answer"), dict) else None
    dev_answer = lambda i: device[i["id"]].get("answer")
    both = [i for i in items if cpu_answer(i) and dev_answer(i)]
    verdicts = Counter((verdict(cpu_answer(i)), verdict(dev_answer(i))) for i in items)
    disagree = [{"id": i["id"], "gold_status": i["gold_status"], "visual_label": {k: i["visual_label"][k] for k in ("forklift", "person")},
                 "cpu": {k: (cpu_answer(i) or {}).get(k) for k in ("forklift", "person")} if cpu_answer(i) else "unreadable",
                 "device": {k: dev_answer(i)[k] for k in ("forklift", "person")} if dev_answer(i) else device[i["id"]].get("error"),
                 "cpu_description": i.get("description"), "device_description": (dev_answer(i) or {}).get("description")}
                for i in items if verdict(cpu_answer(i)) != verdict(dev_answer(i))
                or (cpu_answer(i) and dev_answer(i) and any(cpu_answer(i)[k] != dev_answer(i)[k] for k in ("forklift", "person")))]
    rows = list(device.values())
    descriptions = [(i.get("description"), (dev_answer(i) or {}).get("description")) for i in both]
    sys.path.insert(0, str(HERE))
    from build_draft_events import candidate_groups  # noqa: E402
    groups = {}
    for group in candidate_groups():
        item = group["item"]
        row = groups.setdefault(group["profile"], {"events": 0, "cpu": Counter(), "device": Counter(), "differ": []})
        row["events"] += 1
        row["cpu"][verdict(cpu_answer(item))] += 1
        row["device"][verdict(dev_answer(item))] += 1
        if verdict(cpu_answer(item)) != verdict(dev_answer(item)):
            row["differ"].append(f"{group['video']}#{group['event']['id']} ({item['id']})")
    groups = {p: {**g, "cpu": dict(g["cpu"]), "device": dict(g["device"])} for p, g in groups.items()}
    # Would leaving the stream at the end of the JSON object change any answer? Parse the reply cut there.
    cut_same = []
    for row in rows:
        end = first_object_end(row["raw_text"])
        if end is not None and trailing(row["raw_text"]):
            try:
                cut_same.append(look_prompt.parse(row["raw_text"][:end]) == row.get("answer"))
            except ValueError:
                cut_same.append(False)
    cpu_tokens = None
    if cpu_usage:
        usage = {r["id"]: r["usage"]["completion_tokens"] for r in json.loads(Path(cpu_usage).read_text())["results"]}
        cpu_tokens = spread([usage[i["id"]] for i in items])
    return {
        "conditions": meta["conditions"],
        "device": {"hailort_version": meta["hailort_version"], "hefs": meta["hefs"], "vlm_load_s": meta["vlm_load_s"],
                   "frame_shape": meta["frame_shape"], "system_prompt": meta["system_prompt"], "prompt_version": meta["prompt_version"],
                   "prompt_sha256": meta["prompt_sha256"], "max_generated_tokens": meta["max_generated_tokens"],
                   "decoding": meta["decoding"], "seed": meta["seed"], "run_utc": [meta["started_utc"], meta.get("ended_utc")]},
        "cpu_reference": {"record": "data/evaluation/look/results.json", "model_file": published["model_file"],
                          "model_sha256": published["model_sha256"], "projector_sha256": published["projector_sha256"],
                          "threads": published["threads"], "prompt_sha256": published["prompt_sha256"]},
        "crops": {"n": len(items), "sha256_match_published": sum(device[i["id"]]["crop_sha256"] == i["crop_sha256"] for i in items)},
        "device_vs_cpu": {
            "both_readable": len(both),
            "forklift_agreement": frac(sum(cpu_answer(i)["forklift"] == dev_answer(i)["forklift"] for i in both), len(both)),
            "person_agreement": frac(sum(cpu_answer(i)["person"] == dev_answer(i)["person"] for i in both), len(both)),
            "both_fields_agreement": frac(sum(all(cpu_answer(i)[k] == dev_answer(i)[k] for k in ("forklift", "person")) for i in both), len(both)),
            "verdict_agreement_all_items": frac(sum(verdict(cpu_answer(i)) == verdict(dev_answer(i)) for i in items), len(items)),
            "verdict_confusion_cpu_vs_device": {f"cpu_{c}/device_{d}": n for (c, d), n in sorted(verdicts.items())},
            "unreadable": {"cpu": frac(sum(cpu_answer(i) is None for i in items), len(items)),
                           "device": frac(sum(dev_answer(i) is None for i in items), len(items))},
            "identical_description": frac(sum(a == b for a, b in descriptions), len(descriptions)),
            "disagreements": disagree,
        },
        "stage1_metrics": {"cpu_published": stage1_metrics(items, cpu_answer), "device": stage1_metrics(items, dev_answer)},
        "per_candidate_group_as_app_runs": {
            "note": "One key pair per candidate group (evidence frame closest to the peak, then the closest pair), "
                    "as look.key_pair picks it, mapped onto the same crops.", **groups},
        "descriptions": {
            "words": {"cpu": spread([words(a) for a, _ in descriptions]), "device": spread([words(b) for _, b in descriptions])},
            "over_20_words": {"cpu": frac(sum(words(a) > 20 for a, _ in descriptions), len(descriptions)),
                              "device": frac(sum(words(b) > 20 for _, b in descriptions), len(descriptions))},
            "repeats_prompt_phrase_powered_industrial_truck": {
                "cpu": frac(sum("powered industrial truck" in a.lower() for a, _ in descriptions), len(descriptions)),
                "device": frac(sum("powered industrial truck" in b.lower() for _, b in descriptions), len(descriptions))},
        },
        "timing": {
            "label": "UGen300 at 0.9 A (reduced-performance mode); generation only, model resident",
            "device_seconds_per_crop": spread([r["seconds"] for r in rows]),
            "device_ttft_s": spread([r["ttft_s"] for r in rows]),
            "device_tokens_per_s": spread([r["tokens_per_s"] for r in rows]),
            "device_tokens_per_answer": spread([r["tokens"] for r in rows]),
            "device_answers_at_token_limit": sum(r["tokens"] >= meta["max_generated_tokens"] for r in rows),
            "text_after_the_json_object": {
                "device": frac(sum(bool(trailing(r["raw_text"])) for r in rows), len(rows)),
                "cpu": frac(sum(bool(trailing(i.get("raw_text"))) for i in items), len(items)),
                "device_seconds_per_crop_with": spread([r["seconds"] for r in rows if trailing(r["raw_text"])]),
                "device_seconds_per_crop_without": spread([r["seconds"] for r in rows if not trailing(r["raw_text"])]),
                "device_tokens_with": spread([r["tokens"] for r in rows if trailing(r["raw_text"])]),
                "device_tokens_without": spread([r["tokens"] for r in rows if not trailing(r["raw_text"])]),
                "same_answer_if_cut_at_the_object_end": frac(sum(cut_same), len(cut_same)),
                "note": "The model kept writing after the closing brace of its JSON answer; the parser reads the first "
                        "'{' to the last '}', so these tokens only cost time (and would break the parse if they held a '}')."},
            "cpu_seconds_per_crop": {**spread([i["seconds"] for i in items]), "threads": published["threads"],
                                     "note": "Published Stage I run: llama.cpp on the Intel Core i7-10700, shared workstation."},
            "cpu_tokens_per_answer": cpu_tokens,
        },
        "after_fix": after_fix_look(device),
    }


def after_fix_look(device):
    """The same crops after HailoVLM left the stream at the end of the JSON answer (device_answers_fixed.jsonl)."""
    path = HERE / "device_answers_fixed.jsonl"
    if not path.is_file():
        return None
    fixed = {r["id"]: r for r in read_jsonl(path)}
    keys = [k for k in device if k in fixed]
    return {"crops": len(keys),
            "same_answer": frac(sum(fixed[k].get("answer") == device[k].get("answer") for k in keys), len(keys)),
            "reply_is_a_prefix_of_the_first_runs": frac(sum(device[k]["raw_text"].startswith(fixed[k]["raw_text"]) for k in keys), len(keys)),
            "stopped_at_object_end": frac(sum(bool(fixed[k].get("stopped_at_object_end")) for k in keys), len(keys)),
            "device_seconds_per_crop": spread([fixed[k]["seconds"] for k in keys]),
            "device_tokens_per_answer": spread([fixed[k]["tokens"] for k in keys]),
            "device_ttft_s": spread([fixed[k]["ttft_s"] for k in keys]),
            "device_tokens_per_s": spread([fixed[k]["tokens_per_s"] for k in keys]),
            "crops_with_a_trailer_in_the_first_run": {
                "seconds_first_run": spread([device[k]["seconds"] for k in keys if trailing(device[k]["raw_text"])]),
                "seconds_after_fix": spread([fixed[k]["seconds"] for k in keys if trailing(device[k]["raw_text"])])},
            "total_seconds": {"first_run": round(sum(device[k]["seconds"] for k in keys), 1),
                              "after_fix": round(sum(fixed[k]["seconds"] for k in keys), 1)}}


def draft_rows(path, key):
    record = json.loads(path.read_text(encoding="utf-8"))
    return record, {d["key"]: d for d in record[key]}


def assess(audit, event):
    """One draft as the app shows it: accepted or template, its evidence links, and the raw model reply's shape."""
    output = audit.get("model_output") or {}
    raw = output.get("draft") if isinstance(output.get("draft"), dict) else None
    shown = audit["accepted"]
    links = evidence.coverage(event, shown["summary"])
    entry = {"method": audit["method"], "model_draft_accepted": audit["method"] in MODEL_METHODS,
             "validation_errors": audit["validation_errors"], "readable_json": raw is not None,
             "shown": {"title": shown["title"], "summary": shown["summary"], "review_questions": shown["review_questions"],
                       "sentences": links["total"], "supported": links["supported"], "unsupported": links["unsupported"],
                       "unsupported_sentences": [r["text"] for r in links["sentences"] if not r["supported"]],
                       "state": links["state"], "summary_words": words(shown["summary"])},
             "seconds": audit["seconds"], "generation_seconds": output.get("generation_seconds"),
             "tokens": output.get("tokens", (output.get("usage") or {}).get("completion_tokens")),
             "raw_text": output.get("raw_text")}
    if raw is not None:
        summary = raw.get("summary") if isinstance(raw.get("summary"), str) else ""
        raw_links = evidence.coverage(event, summary)
        questions = raw.get("review_questions") if isinstance(raw.get("review_questions"), list) else []
        ids = [o["id"] for o in event["observations"]]
        entry["raw"] = {"title_words": words(raw.get("title") if isinstance(raw.get("title"), str) else ""),
                        "summary_words": words(summary), "questions": len(questions),
                        "sentences": raw_links["total"], "unsupported": raw_links["unsupported"],
                        "unsupported_sentences": [r["text"] for r in raw_links["sentences"] if not r["supported"]],
                        "follows_format": {
                            "title_3_to_8_words": 3 <= words(raw.get("title") if isinstance(raw.get("title"), str) else "") <= 8,
                            "summary_at_most_70_words": words(summary) <= 70,
                            "asks_about_another_camera_view": any(re.search(r"\bcamera\b|\bview\b", str(q), re.I) for q in questions),
                            "asks_about_site_procedure": any(re.search(r"\bprocedure", str(q), re.I) for q in questions),
                            "cites_all_evidence_ids": isinstance(raw.get("evidence_ids"), list) and set(raw["evidence_ids"]) == set(ids)}}
    return entry


def totals(entries):
    n = len(entries)
    raws = [e["raw"] for e in entries if "raw" in e]
    rules = sorted({rule for r in raws for rule in r["follows_format"]})
    return {
        "drafts": n,
        "model_draft_accepted": frac(sum(e["model_draft_accepted"] for e in entries), n),
        "template_fallback": frac(sum(not e["model_draft_accepted"] for e in entries), n),
        "unreadable_reply": frac(sum(not e["readable_json"] for e in entries), n),
        "rejection_reasons": dict(Counter(err for e in entries for err in e["validation_errors"])),
        "shown_unsupported_sentences": sum(e["shown"]["unsupported"] for e in entries),
        "shown_briefs_with_unsupported": sum(e["shown"]["unsupported"] > 0 for e in entries),
        "shown_sentences": sum(e["shown"]["sentences"] for e in entries),
        "accepted_drafts_unsupported_sentences": sum(e["shown"]["unsupported"] for e in entries if e["model_draft_accepted"]),
        "raw_unsupported_sentences": sum(r["unsupported"] for r in raws),
        "raw_sentences": sum(r["sentences"] for r in raws),
        "shown_summary_words": spread([e["shown"]["summary_words"] for e in entries]),
        "raw_summary_words": spread([r["summary_words"] for r in raws]),
        "tokens": spread([e["tokens"] for e in entries]),
        "generation_seconds": spread([e["generation_seconds"] for e in entries]),
        "seconds_per_draft": spread([e["seconds"] for e in entries]),
        "raw_follows_format": {rule: frac(sum(r["follows_format"][rule] for r in raws), len(raws)) for rule in rules},
    }


def draft_comparison():
    events = json.loads((HERE / "draft_events.json").read_text(encoding="utf-8"))["events"]
    runs = {name: draft_rows(HERE / file, "drafts") for name, file in RUNS.items() if (HERE / file).is_file()}
    per_event, summary = [], {}
    for name, (record, rows) in runs.items():
        entries = {row["key"]: assess(rows[row["key"]]["audit"], row["event"]) for row in events if row["key"] in rows}
        summary[name] = {"format": record.get("format", "draft-v2 (JSON grammar)"),
                         "split": record.get("split"),
                         **{part: totals([entries[r["key"]] for r in events if r["key"] in entries and part in ("all", r["split"])])
                            for part in ("all", "selection", "held-out")}}
        for row in events:
            if row["key"] in entries:
                per_event.append({"key": row["key"], "split": row["split"], "run": name, **entries[row["key"]]})
    return {"events": len(events), "runs": summary, "selection": select(summary), "reproduced": reproduced(events, runs),
            "after_fix": after_fix(events, runs), "per_event": per_event}


def select(summary):
    """SELECTION.json's rule, applied to the selection half."""
    rule = json.loads((HERE / "SELECTION.json").read_text(encoding="utf-8"))
    base = summary["device"]["selection"]
    rows = {}
    for name, version in (("device1_selection", "draft-v2-device1"), ("device2_selection", "draft-v2-device2")):
        if name not in summary:
            continue
        part = summary[name]["selection"]
        rows[version] = {"accepted": part["model_draft_accepted"]["numerator"], "shown_unsupported": part["shown_unsupported_sentences"],
                         "format_checks_met": sum(v["numerator"] for v in part["raw_follows_format"].values()),
                         "median_generation_s": part["generation_seconds"]["median"],
                         "eligible": part["model_draft_accepted"]["numerator"] >= base["model_draft_accepted"]["numerator"]
                         and part["shown_unsupported_sentences"] <= base["shown_unsupported_sentences"]}
    eligible = [v for v, r in rows.items() if r["eligible"]]
    chosen = max(eligible, key=lambda v: (rows[v]["accepted"], rows[v]["format_checks_met"], -rows[v]["median_generation_s"])) \
        if eligible else rule["baseline"]
    return {"rule": rule["rule"], "rule_written_utc": rule["written_utc"],
            "baseline": {"version": rule["baseline"], "accepted": base["model_draft_accepted"]["numerator"],
                         "shown_unsupported": base["shown_unsupported_sentences"],
                         "format_checks_met": sum(v["numerator"] for v in base["raw_follows_format"].values()),
                         "median_generation_s": base["generation_seconds"]["median"]},
            "candidates": rows, "chosen": chosen}


def after_fix(events, runs):
    """draft-v2-device before and after HailoVLM left the stream at the end of the JSON object."""
    if "device_fixed" not in runs:
        return None
    before, after = runs["device"][1], runs["device_fixed"][1]
    rows = []
    for row in events:
        old, new = before[row["key"]]["audit"], after[row["key"]]["audit"]
        old_text, new_text = (old.get("model_output") or {}).get("raw_text") or "", (new.get("model_output") or {}).get("raw_text") or ""
        rows.append({"key": row["key"], "same_method": old["method"] == new["method"], "same_accepted": old["accepted"] == new["accepted"],
                     "new_text_is_prefix": old_text.startswith(new_text), "cut_chars": len(old_text) - len(new_text),
                     "seconds_before": (old.get("model_output") or {}).get("generation_seconds"),
                     "seconds_after": (new.get("model_output") or {}).get("generation_seconds")})
    return {"same_method": sum(r["same_method"] for r in rows), "same_accepted_brief": sum(r["same_accepted"] for r in rows),
            "new_reply_is_a_prefix_of_the_old": sum(r["new_text_is_prefix"] for r in rows), "drafts": len(rows),
            "replies_cut": sum(r["cut_chars"] > 0 for r in rows),
            "generation_seconds_before": spread([r["seconds_before"] for r in rows]),
            "generation_seconds_after": spread([r["seconds_after"] for r in rows]), "rows": rows}


def reproduced(events, runs):
    """Candidates whose stored job already holds a draft of the same prompt: is the new raw reply the stored one?

    Demo-night candidates were drafted on the device on 2026-11-05 (draft-v2-device); the stored CPU job by the CPU worker.
    """
    rows = []
    for row in events:
        path, _, event_id = row["source"].partition("#")
        if path.startswith("night/"):
            job = json.loads((HERE.parent / "night" / "jobs" / path.split("/", 1)[1]).read_text(encoding="utf-8"))
            stored = next(e for e in job["result"]["events"] if e["id"] == event_id)["generation_provenance"]["raw_model_output"]
            run, record = "device", "data/evaluation/stage2/device/night/jobs/" + path.split("/", 1)[1]
        elif path.startswith(".runtime/jobs/") and (ROOT / path / f"generation-{event_id}-output.json").is_file():
            stored = json.loads((ROOT / path / f"generation-{event_id}-output.json").read_text(encoding="utf-8"))
            run, record = "cpu", f"{path}/generation-{event_id}-output.json (local job store, not in this repository)"
        else:
            continue
        if run not in runs or row["key"] not in runs[run][1]:
            continue
        new = runs[run][1][row["key"]]["audit"].get("model_output") or {}
        rows.append({"key": row["key"], "run": run, "stored_record": record, "stored_prompt_sha256": stored.get("prompt_sha256"),
                     "prompt_sha256": new.get("prompt_sha256"), "same_prompt": stored.get("prompt_sha256") == new.get("prompt_sha256"),
                     "same_raw_text": stored.get("raw_text") == new.get("raw_text")})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cpu-usage", default=None)
    parser.add_argument("--skip-look", action="store_true")
    args = parser.parse_args(argv)
    if not args.skip_look:
        (HERE / "look_agreement.json").write_text(json.dumps(look_agreement(args.cpu_usage), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if (HERE / "cpu_drafts.json").is_file():
        (HERE / "draft_comparison.json").write_text(json.dumps(draft_comparison(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
