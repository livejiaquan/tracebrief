#!/usr/bin/env python3
"""Recompute every headline number from the records in this repository and write docs/FACTS.md.

Each fact names the file it is computed from and the frozen setting it depends on. README.md and
docs/*.md mark a quoted fact with an HTML comment placed right before the number:

    it confirmed <!-- fact: look.tp_confirmed -->104 of 106 pairs

A marked number must agree with the fact: the numbers that follow the mark, up to the next mark,
table cell border or line end, are compared in order with the fact's numbers, each rounded half-up
to the decimals the document prints. tests/test_facts.py runs the same check, so a changed record,
a stale FACTS.md or a mistyped number fails the tests.

Standard library only; the test count comes from `python -m pytest --collect-only`.

    python scripts/build_facts.py           # rewrite docs/FACTS.md, then check the documents
    python scripts/build_facts.py --check   # exit 1 if FACTS.md is stale or a marked number differs
"""

import collections
import argparse
import ast
import csv
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EVAL = "data/evaluation"
FACTS_MD = "docs/FACTS.md"
TAG = re.compile(r"<!--\s*fact:\s*([A-Za-z0-9_.\-]+)\s*-->")
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?!\w)")
SPAN_END = re.compile(r"<!--|\||\n")


class FactError(ValueError):
    """The records disagree with each other, so no fact can be stated."""


@dataclass
class Fact:
    key: str
    values: list  # exact Decimals, in the order `text` prints them
    text: str
    source: str
    setting: str
    note: str = ""


@dataclass
class FreezeCheck:
    record: str
    compared: str
    matches: bool
    required: bool = True
    note: str = ""


@dataclass
class Report:
    sections: list = field(default_factory=list)  # (title, [Fact])
    checks: list = field(default_factory=list)  # [FreezeCheck]

    def facts(self) -> dict:
        return {fact.key: fact for _, facts in self.sections for fact in facts}


def dec(value) -> Decimal:
    """Exact decimal of a JSON number (repr of a float is its shortest round-trip form)."""
    return value if isinstance(value, Decimal) else Decimal(repr(value) if isinstance(value, float) else str(value))


def median(values) -> Decimal:
    ordered = sorted(dec(v) for v in values)
    if not ordered:
        raise FactError("median of no values")
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def pct(numerator, denominator) -> Decimal:
    return Decimal(numerator) * 100 / Decimal(denominator)


def show(value, places: int | None = None) -> str:
    value = dec(value)
    if places is not None:
        value = value.quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def agrees(quoted: str, exact: Decimal) -> bool:
    """A quoted number agrees when the exact value, rounded half-up to the quoted decimals, equals it."""
    places = len(quoted.split(".", 1)[1]) if "." in quoted else 0
    return exact.quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP) == Decimal(quoted)


def load(root: Path, relative: str):
    with open(root / relative, encoding="utf-8") as handle:
        return json.load(handle)


def text_sha256(path: Path) -> str:
    """SHA-256 of a text file with LF line endings, so a Windows checkout (CRLF) hashes the same."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def count_tests(root: Path) -> int:
    """Test cases pytest collects from tests/ (skipped ones included), in a separate interpreter."""
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    process = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "tests"],
                             cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=600)
    found = re.search(r"^(\d+) tests? collected", process.stdout, re.M)
    if process.returncode or not found:
        tail = "\n".join((process.stdout + process.stderr).strip().splitlines()[-15:])
        raise FactError(f"pytest could not collect tests/ with {sys.executable} (exit {process.returncode}); "
                        f"install pytest or fix the collection error:\n{tail}")
    return int(found.group(1))


def pair_facts(key: str, record: dict, source: str, setting: str) -> list:
    pair = record["pair_evidence"]
    tp, fp, fn = int(pair["tp"]), int(pair["fp"]), int(pair["fn"])
    for name, stored, exact in (("precision", pair["precision"], pct(tp, tp + fp) / 100), ("recall", pair["recall"], pct(tp, tp + fn) / 100)):
        if abs(dec(stored) - exact) > Decimal("1e-9"):
            raise FactError(f"{source}: stored pair {name} {stored} differs from {tp}/{tp + fp if name == 'precision' else tp + fn}")
    precision, recall = pct(tp, tp + fp), pct(tp, tp + fn)
    return [
        Fact(f"{key}.pair_counts", [Decimal(tp), Decimal(fp), Decimal(fn)], f"{tp} / {fp} / {fn} (TP / FP / FN)", source, setting,
             "A pair counts only when both predicted boxes match an annotated pair at IoU ≥ 0.5."),
        Fact(f"{key}.pair_precision", [precision, Decimal(tp), Decimal(tp + fp)], f"{show(precision, 1)}% ({tp}/{tp + fp})", source, setting),
        Fact(f"{key}.pair_recall", [recall, Decimal(tp), Decimal(tp + fn)], f"{show(recall, 1)}% ({tp}/{tp + fn})", source, setting),
    ]


def detector(root: Path, configs: dict) -> tuple:
    fast = load(root, f"{EVAL}/compact/v1/evaluation_fps1.json")
    fast5 = load(root, f"{EVAL}/compact/v1/evaluation_fps5.json")
    broader = load(root, f"{EVAL}/phase2/comparator_v1/evaluation.json")
    stricter = load(root, f"{EVAL}/phase2/evaluation.json")
    sizes = {(r["n_runs"], r["n_frames"]) for r in (fast, fast5, broader, stricter)}
    if len(sizes) != 1:
        raise FactError(f"The profiles were scored on different run/frame sets: {sorted(sizes)}")
    (runs, frames), = sizes
    gold = {r["pair_evidence"]["tp"] + r["pair_evidence"]["fn"] for r in (fast, fast5, broader, stricter)}
    if len(gold) != 1:
        raise FactError(f"The profiles were scored against different gold pair counts: {sorted(gold)}")
    compact, wide, strict = configs["vision-compact.json"], configs["vision-broader.json"], configs["vision-stricter.json"]
    fast_setting = (f"`config/vision-compact.json`: YOLOX-tiny ONNX `{compact['model_sha256'][:12]}`, confidence {show(compact['confidence'])}, "
                    f"{show(compact['sample_fps'])} frame/s; frozen in `compact/v1/FREEZE.json`")
    broader_setting = (f"`config/vision-broader.json`: Grounding DINO tiny `{wide['model_revision'][:8]}`, confidence {show(wide['confidence'])}, "
                       f"default 800/1333 resize, {show(wide['sample_fps'])} frame/s; frozen in `phase2/comparator_v1/freeze.json`")
    size = strict["processor_size"]
    stricter_setting = (f"`config/vision-stricter.json`: confidence {show(strict['confidence'])}, resize "
                        f"{size['shortest_edge']}/{size['longest_edge']}, {show(strict['sample_fps'])} frame/s; frozen in `phase2/freeze.json`")
    scope = f"`{EVAL}/phase2/evaluation.json`, `{EVAL}/phase2/comparator_v1/evaluation.json`, `{EVAL}/compact/v1/evaluation_fps1.json`"
    gold_pairs = gold.pop()
    facts = [
        Fact("test.scorable", [Decimal(runs), Decimal(frames)], f"{runs} scorable test runs, {frames} sampled frames", scope,
             "Run selection frozen in `phase2/freeze.json` before inference",
             "One of the 10 test runs is excluded for misaligned annotations (`phase2/coverage_exclusions.json`); its predictions are kept."),
        Fact("test.gold_pairs", [Decimal(gold_pairs)], f"{gold_pairs} annotated person–forklift pairs in those frames", scope,
             "Annotation boxes from `phase2/gold.json`, pair rule gap ratio 0.30"),
    ]
    facts += pair_facts("fast", fast, f"`{EVAL}/compact/v1/evaluation_fps1.json`", fast_setting)
    facts += pair_facts("broader", broader, f"`{EVAL}/phase2/comparator_v1/evaluation.json`", broader_setting)
    facts += pair_facts("stricter", stricter, f"`{EVAL}/phase2/evaluation.json`", stricter_setting)
    p5 = fast5["pair_evidence"]
    facts.append(Fact("fast.fps5_pair_counts", [Decimal(p5["tp"]), Decimal(p5["fp"]), Decimal(p5["fn"])],
                      f"{p5['tp']} / {p5['fp']} / {p5['fn']} (TP / FP / FN) at 5 frames/s", f"`{EVAL}/compact/v1/evaluation_fps5.json`",
                      "Same model and thresholds; 5 frames/s was a planned sensitivity run (`compact/v1/FREEZE.json`, `evaluation_plan`)",
                      "Scored on the same 1 frame/s gold frames. Not a shipped setting."))

    timings = load(root, f"{EVAL}/compact/v1/timings.json")
    one = [r for r in timings if r["fps"] == 1 and r["cohort"] == "primary"]
    five = [r for r in timings if r["fps"] == 5 and r["cohort"] == "primary"]
    if len(one) != 10 or len(five) != 10:
        raise FactError(f"compact/v1/timings.json should hold 10 primary clips per rate, found {len(one)} and {len(five)}")
    source = f"`{EVAL}/compact/v1/timings.json` (10 test clips, 1 frame/s)"
    setting = f"`config/vision-compact.json`: {compact['threads']} threads, {show(compact['sample_fps'])} frame/s"
    wall, load_s, inference = (median(r[k] for r in one) for k in ("wall_s", "model_load_s", "inference_s"))
    outside = median(dec(r["wall_without_model_load_s"]) - dec(r["inference_s"]) for r in one)
    outside5 = median(dec(r["wall_without_model_load_s"]) - dec(r["inference_s"]) for r in five)
    ms = median(r["inference_ms_per_frame"] for r in one)
    rate = Decimal(1000) / ms
    wall5 = median(r["wall_s"] for r in five)
    comparison = load(root, f"{EVAL}/phase2/comparator_v1/paired_comparison.json")
    wide_wall = dec(comparison["v1_all10_median_wall_s"])
    strict_wall = dec(comparison["v2_all10_runtime"]["median_wall_s"])
    timing = [
        Fact("fast.wall_s", [wall], f"{show(wall)} s per 10 s clip, end to end (median)", source, setting,
             "Includes model load, decoding, inference, grouping, evidence images and the source hash."),
        Fact("fast.load_s", [load_s], f"{show(load_s, 3)} s model load (hash and ONNX Runtime session; median)", source, setting),
        Fact("fast.inference_s", [inference], f"{show(inference, 3)} s inference per clip (median)", source, setting),
        Fact("fast.inference_ms", [ms], f"{show(ms)} ms per frame, inference only (median of per-clip means)", source, setting),
        Fact("fast.inference_fps", [rate], f"{show(rate, 1)} frames/s, inference only (1000 / median ms per frame)", source, setting),
        Fact("fast.other_s", [outside], f"{show(outside, 3)} s per clip outside the model (median)", source, setting,
             f"Wall time minus model load and inference: decoding every frame of the 30 fps clip, preprocessing, grouping, evidence "
             f"images and the source hash, not timed separately. At 5 frames/s (50 instead of 10 frames through the model) it was "
             f"{show(outside5, 3)} s, because every frame is decoded at either rate."),
        Fact("fast.fps5_wall_s", [wall5], f"{show(wall5)} s per 10 s clip at 5 frames/s (median)", f"`{EVAL}/compact/v1/timings.json`",
             "5 frames/s sensitivity run; not a shipped setting"),
        Fact("broader.wall_s", [wide_wall], f"{show(wide_wall)} s per 10 s clip (median of all 10 inputs)",
             f"`{EVAL}/phase2/comparator_v1/paired_comparison.json`", broader_setting, "Includes model loading; shared workstation."),
        Fact("stricter.wall_s", [strict_wall], f"{show(strict_wall)} s per 10 s clip (median of all 10 inputs)",
             f"`{EVAL}/phase2/comparator_v1/paired_comparison.json`", stricter_setting, "Includes model loading; shared workstation."),
        Fact("fast.speedup", [wide_wall / wall], f"{show(wide_wall / wall, 1)} times less vision wall time than Broader (median vs median)",
             "`fast.wall_s`, `broader.wall_s`", "As above", "Observed on a shared host; not a controlled benchmark."),
    ]
    return facts, timing


def detector_v4(root: Path, configs: dict) -> list:
    """Detector v4 (Stage II): the pre-registered comparison of the Stage I model ("old") with v4-S and v4-T."""
    base = f"{EVAL}/stage2/detector-v4"
    summary = load(root, f"{base}/out/summary.json")
    results, criteria = summary["results"], summary["criteria"]
    old, v3, small, tiny = (results[k] for k in ("old", "v3", "v4-S", "v4-T"))
    stage1 = load(root, f"{EVAL}/compact/v1/evaluation_fps1.json")["pair_evidence"]
    if [old["stage1"]["pair"][k] for k in ("tp", "fp", "fn")] != [stage1[k] for k in ("tp", "fp", "fn")]:
        raise FactError(f"{base}/out/summary.json: the Stage I model's pair counts differ from compact/v1/evaluation_fps1.json")
    fast = configs["vision-compact-v4.json"]
    if fast["model_sha256"] != small["freeze"]["onnx_sha256"] or dec(fast["confidence"]) != dec(small["freeze"]["confidence"]):
        raise FactError("config/vision-compact-v4.json is not the frozen v4-S model and confidence")
    setting = (f"`config/vision-compact-v4.json`: YOLOX-s ONNX `{fast['model_sha256'][:12]}`, confidence {show(fast['confidence'])}; "
               f"frozen in `stage2/detector-v4/freeze/v4-S/FREEZE.json`")
    old_setting = "Stage I YOLOX-tiny (`config/vision-compact.json`), confidence 0.4"
    source = f"`{base}/out/summary.json`"
    facts = pair_facts("v4", {"pair_evidence": small["stage1"]["pair"]}, source, setting)
    facts[0].note = "Stage I test frames (9 runs, 90 frames), current app pipeline; the Stage I model reproduces its published 51 / 1 / 8."
    event = lambda r: r["events_a1"]["primary_peak_time_and_location"]
    facts += [
        Fact("v4.events_strict", [Decimal(event(small)["strict"]), Decimal(event(small)["n"])],
             f"{event(small)['strict']} of {event(small)['n']} held-out synthetic events found (strict: peak time and location)", source, setting,
             "Pre-registered criterion C1b: at least 24 of 33."),
        Fact("v4.old_events_strict", [Decimal(event(old)["strict"]), Decimal(event(old)["n"])],
             f"{event(old)['strict']} of {event(old)['n']} held-out synthetic events found by the Stage I model", source, old_setting),
        Fact("v4.events_ci", [dec(x) * 100 for x in event(small)["recall_wilson95"] + event(old)["recall_wilson95"]],
             f"{show(dec(event(small)['recall_wilson95'][0]) * 100, 0)}–{show(dec(event(small)['recall_wilson95'][1]) * 100, 0)}% "
             f"for v4-S and {show(dec(event(old)['recall_wilson95'][0]) * 100, 0)}–{show(dec(event(old)['recall_wilson95'][1]) * 100, 0)}% "
             "for the Stage I model: Wilson 95% intervals of the strict held-out event recall", source, setting,
             "The intervals overlap almost entirely: one more event found is not a measured improvement."),
    ]
    loco = lambda r: r["loco_test"]["summary"]["forklift"]
    kb = lambda r: r["kb_test"]["summary"]
    loco_ci, kb_ci = small["loco_test"]["bootstrap"]["ci95"], small["kb_test"]["bootstrap"]["ci95"]
    loco_source = f"`{base}/out/v4-S/loco_test_results.json`, {source}"
    loco_note = (f"LOCO subset 3, a site never used for training or tuning: {small['loco_test']['summary']['images']} images, "
                 f"{loco(small)['gt']} forklifts. Scored once after the freeze.")
    facts += [
        Fact("v4.loco_ap50", [dec(loco(small)["ap50"])], f"{show(loco(small)['ap50'], 3)} forklift AP50 at the held-out real site (LOCO)",
             loco_source, setting, loco_note),
        Fact("v4.loco_pr", [dec(loco(small)["precision"]), dec(loco(small)["recall"]), Decimal(loco(small)["tp"]), Decimal(loco(small)["fp"])],
             f"{show(loco(small)['precision'], 3)} / {show(loco(small)['recall'], 3)} forklift precision / recall "
             f"({loco(small)['tp']} TP, {loco(small)['fp']} FP) at the held-out real site", loco_source, setting,
             "Pre-registered criterion C2a: AP50 and recall at least 0.20 above the Stage I model, precision at least 0.50."),
        Fact("v4.old_loco", [dec(loco(old)["ap50"]), dec(loco(old)["precision"]), dec(loco(old)["recall"])],
             f"{show(loco(old)['ap50'], 4)} / {show(loco(old)['precision'], 3)} / {show(loco(old)['recall'], 3)} forklift AP50 / precision / recall "
             f"of the Stage I model at the same site ({loco(old)['tp']} TP, {loco(old)['fp']} FP)", source, old_setting),
        Fact("v4.tiny_loco", [dec(loco(tiny)["ap50"]), dec(loco(tiny)["recall"]), dec(loco(tiny)["precision"])],
             f"{show(loco(tiny)['ap50'], 3)} / {show(loco(tiny)['recall'], 3)} / {show(loco(tiny)['precision'], 3)} forklift AP50 / recall / precision "
             f"of v4-T (YOLOX-tiny) at the held-out real site", source, f"v4-T, confidence {show(tiny['freeze']['confidence'])}; frozen in `stage2/detector-v4/freeze/v4-T/FREEZE.json`",
             "Recall is below the pre-registered 0.20, so v4-T fails C2a and is not adopted."),
        Fact("v4.kb_ap50", [dec(kb(small)["forklift"]["ap50"]), dec(kb(small)["person"]["ap50"])],
             f"{show(kb(small)['forklift']['ap50'], 3)} / {show(kb(small)['person']['ap50'], 3)} forklift / person AP50 on the keremberke test split "
             f"({kb(small)['images']} images)", f"`{base}/out/v4-S/kb_test_results.json`, {source}", setting,
             "Real forklift photos (Roboflow forklift-dsitv, CC BY 4.0); the test split was first used after registration."),
        Fact("v4.kb_pair_recall", [dec(kb(small)["pair"]["recall"]), Decimal(kb(small)["pair"]["detected"]), Decimal(kb(small)["pair"]["pair_images"])],
             f"{show(kb(small)['pair']['recall'], 2)} pair recall ({kb(small)['pair']['detected']} of {kb(small)['pair']['pair_images']} test images "
             f"with a person and a forklift)", f"`{base}/out/v4-S/kb_test_results.json`, {source}", setting),
        Fact("v4.loco_ci", [dec(x) for x in loco_ci["forklift_ap50"] + loco_ci["forklift_recall"]],
             f"{show(loco_ci['forklift_ap50'][0], 2)}–{show(loco_ci['forklift_ap50'][1], 2)} forklift AP50 and "
             f"{show(loco_ci['forklift_recall'][0], 2)}–{show(loco_ci['forklift_recall'][1], 2)} recall: bootstrap 95% intervals at the held-out real site",
             loco_source, setting, "Image-level bootstrap; the images come from one site, so they are correlated and the intervals are optimistic."),
        Fact("v4.kb_ci", [dec(x) for x in kb_ci["forklift_ap50"] + kb_ci["person_ap50"] + kb_ci["pair_recall"]],
             f"{show(kb_ci['forklift_ap50'][0], 2)}–{show(kb_ci['forklift_ap50'][1], 2)} forklift AP50, "
             f"{show(kb_ci['person_ap50'][0], 2)}–{show(kb_ci['person_ap50'][1], 2)} person AP50 and "
             f"{show(kb_ci['pair_recall'][0], 2)}–{show(kb_ci['pair_recall'][1], 2)} pair recall: bootstrap 95% intervals on the keremberke test split",
             f"`{base}/out/v4-S/kb_test_results.json`, {source}", setting,
             f"{kb(small)['images']} images, {kb(small)['pair']['pair_images']} of them with a person and a forklift."),
        Fact("v4.old_kb", [dec(kb(old)["forklift"]["ap50"]), dec(kb(old)["person"]["ap50"]), dec(kb(old)["pair"]["recall"])],
             f"{show(kb(old)['forklift']['ap50'], 3)} / {show(kb(old)['person']['ap50'], 3)} / {show(kb(old)['pair']['recall'], 2)} "
             f"forklift AP50 / person AP50 / pair recall of the Stage I model on the same images", source, old_setting),
    ]
    ss_note = "Cameras Warehouse_010/018/019/022 from a public synthetic multi-camera dataset (S21). This was the third use of the test."
    for prefix, model, label, model_setting in (("v4.", small, "v4-S", setting), ("v4.old_", old, "the Stage I model", old_setting),
                                                ("v4.v3_", v3, "v3, not shipped", "v3 YOLOX-tiny (detector-v3 study), confidence 0.35")):
        ss = model["ss"]
        humanoids = sum(scene["fp_confusion"]["person"].get(name, 0) for scene in ss["per_scene"].values()
                        for name in ("FourierGR1T2", "AgilityDigit"))
        facts += [
            Fact(f"{prefix}ss_found", [dec(ss["found_pooled"])], f"{show(ss['found_pooled'], 3)} forklift found rate per camera, {label} "
                 "(S21, re-used test, 3rd use)", source, model_setting, ss_note),
            Fact(f"{prefix}ss_person", [dec(ss["person"]["P"]), dec(ss["person"]["R"])],
                 f"{show(ss['person']['P'], 3)} / {show(ss['person']['R'], 3)} person precision / recall, {label} (S21, re-used test, 3rd use)",
                 source, model_setting),
            Fact(f"{prefix}ss_alerts", [Decimal(ss["alerts"]["strict"]), Decimal(ss["alerts"]["false_alerts"])],
                 f"{ss['alerts']['strict']} / {ss['alerts']['false_alerts']} strict / false alerts, {label} "
                 f"(of {ss['alerts']['events']} annotated events; S21, re-used test, 3rd use)", source, model_setting),
            Fact(f"{prefix}ss_humanoid_fp", [Decimal(humanoids)], f"{humanoids} false person boxes on humanoid robots, {label} "
                 "(S21, re-used test, 3rd use)", source, model_setting, "FourierGR1T2 and AgilityDigit robots; secondary measure."),
        ]
    runs = [load(root, f"{base}/out/{name}.json")["models"] for name in ("cpu_latency", "cpu_latency_run2")]
    ms = lambda name: [dec(run[name]["session_run_ms"]["mean"]) for run in runs]
    cpu_source, cpu_setting = f"`{base}/out/cpu_latency.json`, `{base}/out/cpu_latency_run2.json`", "ONNX Runtime, 4 threads, 300 runs on 30 validation frames per pass"
    facts += [
        Fact("v4.cpu_ms", ms("v4-S"), f"{show(ms('v4-S')[0], 1)} / {show(ms('v4-S')[1], 1)} ms per frame for v4-S (session.run mean, two passes)",
             cpu_source, cpu_setting, "The second pass ran the models in reverse order."),
        Fact("v4.old_cpu_ms", ms("old"), f"{show(ms('old')[0], 1)} / {show(ms('old')[1], 1)} ms per frame for the Stage I YOLOX-tiny (same passes)",
             cpu_source, cpu_setting),
    ]
    check = load(root, f"{base}/app_check.json")["vision_worker"]["runs"]
    for key, name, label in (("v4.app_wall_s", "vision-compact-v4.json", "detector v4"), ("v4.app_stage1_wall_s", "vision-compact.json", "Stage I detector")):
        wall = median(r["wall_s"] for r in check if r["settings_file"] == f"config/{name}")
        inference = median(r["inference_ms_per_frame"] for r in check if r["settings_file"] == f"config/{name}")
        count = sum(1 for r in check if r["settings_file"] == f"config/{name}")
        facts.append(Fact(key, [wall, inference], f"{show(wall, 2)} s end to end and {show(inference, 1)} ms per frame of inference "
                          f"for a 10 s clip ({label}, median of {count} runs)", f"`{base}/app_check.json` (three bundled samples, two passes)", f"`config/{name}`, 1 frame/s",
                          "Through scripts/vision_worker.py and the frozen compact_vision.py; includes model load."))
    passed = {arm: sum(1 for key, value in criteria[arm].items() if key != "all_pass" and value["pass"]) for arm in ("v4-S", "v4-T")}
    totals = {arm: sum(1 for key in criteria[arm] if key != "all_pass") for arm in ("v4-S", "v4-T")}
    if criteria["v4-S"]["all_pass"] is not True or criteria["v4-T"]["all_pass"] is not False:
        raise FactError(f"{base}/out/summary.json: unexpected verdicts")
    facts.append(Fact("v4.criteria", [Decimal(passed["v4-S"]), Decimal(totals["v4-S"]), Decimal(passed["v4-T"]), Decimal(totals["v4-T"])],
                      f"{passed['v4-S']} of {totals['v4-S']} pre-registered criteria passed by v4-S, {passed['v4-T']} of {totals['v4-T']} by v4-T",
                      source, f"`stage2/detector-v4/PREREG.json`, registered {load(root, f'{base}/PREREG.json')['written_utc']}",
                      "v4-T fails C2a (real-site forklift recall); only v4-S is adopted."))
    return facts


def visual_check(root: Path) -> list:
    results = load(root, f"{EVAL}/look/results.json")
    summary = load(root, f"{EVAL}/look/summary.json")
    dev = load(root, f"{EVAL}/look/dev.json")
    items = results["items"]
    confirmed = lambda answer: isinstance(answer, dict) and answer.get("forklift") == "yes" and answer.get("person") == "yes"
    flagged = lambda answer: isinstance(answer, dict) and "no" in (answer.get("forklift"), answer.get("person"))
    tp = [i for i in items if i["gold_status"] == "tp"]
    fp = [i for i in items if i["gold_status"] == "fp"]
    agree = [i for i in items if isinstance(i.get("model_answer"), dict)
             and all(i["model_answer"].get(k) == i["visual_label"][k] for k in ("forklift", "person"))]
    both_yes = [i for i in items if all(i["visual_label"][k] == "yes" for k in ("forklift", "person"))]
    audit = summary["e_description_audit"]["clear_factual_errors"]
    shelves = [i for i in dev["items"] if i["visual_label"]["forklift"] == "no"]
    forklifts = [i for i in dev["items"] if i["visual_label"]["forklift"] == "yes"]
    v3_missed = [i for i in forklifts if not confirmed(i.get("look_v3"))]
    when = {k: datetime.strptime(summary[k] if k != "test_run_utc" else summary[k]["start"], "%Y-%m-%dT%H:%M:%SZ")
            for k in ("frozen_utc", "labels_recorded_utc", "test_run_utc")}
    source = f"`{EVAL}/look/results.json`"
    setting = (f"`look/FREEZE.json`: prompt {results['prompt_version']} `{results['prompt_sha256'][:12]}`, Qwen2-VL-2B Q4_K_M "
               f"`{results['model_sha256'][:12]}`, temperature {show(results['temperature'])}, seed {results['seed']}")
    cohorts = {c: sum(1 for i in items if i["cohort"] == c) for c in ("primary", "routine")}
    seconds = [i["seconds"] for i in items]
    threads = int(results["threads"])
    return [
        Fact("look.crops", [Decimal(len(items))], f"{len(items)} test crops", source, setting,
             f"{cohorts['primary']} primary and {cohorts['routine']} routine; every predicted pair of the three profiles, pairs with IoU ≥ 0.9 share a crop."),
        Fact("look.tp_confirmed", [Decimal(sum(confirmed(i["model_answer"]) for i in tp)), Decimal(len(tp))],
             f"{sum(confirmed(i['model_answer']) for i in tp)} of {len(tp)} crops of annotation-matched pairs confirmed", source, setting,
             "Confirmed = forklift yes and person yes. The pairs are matched against the simulator annotations, not the visual labels."),
        Fact("look.fp_flagged", [Decimal(sum(flagged(i["model_answer"]) for i in fp)), Decimal(len(fp))],
             f"{sum(flagged(i['model_answer']) for i in fp)} of {len(fp)} crops of unmatched (gold-FP) pairs flagged", source, setting,
             "All gold-FP crops show a real person and forklift; they are box-localization misses."),
        Fact("look.agreement_both", [Decimal(len(agree)), Decimal(len(items))],
             f"{len(agree)} of {len(items)} crops agree with the visual labels on both fields", f"{source}, `{EVAL}/look/test_labels.json`", setting,
             "Visual labels: one labeling pass over contact sheets, no independent second labeler."),
        Fact("look.always_yes_both", [Decimal(len(both_yes)), Decimal(len(items))],
             f"{len(both_yes)} of {len(items)} crops would agree on both fields if every answer were forklift yes and person yes",
             f"`{EVAL}/look/test_labels.json`", "Baseline, no model: the visual labels alone",
             f"Only {len(items) - len(both_yes)} test crops lack a forklift or a person, so agreement on both fields cannot show "
             "that the check rejects false candidates."),
        Fact("look.median_s", [median(seconds), Decimal(threads)], f"{show(median(seconds))} s per crop (median) on {threads} threads", source, setting,
             f"Generation only, model loaded once ({show(results['load_seconds'])} s); range {show(min(seconds))}–{show(max(seconds))} s; shared workstation."),
        Fact("look.desc_errors", [Decimal(audit["numerator"]), Decimal(audit["denominator"])],
             f"{audit['numerator']} of {audit['denominator']} sampled descriptions with a clear factual error", f"`{EVAL}/look/summary.json`",
             setting, summary["e_description_audit"]["sampling"]),
        Fact("look.labels_after_freeze_s", [Decimal(int((when["labels_recorded_utc"] - when["frozen_utc"]).total_seconds()))],
             f"{int((when['labels_recorded_utc'] - when['frozen_utc']).total_seconds())} s from the prompt freeze to the recorded test labels",
             f"`{EVAL}/look/summary.json`", f"Freeze {summary['frozen_utc']}, labels {summary['labels_recorded_utc']}",
             f"The test run started {int((when['test_run_utc'] - when['labels_recorded_utc']).total_seconds())} s after the labels were recorded."),
        Fact("look.dev_shelf_flagged", [Decimal(sum(flagged(i.get("look_v2")) for i in shelves)), Decimal(len(shelves))],
             f"{sum(flagged(i.get('look_v2')) for i in shelves)} of {len(shelves)} development shelf/rack crops flagged by look-v2",
             f"`{EVAL}/look/dev.json`", "Development crops only (already used for calibration); prompt look-v2",
             "Unreadable answers count as not flagged."),
        Fact("look.dev_v3_unconfirmed", [Decimal(len(v3_missed)), Decimal(len(forklifts))],
             f"{len(v3_missed)} of {len(forklifts)} development crops with a real forklift not confirmed by look-v3",
             f"`{EVAL}/look/dev.json`", "Development crops only; the rejected prompt look-v3",
             f"{sum(1 for i in v3_missed if (i.get('look_v3') or {}).get('forklift') == 'no')} answered forklift no, "
             f"{sum(1 for i in v3_missed if (i.get('look_v3') or {}).get('person') == 'no')} person no, "
             f"{sum(1 for i in v3_missed if 'error' in (i.get('look_v3') or {}))} unreadable."),
    ]


def frame_timing(root: Path) -> list:
    """The 2026-11-06 erratum: which frame the published crops came from, and the Stage I check re-run on frame-exact crops."""
    base = f"{EVAL}/stage2/frame-timing"
    crops = load(root, f"{base}/stage1_look_crops.json")
    rerun = load(root, f"{base}/stage1_look_rerun.json")
    jobs = load(root, f"{base}/sample_jobs.json")
    published = {i["id"]: i for i in load(root, f"{EVAL}/look/results.json")["items"]}
    if {i["id"] for i in crops["items"]} != set(published) or {i["id"] for i in rerun["items"]} != set(published) \
            or any(i["published_sha256"] != published[i["id"]]["crop_sha256"] for i in crops["items"]):
        raise FactError(f"{base} does not cover the published look test crops")
    identical = sum(1 for i in crops["items"] if i["identical"])
    same = sum(1 for i in rerun["items"] if i["same_answer"])
    fast = next(run for run in jobs["runs"] if run["sample_fps"] == 5)
    late = sum(1 for row in fast["rows"] if row["old_offset"] != 0)
    exact = sum(1 for row in fast["rows"] if row["new_offset"] == 0)
    note = "Frame chosen by number (media.frame_at) against the frozen look.crop_frame / server.frame_image -ss seek; see docs/ERRATA.md."
    return [
        Fact("frame.stage1_identical", [Decimal(identical), Decimal(len(crops["items"]))],
             f"{identical} of {len(crops['items'])} Stage I look test crops identical to the frame-exact crop", f"`{base}/stage1_look_crops.json`",
             "`look/FREEZE.json` crop hashes", "Every test frame was a multiple of 30, a real keyframe of these clips. " + note),
        Fact("frame.stage1_rerun_same", [Decimal(same), Decimal(len(rerun["items"]))],
             f"{same} of {len(rerun['items'])} answers unchanged when look-v2 is re-run on the frame-exact crops", f"`{base}/stage1_look_rerun.json`",
             f"`look/FREEZE.json` model, prompt and decoding; {rerun['meta']['threads']} threads instead of {rerun['meta']['threads_published_run']}",
             "Resident CPU worker (scripts/look_worker.py)."),
        Fact("frame.sample_5fps_late", [Decimal(late), Decimal(len(fast["rows"])), Decimal(exact)],
             f"{late} of {len(fast['rows'])} evidence frames and crops were late before the fix, {exact} show the detector's frame now "
             f"(a job on the warehouse-1 sample at 5 frames/s)", f"`{base}/sample_jobs.json`", "Fast search settings at sample_fps 5 (a sensitivity setting)",
             "At the shipped 1 frame/s every sampled frame of these clips is a keyframe. " + note),
    ]


def drafting(root: Path) -> list:
    audit = load(root, f"{EVAL}/generation/independent-audit.json")
    source = f"`{EVAL}/generation/independent-audit.json`"
    setting = "`generation/FREEZE.json`: Qwen2.5-1.5B Q4_K_M, the earlier text-only prompt (replaced by draft-v2 on 2026-10-20)"
    pair = lambda a, b: [Decimal(a), Decimal(b)]
    return [
        Fact("gen.runs_drafts", pair(audit["runs"], audit["candidate_drafts"]), f"{audit['runs']} / {audit['candidate_drafts']} selected runs / drafts", source, setting),
        Fact("gen.checks_passed", pair(audit["automatic_checks_passed"], audit["candidate_drafts"]),
             f"{audit['automatic_checks_passed']} / {audit['candidate_drafts']} raw drafts passing the original automatic checks", source, setting),
        Fact("gen.unsupported", pair(audit["review_factual_addition_failures"], audit["candidate_drafts"]),
             f"{audit['review_factual_addition_failures']} / {audit['candidate_drafts']} drafts with an unsupported factual addition", source, setting,
             "Single rubric-based review against the supplied observations."),
        Fact("gen.observations", pair(audit["supplied_observations_covered"], audit["supplied_observations_total"]),
             f"{audit['supplied_observations_covered']} / {audit['supplied_observations_total']} supplied observations preserved", source, setting),
        Fact("gen.median_s", [dec(audit["generation_total_seconds_median"])], f"{show(audit['generation_total_seconds_median'])} s per draft, end to end (median)",
             source, setting, "Per-call process including model load, under concurrent workload."),
    ]


def baseline(root: Path) -> list:
    results = load(root, f"{EVAL}/results.json")
    spread = load(root, f"{EVAL}/uncertainty.json")
    frozen = load(root, f"{EVAL}/freeze.json")
    setting = (f"`freeze.json`: Grounding DINO tiny `{frozen['settings']['model_revision'][:8]}`, confidence {show(frozen['settings']['confidence'])}, "
               f"{show(frozen['settings']['sample_fps'])} frame/s; {frozen['heldout']} runs frozen before inference")
    return pair_facts("v1", results, f"`{EVAL}/results.json`", setting) + [
        Fact("v1.wall_s", [dec(spread["median_video_wall_s"])], f"{show(spread['median_video_wall_s'])} s per 10 s clip (median of 24)",
             f"`{EVAL}/uncertainty.json`", setting, "Includes model loading; shared workstation.")]


def device(root: Path, configs: dict) -> list:
    """The UGen300 records: benchmark, HEF accuracy, phase timings of a clip and a demo night, the second-process guard."""
    base = f"{EVAL}/stage2/device"
    label = "UGen300 over USB at 0.9 A (reduced-performance mode)"
    bench = {name: load(root, f"{base}/bench/bench-{name}.json") for name in ("o0", "o2s", "o2s-phases")}
    clip, night, held = (load(root, f"{base}/{name}") for name in ("clip/clip-summary.json", "night/night-summary.json", "held-guard.json"))
    for name, record in (("clip", clip), ("night", night), ("held-guard", held)):
        if record.get("conditions") != label:
            raise FactError(f"{base}: the {name} record is not labelled {label!r}")
    if any(b["hailort_version"] != "5.3.2" for b in bench.values()):
        raise FactError(f"{base}/bench: a benchmark ran on another HailoRT release")
    o2s_sha = bench["o2s"]["hefs"]["detector"]["sha256"]
    if clip["hefs"]["detector"]["sha256"] != o2s_sha or load(root, f"{base}/hef-o2s/device_run.json")["hef_sha256"] != o2s_sha:
        raise FactError(f"{base}: the clip run and the HEF records name different detector HEFs")
    setting = f"{label}; HailoRT 5.3.2; detector HEF o2s `{o2s_sha[:12]}`"
    if bench["o2s-phases"]["hefs"]["detector"]["sha256"] != o2s_sha:
        raise FactError(f"{base}/bench/bench-o2s-phases.json: not HEF o2s")
    bench_source = f"`{base}/bench/` (three runs: `bench-o0.json`, `bench-o2s.json`, `bench-o2s-phases.json`)"
    bench_setting = f"{label}; HailoRT 5.3.2; HEFs o0 and o2s, confidence {show(bench['o2s']['settings']['confidence'])}"
    span = lambda values: [min(values), max(values)]
    fps = lambda batch: span([dec(run["fps"]) for b in bench.values() for run in b["detector"] if run["batch_size"] == batch])
    load_s = span([dec(b["load_s"]["vlm"]) for b in bench.values()])
    checks = [b["vlm"]["visual_check"] for b in bench.values()]
    speed = span([dec(c["ttft_s"]) for c in checks]) + span([dec(c["tokens_per_s"]) for c in checks])
    same = span([dec(b["concurrent"]["same_process"]["detector"]["fps"]) for b in bench.values()])
    if bench["o2s-phases"]["concurrent"]["second_process"].get("device_held_by_this_process") is not True:
        raise FactError(f"{base}/bench/bench-o2s-phases.json: the second-process run is not the expected refusal")
    stage1 = load(root, f"{base}/hef-o2s/stage1_device_eval.json")
    scored = load(root, f"{EVAL}/compact/v1/evaluation_fps1.json")
    if (stage1["n_scored_runs"], stage1["n_scored_frames"]) != (scored["n_scored_runs"], scored["n_scored_frames"]):
        raise FactError(f"{base}/hef-o2s/stage1_device_eval.json: not the scorable Stage I runs and frames of the ONNX scores")
    snr = min(dec(output["snr_db"]) for output in load(root, f"{base}/hef-o2s/acceptance.json")["outputs"])
    phases = clip["schedule"]["phases"]
    clip_values = [dec(phases[name]["seconds"]) for name in ("detection", "visual_check", "draft")] + [dec(clip["schedule"]["total_s"])]
    waits = [dec(v["max_s"]) for k, v in clip["poll_latency"].items() if k in ("visual_check", "draft")]
    totals = night["phase_totals"]
    if not night["phases_never_interleaved"] or night["exit_code"] != 0:
        raise FactError(f"{base}/night/night-summary.json: the night did not finish in phases")
    night_values = [Decimal(night["files_done"]), dec(night["footage_s"]), Decimal(night["candidates"])]
    night_phases = [dec(totals[name]["seconds"]) for name in ("detection", "visual_check", "draft")] + [dec(night["wall_s"])]
    events = [event for path in sorted((root / base / "night" / "jobs").glob("*.json"))
              for event in load(root, path.relative_to(root).as_posix())["result"]["events"]]
    if len(events) != night["candidates"]:
        raise FactError(f"{base}/night/jobs: {len(events)} candidates, but the night summary has {night['candidates']}")
    accepted = sum(event.get("generation_method") == "ugen300-qwen2-vl-draft" for event in events)
    second = held["second_process"]
    clip_source, night_source = f"`{base}/clip/clip-summary.json`", f"`{base}/night/night-summary.json`"
    facts = [
        Fact("device.detector_fps_b1", fps(1), f"{show(fps(1)[0], 1)}–{show(fps(1)[1], 1)} FPS at batch 1 through TraceBrief's detector "
             "(letterboxed frames in, source-pixel boxes out, HailoRT's host NMS included)", bench_source, bench_setting,
             "`hailortcli run2` gave about 115 FPS for the same HEFs in our build check; batch 1 here is one frame per call."),
        Fact("device.detector_fps_b8", fps(8), f"{show(fps(8)[0], 1)}–{show(fps(8)[1], 1)} FPS at batch 8 (the server's default)",
             bench_source, bench_setting),
        Fact("device.vlm_load_s", load_s, f"{show(load_s[0], 1)}–{show(load_s[1], 1)} s to load Qwen2-VL-2B (3.26 GB HEF)", bench_source,
             bench_setting, "Hashing the HEF adds about 7 s before it."),
        Fact("device.vlm_speed", speed, f"{show(speed[0], 2)}–{show(speed[1], 2)} s to first token and {show(speed[2], 2)}–"
             f"{show(speed[3], 2)} tokens/s for one visual check", bench_source, bench_setting,
             "Hailo publishes 1.02 s and 7.04 tokens/s for this HEF on Hailo-10H."),
        Fact("device.same_process_fps", same, f"{show(same[0], 2)}–{show(same[1], 2)} FPS for the detector while the VLM generates "
             "in the same process", bench_source, bench_setting,
             "The genai binding holds the GIL while it reads tokens; the VLM kept its speed. A second process cannot open the device "
             "(`bench-o2s-phases.json`)."),
        *pair_facts("device", stage1, f"`{base}/hef-o2s/stage1_device_eval.json`", setting),
        Fact("device.snr_min", [snr], f"{show(snr, 1)} dB lowest per-head SNR, full precision against INT8, on the 64 acceptance frames",
             f"`{base}/hef-o2s/acceptance.json`", "DFC 5.3.0, optimization level 2, 1,024 calibration frames (seed 20261105)",
             "The build script's acceptance gate is 10 dB on every head."),
        Fact("device.clip_phases", clip_values, f"{show(clip_values[0], 1)} s detection, {show(clip_values[1], 1)} s visual check and "
             f"{show(clip_values[2], 1)} s draft, {show(clip_values[3], 1)} s in all, for `{clip['sample']}` "
             f"({phases['visual_check']['candidates']} candidate)", clip_source, setting,
             "Detection includes the host's evidence frames; the models were loaded before the job."),
        Fact("device.clip_switches", [Decimal(clip["model_switches_in_job"])],
             f"{clip['model_switches_in_job']} switch between the detector and the VLM in that job", clip_source, setting),
        Fact("device.poll_wait_s", [max(waits)], f"{show(max(waits), 1)} s longest wait for a job-status answer while the VLM generated "
             "(server in the same process)", clip_source, setting, "Answers took a few milliseconds during detection."),
        Fact("device.night", night_values, f"{night['files_done']} recordings, {show(night['footage_s'], 0)} s of footage and "
             f"{night['candidates']} candidates in the demo night", night_source,
             f"{label}; `scripts/make_demo_site.py`, drafts {night['drafts']}"),
        Fact("device.night_phases", night_phases, f"{show(night_phases[0], 1)} s detection, {show(night_phases[1], 1)} s visual checks, "
             f"{show(night_phases[2], 1)} s drafts; {show(night_phases[3], 1)} s from start to finish", night_source,
             f"{label}; `scripts/make_demo_site.py`, drafts {night['drafts']}",
             "Every file was detected before the first visual check; the device switched model "
             f"{'once' if night['model_switches'] == 1 else str(night['model_switches']) + ' times'}."),
        Fact("device.night_drafts", [Decimal(accepted), Decimal(len(events))], f"{accepted} of {len(events)} device drafts passed the "
             f"source checks; {len(events) - accepted} replaced by the labeled template", f"`{base}/night/jobs/`", f"{label}; draft-v2 prompt, greedy decoding",
             "No grammar-constrained decoding on the device; the drafts were not audited by hand."),
        Fact("device.held_s", [dec(second["runtime"]["seconds"])], f"{show(second['runtime']['seconds'], 2)} s for a second process to "
             "be refused the device, with the reason", f"`{base}/held-guard.json`", label,
             "HailoRT answers HAILO_LIBUSB_FAILURE (LIBUSB_ERROR_ACCESS) on a Windows host; no HEF is hashed first."),
    ]
    return facts


def host_load(root: Path) -> list:
    """Host load of a 16-camera synthetic night, CPU only against the UGen300 (data/evaluation/stage2/host-load)."""
    base = f"{EVAL}/stage2/host-load"
    cpu, dev = (load(root, f"{base}/runs/{name}/analysis.json") for name in ("cpu-g1-16", "hailo-g1-16"))
    for name, record, backend in (("cpu-g1-16", cpu, "cpu"), ("hailo-g1-16", dev, "hailo")):
        if record["backend"] != backend or record["cameras"] != 16 or record["footage_s"] != 57600:
            raise FactError(f"{base}/runs/{name}: not 16 one-hour recordings on the {backend} backend")
    if cpu["candidates_detected"] != dev["candidates_detected"]:
        raise FactError(f"{base}/runs: the two backends found different numbers of candidates")
    phase = lambda record, name: next(p for p in record["phases"] if p["phase"] == name)
    per = lambda record, name: dec(phase(record, name)["cpu_s"]) / Decimal(phase(record, name)["candidates"])
    wall = lambda record, name: dec(phase(record, name)["wall_s"]) / Decimal(phase(record, name)["candidates"])
    for record in (cpu, dev):
        if any(phase(record, name)["candidates"] != 24 for name in ("visual_check", "draft")):
            raise FactError(f"{base}/runs: the review phases did not measure 24 candidates")
    detection = [dec(phase(cpu, "detection")["wall_s"]), dec(phase(cpu, "detection")["cpu_s"]),
                 dec(phase(dev, "detection")["wall_s"]), dec(phase(dev, "detection")["cpu_s"])]
    review = [per(cpu, "visual_check"), per(dev, "visual_check"), per(cpu, "draft"), per(dev, "draft")]
    walls = [wall(cpu, "visual_check"), wall(cpu, "draft"), wall(dev, "visual_check"), wall(dev, "draft")]
    free = [dec(phase(cpu, "visual_check")["host_free_cpus_avg"]), dec(phase(dev, "visual_check")["host_free_cpus_avg"]),
            dec(phase(cpu, "detection")["host_free_cpus_avg"]), dec(phase(dev, "detection")["host_free_cpus_avg"])]
    nights = load(root, f"{base}/summary.json")["nights"]
    sixteen = lambda run: next(n for n in nights[run] if n["cameras"] == 16 and n["hours_per_camera"] == 1)
    night = [sum(dec(sixteen(run)[step]["wall_s"]) for step in ("detection", "visual_check", "draft")) / 3600
             for run in ("cpu-g1-16", "hailo-g1-16")]
    source = f"`{base}/runs/cpu-g1-16/analysis.json`, `{base}/runs/hailo-g1-16/analysis.json`"
    setting = ("16 one-hour 1080p H.264 recordings looped from the bundled synthetic clips (13 Mbit/s, keyframes 1 s apart), "
               "Fast search at 1 frame/s, drafts overnight; host Intel Core i7-10700 (16 logical CPUs); CPU only in WSL with "
               "software decoding, UGen300 over USB at 0.9 A (reduced-performance mode) from Windows with d3d11va decoding")
    return [
        Fact("hostload.candidates", [Decimal(cpu["candidates_detected"])], f"{cpu['candidates_detected']} candidates in the 16 "
             "camera-hours of synthetic footage, the same on both backends", source, setting,
             "The looped clips hold a candidate pair most of the time; a real site has far fewer."),
        Fact("hostload.detection", detection, f"{show(detection[0], 0)} s and {show(detection[1], 0)} host CPU-seconds on the CPU, "
             f"{show(detection[2], 0)} s and {show(detection[3], 0)} CPU-seconds with the UGen300, to detect all 16 recordings",
             source, setting, "Decoding stays on the host in both; the UGen300 run decoded on the Intel iGPU (d3d11va)."),
        Fact("hostload.review_cpu_s", review, f"{show(review[0], 1)} host CPU-seconds per visual check on the CPU against "
             f"{show(review[1], 2)} with the UGen300; {show(review[2], 1)} against {show(review[3], 2)} per draft",
             source, setting, "24 candidates measured on each backend; the device drafts with the resident VLM."),
        Fact("hostload.review_wall_s", walls, f"{show(walls[0], 1)} s per visual check and {show(walls[1], 1)} s per draft on the "
             f"CPU; {show(walls[2], 1)} s and {show(walls[3], 1)} s on the UGen300", source, setting,
             "At 0.9 A the device is slower per candidate than the CPU."),
        Fact("hostload.free_cpus", free, f"{show(free[0], 1)} logical CPUs idle on average during the CPU visual checks, "
             f"{show(free[1], 1)} during the UGen300's; {show(free[2], 1)} and {show(free[3], 1)} during detection (of 16)",
             source, setting, "Whole Windows host, every process counted (the WSL virtual machine included)."),
        Fact("hostload.night16_h", night, f"{show(night[0], 1)} h on the CPU against {show(night[1], 1)} h with the UGen300 for "
             "16 camera-hours, detection measured and review extrapolated", f"`{base}/summary.json`", setting,
             "At the synthetic density (about 240 candidates per camera-hour) the review phases dominate, and at 0.9 A the device "
             "is slower per candidate; a real site has far fewer candidates."),
    ]


def host_load_3a(root: Path) -> list:
    """The host-load night again at 3 A, both backends on one laptop (data/evaluation/stage2/host-load-3a)."""
    base = f"{EVAL}/stage2/host-load-3a"
    cpu, dev = (load(root, f"{base}/runs/{name}/analysis.json") for name in ("cpu-g1-16", "hailo-g1-16"))
    runs = {name: load(root, f"{base}/runs/{name}/run.json") for name in ("cpu-g1-16", "hailo-g1-16")}
    for name, record, backend in (("cpu-g1-16", cpu, "cpu"), ("hailo-g1-16", dev, "hailo")):
        if record["backend"] != backend or record["cameras"] != 16 or record["footage_s"] != 57600:
            raise FactError(f"{base}/runs/{name}: not 16 one-hour recordings on the {backend} backend")
    if cpu["candidates_detected"] != dev["candidates_detected"]:
        raise FactError(f"{base}/runs: the two backends found different numbers of candidates")
    if runs["cpu-g1-16"]["hwaccel_requested"] != "off" or \
            not runs["hailo-g1-16"]["device"]["hefs"]["detector"]["sha256"].startswith("7d2b22325a0a"):
        raise FactError(f"{base}/runs: not software decoding on the CPU run and detector o2s_max on the device run")
    if {r["host"]["platform"].split("-")[0] for r in runs.values()} != {"Windows"}:
        raise FactError(f"{base}/runs: the two runs were not both made on the Windows host")
    phase = lambda record, name: next(p for p in record["phases"] if p["phase"] == name)
    for record in (cpu, dev):
        if any(phase(record, name)["candidates"] != 24 for name in ("visual_check", "draft")):
            raise FactError(f"{base}/runs: the review phases did not measure 24 candidates")
    per = lambda record, name, key: dec(phase(record, name)[key]) / Decimal(phase(record, name)["candidates"])
    detection = [dec(phase(cpu, "detection")["wall_s"]), dec(phase(cpu, "detection")["cpu_s"]),
                 dec(phase(dev, "detection")["wall_s"]), dec(phase(dev, "detection")["cpu_s"])]
    ratios = [detection[1] / detection[3], detection[0] / detection[2]]
    walls = [per(cpu, "visual_check", "wall_s"), per(cpu, "draft", "wall_s"), per(dev, "visual_check", "wall_s"), per(dev, "draft", "wall_s")]
    review = [per(cpu, "visual_check", "cpu_s"), per(dev, "visual_check", "cpu_s"), per(cpu, "draft", "cpu_s"), per(dev, "draft", "cpu_s")]
    both = [walls[0] + walls[1], walls[2] + walls[3], review[0] + review[2], review[1] + review[3]]
    both.append(both[0] / both[1])
    free = [dec(phase(cpu, "visual_check")["host_free_cpus_avg"]), dec(phase(dev, "visual_check")["host_free_cpus_avg"]),
            dec(phase(cpu, "draft")["host_free_cpus_avg"]), dec(phase(dev, "draft")["host_free_cpus_avg"]),
            dec(phase(cpu, "detection")["host_free_cpus_avg"]), dec(phase(dev, "detection")["host_free_cpus_avg"])]
    generations = load(root, f"{base}/generation_stats.json")
    drafted = {name: {(t["job"], t["id"]) for step in runs[name]["candidate_timings"] if step["step"] == "draft" for t in step["timings"]}
               for name in runs}
    measured = {backend: [g for g in generations if g["backend"] == backend and (g["job"], g["event"]) in drafted[f"{backend}-g1-16"]]
                for backend in ("cpu", "hailo")}
    if any(len(rows) != 24 for rows in measured.values()):
        raise FactError(f"{base}/generation_stats.json: not one generation record for each of the 24 measured drafts")
    mean = lambda rows, key: sum(dec(r[key]) for r in rows) / Decimal(len(rows))
    generation = [mean(measured["hailo"], "generation_seconds"), mean(measured["cpu"], "generation_seconds"),
                  mean(measured["hailo"], "tokens"), mean(measured["cpu"], "completion_tokens")]
    nights = load(root, f"{base}/summary.json")["nights"]
    sixteen = lambda run: next(n for n in nights[run] if n["cameras"] == 16 and n["hours_per_camera"] == 1)
    night = [sum(dec(sixteen(run)[step]["wall_s"]) for step in ("detection", "visual_check", "draft")) / 3600
             for run in ("cpu-g1-16", "hailo-g1-16")]
    source = f"`{base}/runs/cpu-g1-16/analysis.json`, `{base}/runs/hailo-g1-16/analysis.json`"
    setting = ("The same 16 one-hour synthetic recordings (13 Mbit/s, keyframes 1 s apart), Fast search at 1 frame/s, drafts "
               "overnight, as `hostload.*`; both backends on one ASUS Zenbook 14X (Intel Core i7-1260P, 16 logical CPUs), Windows; "
               "CPU only with software decoding; UGen300 on the Thunderbolt 4 USB-C port at 3 A (no reduced-performance warning), "
               "detector o2s_max, d3d11va decoding")
    return [
        Fact("hostload3a.candidates", [Decimal(cpu["candidates_detected"])], f"{cpu['candidates_detected']} candidates in the 16 "
             "camera-hours, the same on both backends and as on the desktop", source, setting,
             "The looped clips hold a candidate pair most of the time; a real site has far fewer."),
        Fact("hostload3a.detection", detection + ratios, f"{show(detection[0], 0)} s and {show(detection[1], 0)} host CPU-seconds "
             f"on the CPU, {show(detection[2], 0)} s and {show(detection[3], 0)} CPU-seconds with the UGen300, to detect every "
             f"recording on the same laptop: {show(ratios[0], 1)} times fewer CPU-seconds, {show(ratios[1], 1)} times faster",
             source, setting, "The phase includes the scan's re-hash of each recording after its detection (both backends) and the "
             "device scan's per-file completion; README gives the split."),
        Fact("hostload3a.review_wall_s", walls, f"{show(walls[0], 1)} s per visual check and {show(walls[1], 1)} s per draft on the "
             f"laptop CPU; {show(walls[2], 1)} s and {show(walls[3], 1)} s on the UGen300", source, setting,
             "24 candidates each. The device checks with look-v2-fast and writes the description in the draft step; the CPU "
             "checks with look-v2, description included."),
        Fact("hostload3a.review_cpu_s", review, f"{show(review[0], 1)} host CPU-seconds per visual check on the laptop CPU against "
             f"{show(review[1], 2)} with the UGen300; {show(review[2], 1)} against {show(review[3], 2)} per draft", source, setting),
        Fact("hostload3a.per_candidate", both, f"{show(both[0], 1)} s per candidate (visual check and draft) on the laptop CPU, "
             f"{show(both[1], 1)} s on the UGen300; {show(both[2], 0)} against {show(both[3], 1)} host CPU-seconds; the UGen300 "
             f"{show(both[4], 1)} times faster", source, setting,
             "Same laptop only: the desktop CPU took 23.4 s per candidate at 0.9 A (`hostload.review_wall_s`)."),
        Fact("hostload3a.draft_generation", generation, f"{show(generation[0], 1)} s to generate a draft on the UGen300 against "
             f"{show(generation[1], 1)} s on the laptop CPU; {show(generation[2], 0)} and {show(generation[3], 0)} tokens",
             f"`{base}/generation_stats.json`", setting, "Means over the 24 measured drafts; generation only, without prompt "
             "preparation or the description. The UGen300 drafts with the Qwen2-VL-2B HEF in text mode, the CPU with "
             "Qwen2.5-1.5B Q4_K_M."),
        Fact("hostload3a.free_cpus", free, f"{show(free[0], 1)} logical CPUs idle on average during the CPU visual checks, "
             f"{show(free[1], 1)} during the UGen300's; {show(free[2], 1)} and {show(free[3], 1)} during the drafts; "
             f"{show(free[4], 1)} and {show(free[5], 1)} during detection (of 16)", source, setting,
             "Whole laptop, every process counted."),
        Fact("hostload3a.night16_h", night, f"{show(night[0], 1)} h on the laptop CPU against {show(night[1], 1)} h with the "
             "UGen300 for 16 camera-hours, detection measured and review extrapolated", f"`{base}/summary.json`", setting,
             "At the synthetic density (about 240 candidates per camera-hour); a real site has far fewer candidates."),
    ]


def quantile(values, q) -> Decimal:
    """Linear interpolation between the closest ranks (numpy's default), as look-agreement/analyze.py computes it."""
    ordered = sorted(dec(v) for v in values)
    position = (len(ordered) - 1) * Decimal(str(q))
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def device_look(root: Path) -> list:
    """The device's look-v2 answers on the 148 Stage I crops against the published CPU answers, and its drafts beside the CPU's."""
    base = f"{EVAL}/stage2/device/look-agreement"
    label = "UGen300 over USB at 0.9 A (reduced-performance mode)"
    meta = load(root, f"{base}/device_meta.json")
    if meta["conditions"] != label or meta["hailort_version"] != "5.3.2":
        raise FactError(f"{base}/device_meta.json: not labelled {label!r} on HailoRT 5.3.2")
    published = {i["id"]: i for i in load(root, f"{EVAL}/look/results.json")["items"]}
    rows = [json.loads(line) for line in (root / base / "device_answers.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    device = {r["id"]: r for r in rows}
    if len(rows) != len(device) or set(device) != set(published) \
            or any(device[k]["crop_sha256"] != published[k]["crop_sha256"] for k in published):
        raise FactError(f"{base}/device_answers.jsonl does not answer each published look test crop once")
    verdict = lambda answer: ("unavailable" if not isinstance(answer, dict) else
                              "confirmed" if answer.get("forklift") == "yes" and answer.get("person") == "yes" else "check-suggested")
    answer = lambda key: device[key].get("answer")
    same = sum(verdict(published[k]["model_answer"]) == verdict(answer(k)) for k in published)
    tp = [k for k in published if published[k]["gold_status"] == "tp"]
    fp = [k for k in published if published[k]["gold_status"] == "fp"]
    tp_confirmed = sum(verdict(answer(k)) == "confirmed" for k in tp)
    fp_flagged = sum(verdict(answer(k)) == "check-suggested" for k in fp)
    labels = sum(isinstance(answer(k), dict) and all(answer(k)[f] == published[k]["visual_label"][f] for f in ("forklift", "person"))
                 for k in published)
    unreadable = sum(not isinstance(answer(k), dict) for k in published)
    # The same crops again after HailoVLM stopped reading at the end of the JSON answer: every answer must be unchanged.
    fixed = {r["id"]: r for r in (json.loads(line) for line in
                                  (root / base / "device_answers_fixed.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())}
    if set(fixed) != set(device) or any(fixed[k].get("answer") != answer(k) or fixed[k]["crop_sha256"] != device[k]["crop_sha256"]
                                        for k in device):
        raise FactError(f"{base}/device_answers_fixed.jsonl: an answer differs from device_answers.jsonl")
    seconds, before = [r["seconds"] for r in fixed.values()], [r["seconds"] for r in rows]
    vlm_sha = meta["hefs"]["vlm"]["sha256"]
    setting = f"{label}; HailoRT 5.3.2; Qwen2-VL-2B HEF `{vlm_sha[:12]}`, look-v2 `{meta['prompt_sha256'][:12]}`, greedy, seed {meta['seed']}"
    source = f"`{base}/device_answers.jsonl` against `{EVAL}/look/results.json`"
    drafts = {name: load(root, f"{base}/{name}_drafts.json")["drafts"] for name in ("device", "cpu")}
    events = load(root, f"{base}/draft_events.json")["events"]
    if any([d["key"] for d in runs] != [e["key"] for e in events] for runs in drafts.values()):
        raise FactError(f"{base}: the device and CPU drafts are not of the same candidates")
    if load(root, f"{base}/device_drafts.json")["hefs"]["vlm"]["sha256"] != vlm_sha:
        raise FactError(f"{base}: the drafts and the visual checks ran on different VLM HEFs")
    accepted = {name: sum(d["audit"]["method"] in ("ugen300-qwen2-vl-draft", "local-qwen-draft") for d in runs) for name, runs in drafts.items()}
    after = load(root, f"{base}/device_drafts_fixed.json")["drafts"]
    if [d["audit"]["method"] for d in after] != [d["audit"]["method"] for d in drafts["device"]]:
        raise FactError(f"{base}/device_drafts_fixed.json: a draft was accepted or rejected differently after the stream fix")
    draft_s = median([d["audit"]["model_output"]["generation_seconds"] for d in after])
    return [
        Fact("device.look_same_verdict", [Decimal(same), Decimal(len(published))],
             f"{same} of {len(published)} Stage I test crops given the same verdict on the device as in the published CPU run",
             source, setting, f"Verdicts: confirmed, check suggested, or unreadable. Device answers unreadable: {unreadable}. "
             "The device runs Hailo's compiled Qwen2-VL-2B on a padded 336×336 frame, the CPU the Q4_K_M GGUF."),
        Fact("device.look_tp_confirmed", [Decimal(tp_confirmed), Decimal(len(tp))],
             f"{tp_confirmed} of {len(tp)} crops of annotation-matched pairs confirmed with the device answers", source, setting,
             "The Stage I measure (`look.tp_confirmed`) recomputed with the device's answers."),
        Fact("device.look_fp_flagged", [Decimal(fp_flagged), Decimal(len(fp))],
             f"{fp_flagged} of {len(fp)} crops of unmatched (gold-FP) pairs flagged with the device answers", source, setting,
             "All gold-FP crops show a real person and forklift; they are box-localization misses."),
        Fact("device.look_agreement_both", [Decimal(labels), Decimal(len(published))],
             f"{labels} of {len(published)} crops agree with the visual labels on both fields with the device answers",
             f"{source}, `{EVAL}/look/test_labels.json`", setting, "Visual labels: one labeling pass over contact sheets."),
        Fact("device.look_seconds", [median(seconds), quantile(seconds, "0.95"), median(before), quantile(before, "0.95")],
             f"{show(median(seconds), 1)} s per crop (median) and {show(quantile(seconds, '0.95'), 1)} s at the 95th percentile on the device; "
             f"{show(median(before), 1)} s and {show(quantile(before, '0.95'), 1)} s while it still read the reply to the token limit",
             f"`{base}/device_answers_fixed.jsonl`, `{base}/device_answers.jsonl`", setting,
             "Generation only, the VLM resident. Since 2026-11-06 HailoVLM leaves the stream at the end of the JSON answer; "
             "the same 148 answers. The published CPU run's median is `look.median_s`."),
        Fact("device.draft_accepted", [Decimal(accepted["device"]), Decimal(len(events)), Decimal(accepted["cpu"]), Decimal(len(events))],
             f"{accepted['device']} of {len(events)} device drafts passed the source checks, against {accepted['cpu']} of {len(events)} "
             f"CPU drafts of the same candidates; {show(draft_s, 1)} s per device draft (median)",
             f"`{base}/device_drafts.json`, `{base}/cpu_drafts.json` (time: `device_drafts_fixed.json`)",
             f"{label}; draft-v2 with the device format hint (draft-v2-device), greedy; "
             "CPU: Qwen2.5-1.5B Q4_K_M with the JSON grammar, 4 threads", "Candidates fixed in `draft_events.json` before any device draft."),
    ]


def device_llm(root: Path) -> list:
    """Drafting with the Qwen2.5-1.5B-Instruct HEF instead of the VLM in text-only mode (pre-registered), and the demo night again."""
    base = f"{EVAL}/stage2/device/draft-llm"
    label = "UGen300 over USB at 0.9 A (reduced-performance mode)"
    prereg = load(root, f"{base}/PREREG.json")
    runs = {name: load(root, f"{base}/{name}.json") for name in ("llm_drafts", "llm_switch", "llm_drafts_device1_selection",
                                                                  "llm_drafts_device2_selection")}
    for name, record in runs.items():
        if record["conditions"] != label or record["hailort_version"] != "5.3.2" or record["hefs"]["llm"]["sha256"] != prereg["model"]["sha256"]:
            raise FactError(f"{base}/{name}.json: not the pre-registered LLM HEF at {label!r} on HailoRT 5.3.2")
    record = runs["llm_drafts"]
    events = load(root, f"{EVAL}/stage2/device/look-agreement/draft_events.json")["events"]
    if [d["key"] for d in record["drafts"]] != [e["key"] for e in events] or record["format"] != "draft-v2-device":
        raise FactError(f"{base}/llm_drafts.json: not draft-v2-device on the 20 candidates of draft_events.json")
    split = {e["key"]: e["split"] for e in events}
    passed = [d["key"] for d in record["drafts"] if d["audit"]["method"] == "ugen300-qwen2.5-draft"]
    held = sum(split[key] == "held-out" for key in passed)
    seconds = median([d["audit"]["seconds"] for d in record["drafts"]])
    speed = median([d["audit"]["model_output"]["tokens_per_s"] for d in record["drafts"]])
    hints = {name: sum(d["audit"]["method"] == "ugen300-qwen2.5-draft" for d in runs[f"llm_drafts_{name}_selection"]["drafts"])
             for name in ("device1", "device2")}
    cycles = [c for r in runs.values() for c in r["cycles"]]
    to_llm = median([c["vlm_release_s"] + c["llm_load_s"] for c in cycles if "llm_load_s" in c])
    # Swaps back: the VLM loaded again after the LLM was released, in the driver runs and the probes that had an LLM.
    probes = {name: load(root, f"{base}/swapback_{name}.json") for name in ("no_draft", "no_detector", "settle10", "no_llm")}
    after_llm = [p for p in probes.values() if p["variant"].get("llm", True)]
    back = [("vlm_load_s" in c) for c in cycles if "llm_release_s" in c] + [p["swap_back"] == "ok" for p in after_llm]
    failed = back.count(False)
    if probes["no_llm"]["swap_back"] != "ok":
        raise FactError(f"{base}/swapback_no_llm.json: the VLM did not load again without the LLM either")
    setting = (f"{label}; HailoRT 5.3.2; Qwen2.5-1.5B-Instruct HEF `{prereg['model']['sha256'][:12]}`, draft-v2-device, greedy, seed 19, "
               "frequency_penalty 1.0, 320 tokens")
    source = f"`{base}/llm_drafts.json`"
    night = load(root, f"{base}/night/night-summary.json")
    if night["conditions"] != label or not night["phases_never_interleaved"] or night["exit_code"] != 0:
        raise FactError(f"{base}/night/night-summary.json: the night did not finish in phases at {label!r}")
    totals = night["phase_totals"]
    night_values = [dec(totals[name]["seconds"]) for name in ("detection", "visual_check", "draft")] + [dec(night["wall_s"])]
    return [
        Fact("device.llm_draft_accepted", [Decimal(len(passed)), Decimal(len(events)), Decimal(held), Decimal(sum(v == "held-out" for v in split.values()))],
             f"{len(passed)} of {len(events)} drafts passed the source checks ({held} of {sum(v == 'held-out' for v in split.values())} "
             "held out), drafted by the Qwen2.5-1.5B HEF", source, setting,
             f"Rule fixed in `PREREG.json` before the first draft: adopt only with at least 8 of 10 held out (the VLM's). The two stricter "
             f"hints passed {hints['device1']} and {hints['device2']} of 10 on the selection half."),
        Fact("device.llm_draft_seconds", [seconds, speed], f"{show(seconds, 1)} s per draft (median) at {show(speed, 2)} tokens/s",
             source, setting, "The VLM in text-only mode: 41.9 s (`device.draft_accepted`)."),
        Fact("device.llm_swap", [to_llm, Decimal(failed), Decimal(len(back))],
             f"{show(to_llm, 1)} s to release the VLM and load the LLM (median); the VLM failed to load again after the LLM in {failed} "
             f"of {len(back)} swaps back", f"`{base}/llm_*.json`, `{base}/swapback_*.json`", setting,
             "Each failure: HAILO_COMMUNICATION_CLOSED while the VLM HEF was sent, then LIBUSB_ERROR_IO, and the device re-enumerated; "
             "with or without the detector, a draft or a 10 s pause. Released and loaded again with no LLM between, the VLM loaded."),
        Fact("device.night_rerun_phases", night_values, f"{show(night_values[0], 1)} s detection, {show(night_values[1], 1)} s visual "
             f"checks, {show(night_values[2], 1)} s drafts; {show(night_values[3], 1)} s from start to finish",
             f"`{base}/night/night-summary.json`", f"{label}; `scripts/make_demo_site.py`, drafts {night['drafts']}; VLM drafts (kept)",
             "The demo night again on 2026-11-06 with the configuration the rule kept; the same nine recordings byte for byte."),
    ]


def device_look_fast(root: Path) -> list:
    """look-v2-fast on the device (pre-registered): a two-word verdict first, the description only when needed."""
    base = f"{EVAL}/stage2/device/look-fast"
    label = "UGen300 over USB at 0.9 A (reduced-performance mode)"
    meta = load(root, f"{base}/test/meta.json")
    if meta["conditions"] != label or meta["hailort_version"] != "5.3.2" or meta["split"] != "test":
        raise FactError(f"{base}/test/meta.json: not the test run at {label!r} on HailoRT 5.3.2")
    rows = [json.loads(line) for line in (root / base / "test" / "answers.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    fast = {r["id"]: r for r in rows if r["mode"] == "look-v2-fast"}
    described = {r["id"]: r for r in rows if r["mode"] == "describe"}
    reference = {r["id"]: r for r in (json.loads(line) for line in (root / f"{EVAL}/stage2/device/look-agreement/device_answers_fixed.jsonl")
                                     .read_text(encoding="utf-8").splitlines() if line.strip())}
    labels = load(root, f"{EVAL}/look/test_labels.json")["labels"]
    if set(fast) != set(reference) or set(described) != set(reference) or set(labels) != set(reference) \
            or any(fast[k]["crop_sha256"] != reference[k]["crop_sha256"] for k in reference):
        raise FactError(f"{base}/test/answers.jsonl does not answer each Stage I test crop once in each mode")
    same = sum(fast[k]["verdict"] == reference[k]["verdict"] for k in reference)
    both = lambda row, k: "answer" in row and all(row["answer"][f] == labels[k][f] for f in ("forklift", "person"))
    agree, agree_v2 = sum(both(fast[k], k) for k in reference), sum(both(reference[k], k) for k in reference)
    seconds = [fast[k]["seconds"] for k in reference]
    describe_s = [described[k]["seconds"] for k in reference]
    v2_s = median([reference[k]["seconds"] for k in reference])
    prereg = load(root, f"{base}/PREREG.json")
    setting = (f"{label}; HailoRT 5.3.2; Qwen2-VL-2B HEF `{meta['hefs']['vlm']['sha256'][:12]}`, look-v2-fast "
               f"`{meta['prompts']['look-v2-fast']['sha256'][:12]}` ({meta['prompts']['look-v2-fast']['max_generated_tokens']} tokens), greedy, seed {meta['seed']}")
    source = f"`{base}/test/answers.jsonl` against `{EVAL}/stage2/device/look-agreement/device_answers_fixed.jsonl`"
    night = load(root, f"{base}/night/night-summary.json")
    if night["conditions"] != label or not night["phases_never_interleaved"] or night["exit_code"] != 0:
        raise FactError(f"{base}/night/night-summary.json: the night did not finish in phases at {label!r}")
    totals = night["phase_totals"]
    night_values = [dec(totals[name]["seconds"]) for name in ("detection", "visual_check", "draft")] + [dec(night["wall_s"])]
    return [
        Fact("device.fast_same_verdict", [Decimal(same), Decimal(len(reference))],
             f"{same} of {len(reference)} Stage I test crops given the same verdict by look-v2-fast as by look-v2 on the device",
             source, setting, f"Adoption rule fixed in `PREREG.json` before any fast answer: {'; '.join(prereg['test']['adopt_if_all'])}. "
             "The prompt was chosen among five variants on 30 dev crops of the look benchmark."),
        Fact("device.fast_agreement_both", [Decimal(agree), Decimal(len(reference)), Decimal(agree_v2)],
             f"{agree} of {len(reference)} crops agree with the visual labels on both fields with look-v2-fast ({agree_v2} with look-v2)",
             f"{source}, `{EVAL}/look/test_labels.json`", setting),
        Fact("device.fast_seconds", [median(seconds), quantile(seconds, "0.95"), v2_s],
             f"{show(median(seconds), 1)} s per crop (median) and {show(quantile(seconds, '0.95'), 1)} s at the 95th percentile for the "
             f"look-v2-fast verdict, against {show(v2_s, 1)} s for look-v2", source, setting,
             "Generation only, the VLM resident; about 2.5 s of it is the time to first token (image and prompt prefill)."),
        Fact("device.describe_seconds", [median(describe_s), quantile(describe_s, "0.95")],
             f"{show(median(describe_s), 1)} s (median) and {show(quantile(describe_s, '0.95'), 1)} s at the 95th percentile to write a "
             "description afterwards, with look-v2's description request alone", f"`{base}/test/answers.jsonl`",
             f"{label}; `{meta['prompts']['describe']['sha256'][:12]}`, {meta['prompts']['describe']['max_generated_tokens']} tokens, "
             "reading stopped at the end of the first sentence", "Paid only for a candidate that is drafted or opened."),
        Fact("device.fast_night_phases", night_values, f"{show(night_values[0], 1)} s detection, {show(night_values[1], 1)} s visual "
             f"checks, {show(night_values[2], 1)} s drafts with their descriptions; {show(night_values[3], 1)} s from start to finish",
             f"`{base}/night/night-summary.json`", f"{label}; `scripts/make_demo_site.py`, drafts {night['drafts']}; look-v2-fast",
             "The demo night again with look-v2-fast; the same nine recordings."),
    ]


def device_zenbook(root: Path) -> list:
    """The same device records on a 3 A USB-C port (Zenbook 14X, Thunderbolt 4), next to the 0.9 A ones above."""
    base = f"{EVAL}/stage2/device/zenbook-3a"
    label = "UGen300 on the Thunderbolt 4 USB-C port of an ASUS Zenbook 14X (i7-1260P), AC power; no reduced-performance warning (3 A)"
    bench = load(root, f"{base}/bench.json")
    if bench["hailort_version"] != "5.3.2" or not bench["hefs"]["detector"]["sha256"].startswith("87597f869386") \
            or not bench["hefs"]["vlm"]["sha256"].startswith("7b2a8ee15269"):
        raise FactError(f"{base}/bench.json: not HEF o2s and the Qwen2-VL-2B HEF on HailoRT 5.3.2")
    b1, b8 = (next(d for d in bench["detector"] if d["batch_size"] == size) for size in (1, 8))
    check, draft = bench["vlm"]["visual_check"], bench["vlm"]["draft"]
    look = load(root, f"{base}/look_fast_results.json")
    if look["conditions"] != label:
        raise FactError(f"{base}/look_fast_results.json: not recorded at {label!r}")
    fast, described = look["vs_device_look_v2_0p9A"], look["describe"]
    night = load(root, f"{base}/night/night-summary.json")
    if "Zenbook 14X" not in night["conditions"] or not night["phases_never_interleaved"] or night["exit_code"] != 0:
        raise FactError(f"{base}/night/night-summary.json: the night did not finish in phases on the Zenbook")
    totals = night["phase_totals"]
    night_values = [dec(totals[name]["seconds"]) for name in ("detection", "visual_check", "draft")] + [dec(night["wall_s"])]
    setting = f"{label}; HailoRT 5.3.2, firmware 5.3.2; HEFs `87597f869386` (detector o2s) and `7b2a8ee15269` (Qwen2-VL-2B)"
    return [
        Fact("device3a.detector_fps", [dec(b1["fps"]), dec(b8["fps"]), Decimal(b8["detections"])],
             f"{show(dec(b1['fps']), 1)} FPS one frame at a time and {show(dec(b8['fps']), 1)} FPS in batches of eight through "
             f"`HailoDetector`, host NMS included, with {b8['detections']} detections on the same frames as at 0.9 A",
             f"`{base}/bench.json`", setting, f"{b8['frames']} letterboxed frames of `warehouse-1`."),
        Fact("device3a.vlm_speed", [dec(check["ttft_s"]), dec(check["tokens_per_s"]), dec(draft["tokens_per_s"]), dec(bench["load_s"]["vlm"])],
             f"{show(dec(check['ttft_s']), 2)} s to first token and {show(dec(check['tokens_per_s']), 2)} tokens/s for a look-v2 check, "
             f"{show(dec(draft['tokens_per_s']), 2)} tokens/s for a draft; {show(dec(bench['load_s']['vlm']), 1)} s to load the VLM",
             f"`{base}/bench.json`", setting, "Hailo publishes 1.02 s and 7.04 tokens/s for this HEF."),
        Fact("device3a.fast_same_verdict", [Decimal(fast["verdict_agreement"]), Decimal(fast["items"]), Decimal(look["identical_raw_text_to_0p9A"])],
             f"{fast['verdict_agreement']} of {fast['items']} Stage I test crops given the same look-v2-fast verdict as device look-v2; "
             f"{look['identical_raw_text_to_0p9A']} answers byte-identical to the 0.9 A run",
             f"`{base}/look_fast_answers.jsonl`, `{base}/look_fast_results.json`", setting),
        Fact("device3a.fast_seconds", [dec(fast["seconds_median"]), dec(fast["seconds_p95"]), dec(fast["ttft_median"]), dec(described["seconds_median"])],
             f"{show(dec(fast['seconds_median']), 2)} s per crop (median), {show(dec(fast['seconds_p95']), 2)} s at the 95th percentile, "
             f"{show(dec(fast['ttft_median']), 2)} s of it to the first token; {show(dec(described['seconds_median']), 2)} s (median) "
             "for a description", f"`{base}/look_fast_results.json`", setting, "Generation only, the VLM resident."),
        Fact("device3a.night_phases", night_values, f"{show(night_values[0], 1)} s detection, {show(night_values[1], 1)} s visual "
             f"checks, {show(night_values[2], 1)} s drafts with their descriptions; {show(night_values[3], 1)} s from start to finish",
             f"`{base}/night/night-summary.json`", f"{label}; `scripts/make_demo_site.py`, drafts {night['drafts']}; look-v2-fast; "
             "four CPUs", "The same nine recordings as the 0.9 A nights."),
    ]


def device_o2s_max(root: Path) -> list:
    """Detector build o2s_max (the o2s weights compiled at optimization level max) against o2s at 3 A, and device
    look-v2-fast on the look benchmark's natural test candidates."""
    base = f"{EVAL}/stage2/device/o2s-max"
    label = "UGen300 on the Thunderbolt 4 USB-C port of an ASUS Zenbook 14X (i7-1260P), AC power; no reduced-performance warning (3 A)"
    o2s_sha, max_sha = "87597f869386091b5bcdeddf0b2cb43e32ae3914be07969b3b8e96c72128053e", \
        "7d2b22325a0aee2f12c5bd03958bf208177fd0f38fa67375fc068c840a4832e3"
    compiled = load(root, f"{base}/compile/o2s_max_compile_record.json")
    if compiled["sha256"] != max_sha or compiled["extra_script"] != ["performance_param(compiler_optimization_level=max)"]:
        raise FactError(f"{base}/compile/o2s_max_compile_record.json: not HEF {max_sha[:12]} compiled at level max")
    profiles = {name: load(root, f"{base}/compile/{name}_profile_summary.json") for name in ("o2s_recompile", "o2s_max")}
    layers = {name: sum(c["layers"] for c in p["per_context"]) for name, p in profiles.items()}
    if layers["o2s_recompile"] != layers["o2s_max"] or any(p["contexts"] != len(p["per_context"]) for p in profiles.values()):
        raise FactError(f"{base}/compile/*_profile_summary.json: the two builds do not partition the same layers")
    lcu = {name: [dec(c["lcu_util"]) * 100 for c in p["per_context"]] for name, p in profiles.items()}
    benches = {name: load(root, f"{base}/bench/bench_{name}.json") for name in ("o2s", "o2s_max")}
    for name, sha in (("o2s", o2s_sha), ("o2s_max", max_sha)):
        if benches[name]["hefs"]["detector"]["sha256"] != sha or benches[name]["hailort_version"] != "5.3.2":
            raise FactError(f"{base}/bench/bench_{name}.json: not detector HEF {sha[:12]} on HailoRT 5.3.2")
    rate = {name: {d["batch_size"]: d for d in b["detector"]} for name, b in benches.items()}
    detections = {d["detections"] for r in rate.values() for d in r.values()}
    if len(detections) != 1:
        raise FactError(f"{base}/bench/bench_*.json: the two HEFs or batch sizes returned different detection counts")
    runs = {name: load(root, f"{base}/detect/{name}/device_run.json") for name in ("o2s", "o2s_max")}
    if runs["o2s"]["hef_sha256"] != o2s_sha or runs["o2s_max"]["hef_sha256"] != max_sha \
            or runs["o2s"]["sets"].keys() != runs["o2s_max"]["sets"].keys():
        raise FactError(f"{base}/detect/*/device_run.json: not o2s and o2s_max on the same frame sets")
    frames = identical = boxes = 0
    for name in runs["o2s"]["sets"]:
        a, b = (load(root, f"{base}/detect/{hef}/{name}_device_detections.json") for hef in ("o2s", "o2s_max"))
        if len(a) != len(b) or len(a) != runs["o2s"]["sets"][name]["frames"]:
            raise FactError(f"{base}/detect/*/{name}_device_detections.json: frame counts differ")
        frames += len(a)
        identical += sum(x == y for x, y in zip(a, b))
        boxes += sum(len(x) for x in b)
    setting = f"{label}; HailoRT 5.3.2, firmware 5.3.2; detector HEFs `{o2s_sha[:12]}` (o2s) and `{max_sha[:12]}` (o2s_max)"

    # hailortcli run2: two alternating rounds per HEF and batch size; the summary FPS each run wrote, averaged over the rounds.
    run2_hefs = {"o2s": "yolox_s_warehouse_v4_o2s", "o2s_max": "yolox_s_warehouse_v4_o2s_max", "tiny": "yolox_tiny_warehouse_o0"}
    run2 = {}
    for name, stem in run2_hefs.items():
        for batch in (1, 8):
            fps = []
            for round_ in (1, 2):
                record = load(root, f"{base}/run2/{stem}-b{batch}-r{round_}.json")
                group = record["network_groups"]
                if len(group) != 1 or not group[0]["full_hef_path"].endswith(f"\\{stem}.hef") \
                        or record["inference_mode"] != "full_async" or record["time_to_run"] != "20.00 seconds":
                    raise FactError(f"{base}/run2/{stem}-b{batch}-r{round_}.json: not a 20 s full_async run of {stem}.hef")
                fps.append(dec(group[0]["FPS"]))
            run2[name, batch] = sum(fps) / len(fps)
    run2_values = [run2[n, b] for n in ("o2s_max", "o2s", "tiny") for b in (1, 8)]

    night = load(root, f"{base}/night/night-summary.json")
    before = load(root, f"{EVAL}/stage2/device/zenbook-3a/night/night-summary.json")
    for record, sha, folder in ((night, max_sha, f"{base}/night"), (before, o2s_sha, f"{EVAL}/stage2/device/zenbook-3a/night")):
        jobs = sorted((root / folder / "jobs").glob("*.json"))
        if "Zenbook 14X" not in record["conditions"] or not record["phases_never_interleaved"] or record["exit_code"] != 0 or not jobs \
                or any(load(root, p.relative_to(root).as_posix())["result"]["device"]["hefs"]["detector"]["sha256"] != sha for p in jobs):
            raise FactError(f"{folder}: not a finished phased night on the Zenbook with every job on detector HEF {sha[:12]}")
    if (night["files_done"], night["candidates"], night["verdicts"]) != (before["files_done"], before["candidates"], before["verdicts"]):
        raise FactError(f"{base}/night/night-summary.json: not the same files, candidates and verdicts as the o2s night")
    night_values = [dec(r[key]) if key == "wall_s" else dec(r["phase_totals"]["detection"]["seconds"])
                    for r in (night, before) for key in ("detection", "wall_s")]

    bench = f"{EVAL}/stage2/device/look-fast-bench-3a"
    meta = load(root, f"{bench}/meta.json")
    reference = load(root, f"{EVAL}/stage2/device/zenbook-3a/look_fast_meta.json")
    if meta["hailort_version"] != "5.3.2" or meta["prompts"]["verdict"]["sha256"] != reference["prompts"]["look-v2-fast"]["sha256"] \
            or meta["identity"]["devices"] != benches["o2s"]["device"]["devices"] or meta["preproc"] != "pad_aspect":
        raise FactError(f"{bench}/meta.json: not look-v2-fast on the Zenbook's UGen300 on HailoRT 5.3.2")
    items = {i["item_id"]: i for i in load(root, f"{bench}/items_test.json")["items"]}
    rows = [json.loads(line) for line in (root / bench / "answers.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    verdicts = {r["id"]: r for r in rows if r["mode"] == "verdict"}
    if len(verdicts) != sum(r["mode"] == "verdict" for r in rows) or set(verdicts) != set(items) or len(items) != meta["items"]:
        raise FactError(f"{bench}/answers.jsonl does not answer each look benchmark test crop once")
    natural = [k for k, i in items.items() if i["group"] in ("natural_true", "natural_false")]
    real = [k for k in natural if items[k]["label"] == 1]
    false = [k for k in natural if items[k]["label"] == 0]
    if any(verdicts[k]["verdict"] not in ("confirmed", "check-suggested") for k in natural):
        raise FactError(f"{bench}/answers.jsonl: an unreadable answer among the natural candidates")
    rejected = sum(verdicts[k]["verdict"] == "check-suggested" for k in false)
    kept = sum(verdicts[k]["verdict"] == "confirmed" for k in real)
    seconds = median([verdicts[k]["seconds"] for k in natural])
    return [
        Fact("device3a.max_contexts", [Decimal(profiles["o2s_max"]["contexts"]), Decimal(profiles["o2s_recompile"]["contexts"]),
                                       Decimal(layers["o2s_max"]), min(lcu["o2s_max"]), max(lcu["o2s_max"]), min(lcu["o2s_recompile"]),
                                       max(lcu["o2s_recompile"])],
             f"{profiles['o2s_max']['contexts']} contexts for o2s_max against {profiles['o2s_recompile']['contexts']} for o2s, the same "
             f"{layers['o2s_max']} layers; {show(min(lcu['o2s_max']), 0)}–{show(max(lcu['o2s_max']), 0)}% of each context's layer "
             f"control units in use, against {show(min(lcu['o2s_recompile']), 0)}–{show(max(lcu['o2s_recompile']), 0)}% under the "
             "default 60% ceiling",
             f"`{base}/compile/o2s_max_profile_summary.json`, `{base}/compile/o2s_recompile_profile_summary.json`",
             f"Dataflow Compiler 5.3.0, hailo10h; the o2s optimized HAR compiled again with "
             f"`{compiled['extra_script'][0]}` (HEF `{max_sha[:12]}`)",
             "The o2s profile is of a recompile of the same HAR (same 5 contexts and 13.4 MB, other bytes). 109 layers need 109 layer "
             "control units and the chip has 80, so one context never fits. At level max the partitioner found valid 2-context partitions "
             "and chose 3 as faster by its estimate, as it did for compression-1 and 320-input builds (`compile/`)."),
        Fact("device3a.max_path_fps", [dec(rate["o2s_max"][1]["fps"]), dec(rate["o2s_max"][8]["fps"]), dec(rate["o2s"][1]["fps"]),
                                       dec(rate["o2s"][8]["fps"]), Decimal(detections.pop())],
             f"{show(dec(rate['o2s_max'][1]['fps']), 1)} FPS one frame at a time and {show(dec(rate['o2s_max'][8]['fps']), 1)} FPS in "
             f"batches of eight through `HailoDetector` with o2s_max, against {show(dec(rate['o2s'][1]['fps']), 2)} and "
             f"{show(dec(rate['o2s'][8]['fps']), 2)} with o2s in the same session; {rate['o2s'][8]['detections']} detections with both",
             f"`{base}/bench/bench_o2s_max.json`, `{base}/bench/bench_o2s.json`", setting,
             f"Host NMS included; {rate['o2s'][8]['frames']} letterboxed frames of `warehouse-1`."),
        Fact("device3a.max_identical", [Decimal(identical), Decimal(frames), Decimal(boxes)],
             f"{identical} of {frames} frames with exactly the same detections from o2s_max as from o2s ({boxes} boxes)",
             f"`{base}/detect/o2s_max/*_device_detections.json` against `{base}/detect/o2s/`", f"{setting}; confidence 0.05, NMS IoU 0.45",
             "The 64 acceptance, 100 Stage I, 42 keremberke and 873 LOCO test frames, letterboxed once and fed to both HEFs."),
        Fact("device3a.max_run2_fps", run2_values,
             f"{show(run2_values[0], 1)} FPS one frame at a time and {show(run2_values[1], 1)} FPS in batches of eight on the device alone with o2s_max, "
             f"against {show(run2_values[2], 1)} and {show(run2_values[3], 1)} with o2s ({show(run2_values[4], 1)} and "
             f"{show(run2_values[5], 1)} with the Stage I YOLOX-tiny build, also 3 contexts)",
             f"`{base}/run2/*.json`", f"{label}; HailoRT 5.3.2, firmware 5.3.2; `hailortcli run2 -t 20 set-net <hef> --batch-size N`, "
             "full_async, no host pre- or post-processing",
             "Mean of two rounds run alternately o2s, o2s_max, YOLOX-tiny, using the summary FPS each run wrote; the rounds agree "
             "within 1% (0.9% for YOLOX-tiny at batch 8; the others within 0.2%). The run files name the HEF by path, not by hash."),
        Fact("device3a.max_night_seconds", night_values,
             f"{show(night_values[0], 1)} s detection and {show(night_values[1], 1)} s from start to finish with o2s_max, against "
             f"{show(night_values[2], 1)} s and {show(night_values[3], 1)} s with o2s",
             f"`{base}/night/night-summary.json` against `{EVAL}/stage2/device/zenbook-3a/night/night-summary.json`",
             f"{label}; `scripts/make_demo_site.py`, drafts {night['drafts']}; look-v2-fast; four CPUs; every job record names "
             "its detector HEF",
             f"The same nine recordings, {night['files_done']} files detected, {night['candidates']} candidates, the same verdicts. "
             f"Visual checks {show(dec(night['phase_totals']['visual_check']['seconds']), 1)} s and drafts "
             f"{show(dec(night['phase_totals']['draft']['seconds']), 1)} s with o2s_max; the drafts are most of the night."),
        Fact("device3a.fast_bench", [Decimal(rejected), Decimal(len(false)), pct(rejected, len(false)), Decimal(kept), Decimal(len(real)),
                                     pct(kept, len(real)), seconds],
             f"{rejected} of {len(false)} false candidates rejected ({pct(rejected, len(false)).quantize(Decimal('0.1'), ROUND_HALF_UP)}%) and {kept} of {len(real)} true "
             f"pairs kept ({pct(kept, len(real)).quantize(Decimal('0.1'), ROUND_HALF_UP)}%) by device look-v2-fast; {show(seconds, 2)} s per crop (median)",
             f"`{bench}/answers.jsonl`, `{bench}/items_test.json`",
             f"{label}; HailoRT 5.3.2; Qwen2-VL-2B HEF, look-v2-fast `{meta['prompts']['verdict']['sha256'][:12]}` "
             f"({meta['prompts']['verdict']['max_tokens']} tokens), greedy, seed {meta['prompts']['seed']}",
             f"The {len(natural)} natural detector v4 candidates of the look benchmark's test split (held-out scenes; labels from "
             "annotation IoU); a hard-negative set, not the Stage I crops. Generation only, the VLM resident."),
    ]


ZENBOOK_3A = "UGen300 on the Thunderbolt 4 USB-C port of an ASUS Zenbook 14X (i7-1260P), AC power; no reduced-performance warning (3 A)"
O2S_MAX_SHA = "7d2b22325a0aee2f12c5bd03958bf208177fd0f38fa67375fc068c840a4832e3"


def read_text(path: Path) -> str:
    """A text file written by Windows PowerShell (UTF-16 with a byte-order mark) or by anything else (UTF-8)."""
    data = path.read_bytes()
    return data.decode("utf-16") if data[:2] in (b"\xff\xfe", b"\xfe\xff") else data.decode("utf-8-sig")


def jsonl(root: Path, relative: str) -> list:
    return [json.loads(line) for line in read_text(root / relative).splitlines() if line.strip()]


def soak(root: Path) -> list:
    """Twelve-hour soak of detector o2s_max at 3 A: 72 rounds of hailortcli run2 (data/evaluation/stage2/soak-3a)."""
    base = f"{EVAL}/stage2/soak-3a"
    setup = load(root, f"{base}/settings.json")
    if (setup["command"], setup["seconds_per_round"], setup["batch_size"], setup["detector_hef"], setup["rounds"]) != (
            "hailortcli run2", 540, 8, "yolox_s_warehouse_v4_o2s_max.hef", 72):
        raise FactError(f"{base}/settings.json: not 72 rounds of 540 s run2 of o2s_max at batch 8")
    lines = [line.strip() for line in read_text(root / base / "temps.txt").splitlines() if line.strip()]
    idle, done = re.fullmatch(r"idle (\{.*\})", lines[0]), re.fullmatch(r"DONE (\S+)", lines[-1])
    rounds = [re.fullmatch(r"round (\d+) exit (-?\d+) start (\S+) (\{.*\})", line) for line in lines[1:-1]]
    if not idle or not done or not all(rounds) or [int(m[1]) for m in rounds] != list(range(1, 73)):
        raise FactError(f"{base}/temps.txt: not an idle reading, rounds 1 to 72 and DONE")
    fps = []
    for m in rounds:
        record = load(root, f"{base}/rounds/round-{m[1]}.json")
        group = record["network_groups"]
        if len(group) != 1 or not group[0]["full_hef_path"].endswith("\\yolox_s_warehouse_v4_o2s_max.hef") \
                or record["inference_mode"] != "full_async" or record["time_to_run"] != "540.00 seconds":
            raise FactError(f"{base}/rounds/round-{m[1]}.json: not a 540 s full_async run of o2s_max")
        fps.append(dec(group[0]["FPS"]))
    finished = sum(int(m[2]) == 0 for m in rounds)
    hours = Decimal((datetime.fromisoformat(done[1]) - datetime.fromisoformat(rounds[0][3])).total_seconds()) / 3600
    step = next((i for i in range(1, len(fps)) if fps[i] < median(fps[:i]) * Decimal("0.98")), None)
    if step is None or any(f < median(fps[step + 1:]) * Decimal("0.98") for f in fps[step + 1:]):
        raise FactError(f"{base}/rounds: not one step down in FPS")
    before, after = median(fps[:step]), median(fps[step + 1:])
    temps = [dec(json.loads(m[4])["ts0_temperature"]) for m in rounds]
    idle_t = dec(json.loads(idle[1])["ts0_temperature"])
    setting = (f"{ZENBOOK_3A}; HailoRT 5.3.2, firmware 5.3.2; `hailortcli run2 -t 540 set-net yolox_s_warehouse_v4_o2s_max.hef "
               "--batch-size 8`, 72 rounds back to back (`settings.json`); chip temperature read after each round (`temp_read.py`)")
    step_start, step_end = rounds[step][3][11:16], load(root, f"{base}/rounds/round-{step + 1}.json")["time"][11:16]
    return [
        Fact("soak.rounds", [Decimal(finished), Decimal(len(rounds)), hours],
             f"{finished} of {len(rounds)} rounds finished, {show(hours, 1)} h of continuous detector load from the first start to the "
             "end; every round exited with code 0", f"`{base}/settings.json`, `{base}/temps.txt`, `{base}/rounds/*.json`", setting,
             "One soak, 2026-11-11 to 11-12. The device alone (no host pre- or post-processing, no video, no VLM); not a TraceBrief night."),
        Fact("soak.fps", [before, after, (1 - after / before) * 100],
             f"{show(before, 1)} FPS (median of the rounds before the step), then {show(after, 1)} FPS (median of the rounds after it), "
             f"{show((1 - after / before) * 100, 1)}% lower; one step during round {step + 1} ({step_start}–{step_end}), flat before "
             "and after", f"`{base}/rounds/*.json`", setting,
             f"Rounds 1–{step}: {show(min(fps[:step]), 1)}–{show(max(fps[:step]), 1)} FPS; rounds {step + 2}–72: "
             f"{show(min(fps[step + 1:]), 1)}–{show(max(fps[step + 1:]), 1)} FPS. Cause not known: HailoRT 5.3.2 exposes no clock "
             "reading on this host."),
        Fact("soak.temperature", [max(temps), idle_t, temps[step - 1]],
             f"{show(max(temps), 1)} °C highest chip temperature (sensor ts0, read after each round), from {show(idle_t, 1)} °C idle; "
             f"{show(temps[step - 1], 1)} °C after the last round before the step",
             f"`{base}/temps.txt`", setting,
             "Read through `Device.control.get_chip_temperature()` between rounds, not during them; the second sensor agrees within 0.4 °C."),
    ]


def demo_nights(root: Path) -> list:
    """Back-to-back demo nights on the UGen300 at 3 A, as the batch drivers recorded them (data/evaluation/stage2/demo-nights)."""
    base = f"{EVAL}/stage2/demo-nights"
    batches = {"20261113-demo-rel": 30, "20261113-rel-events": 10, "20261115-rel": 20, "20261117-rel": 10}
    nights = []  # (batch, ok, verified or None, wall_s)
    for batch, count in batches.items():
        lines = [line for line in read_text(root / base / batch / "summary.txt").splitlines() if line.startswith("run ")]
        exits = {int(m[1]): int(m[2]) for m in (re.match(r"run (\d+) exit (-?\d+) ", line) for line in lines)}
        if sorted(exits) != list(range(1, count + 1)) or not read_text(root / base / batch / "summary.txt").rstrip().splitlines()[-1].startswith("DONE"):
            raise FactError(f"{base}/{batch}/summary.txt: not runs 1 to {count} and DONE")
        for i in range(1, count + 1):
            night = load(root, f"{base}/{batch}/run{i}/night-summary.json")
            ok = exits[i] == 0 and night["exit_code"] == 0 and night["candidates"] == 9 and night["files_done"] == 8 \
                and night["phases_never_interleaved"] and "Zenbook 14X" in night["conditions"] and "(3 A)" in night["conditions"]
            verified = None
            if batch != "20261113-demo-rel":
                totals = load(root, f"{base}/{batch}/run{i}/verify.json")["totals"]
                verified = totals["records"] == totals["verified_ok"] == 8 and totals["events"] == 8 and totals["candidates"] == 9 \
                    and totals["layer_problems"] == 0
            nights.append((batch, ok, verified, dec(night["wall_s"])))
    checked = [n for n in nights if n[2] is not None]
    verified_ok = sum(n[1] and n[2] for n in checked)
    all_ok = sum(n[1] for n in nights)
    unverified = len(nights) - len(checked)
    walls = [n[3] for n in nights]
    source = f"`{base}/*/summary.txt`, `{base}/*/run*/night-summary.json`, `{base}/*/run*/verify.json`"
    setting = (f"{ZENBOOK_3A}; detector o2s_max and Qwen2-VL-2B HEF, HailoRT 5.3.2; `scripts/make_demo_site.py` (nine synthetic "
               "recordings, one outside the scan window), drafts overnight, run in phases; each batch driven by one script, a night "
               "after the previous one ended")
    return [
        Fact("demo.verified_nights", [Decimal(verified_ok), Decimal(len(checked))],
             f"{verified_ok} of {len(checked)} demo nights ended with exit 0, 9 candidates, 8 events and 8 of 8 event records "
             "verified; three batches back to back (10, 20 and 10 nights)", source, setting,
             "Batches on 2026-11-13 (22:00–22:51), 11-15 (21:43–23:25) and 11-17 (21:49–22:40), each on the build of that day. "
             "Every run the drivers recorded is counted; there were no other runs in these batches. The 11-15 driver's own summary "
             "lines lack the counts (a path bug, fixed on 11-17); they are read from each run's `verify.json`."),
        Fact("demo.all_nights", [Decimal(all_ok), Decimal(len(nights)), Decimal(unverified)],
             f"{all_ok} of {len(nights)} recorded demo nights finished, {unverified} of them (the first batch) on the build before "
             "event records and their verification existed; every one with exit 0 and the same 9 candidates", source, setting,
             "First batch 2026-11-13 00:05–02:39. Four batches, one demo footage set: this is repeatability of one demo, not "
             "accuracy on new footage."),
        Fact("demo.wall_s", [min(walls), max(walls), median(walls)],
             f"{show(min(walls), 1)}–{show(max(walls), 1)} s per night from start to finish, median {show(median(walls), 1)} s",
             f"`{base}/*/run*/night-summary.json`", setting, "Mostly drafts: about 258 s of each night."),
    ]


def intel_igpu(root: Path) -> list:
    """TraceBrief's detector and visual check on the Zenbook's own Intel CPU and Iris Xe iGPU (OpenVINO), against the UGen300."""
    base = f"{EVAL}/stage2/intel-igpu"
    summary = {r["run"]: r for r in load(root, f"{base}/detector/summary.json")}
    runs = {name: load(root, f"{base}/detector/runs/{name}.json") for name in summary}
    for name, record in runs.items():
        if dec(record["fps"]) != dec(summary[name]["fps"]) or record["logical_cpus"] != 16:
            raise FactError(f"{base}/detector/runs/{name}.json: differs from summary.json or not the Zenbook")
    if runs["ov_gpu_int8-b8"]["device"] != "GPU.0" or runs["ov_gpu_int8-b8"]["batch"] != 8 or runs["ort_cpu4-b1"]["batch"] != 1:
        raise FactError(f"{base}/detector/runs: not the iGPU (GPU.0) at batch 8 and the CPU at batch 1")
    fps = [dec(runs[n]["fps"]) for n in ("ort_cpu4-b1", "ov_cpu_int8-b1", "ov_gpu_int8-b8", "ov_gpu_fp16-b8")]
    agree = summary["ov_gpu_int8-b8"]["agreement"]
    contention = jsonl(root, f"{base}/detector/contention.jsonl")
    ratio = lambda r: dec(r["decode_with_infer_wall_s"]) / dec(r["decode_alone_wall_s"])
    unpaced = [ratio(r) for r in contention if r.get("infer_pace_fps") is None]
    paced = [ratio(r) for r in contention if r.get("infer_pace_fps") == 25.0]
    if len(unpaced) != 4 or len(paced) != 4:
        raise FactError(f"{base}/detector/contention.jsonl: not four clips unpaced and four paced")

    bench = f"{EVAL}/stage2/device/look-fast-bench-3a"
    items = {i["item_id"]: i for i in load(root, f"{bench}/items_test.json")["items"]}
    natural = [k for k, i in items.items() if i["group"] in ("natural_true", "natural_false")]
    device = {r["id"]: r for r in jsonl(root, f"{bench}/answers.jsonl") if r["mode"] == "verdict"}
    device_prompt = load(root, f"{bench}/meta.json")["prompts"]["verdict"]["sha256"]
    arms = {}
    for arm in ("igpu-int8", "igpu-int4", "cpu-int4"):
        meta = load(root, f"{base}/vlm/{arm}/meta.json")
        rows = {r["id"]: r for r in jsonl(root, f"{base}/vlm/{arm}/answers.jsonl") if r["mode"] == "verdict"}
        if meta["prompts"]["verdict"]["sha256"] != device_prompt or set(rows) != set(natural) or meta["items"] != len(natural):
            raise FactError(f"{base}/vlm/{arm}: not look-v2-fast on the look benchmark's natural test candidates")
        arms[arm] = (meta, rows)
    if "Iris" not in arms["igpu-int8"][0]["device_name"] or arms["cpu-int4"][0]["device"] != "CPU":
        raise FactError(f"{base}/vlm/*/meta.json: not the Iris Xe iGPU and the CPU")
    rows8 = arms["igpu-int8"][1]
    same = sum(rows8[k]["verdict"] == device[k]["verdict"] for k in natural)
    real = [k for k in natural if items[k]["label"] == 1]
    false = [k for k in natural if items[k]["label"] == 0]
    kept = sum(rows8[k]["verdict"] == "confirmed" for k in real)
    rejected = sum(rows8[k]["verdict"] == "check-suggested" for k in false)
    seconds = {arm: median(r["seconds"] for r in rows.values()) for arm, (_, rows) in arms.items()}
    ttft8 = median(r["ttft_s"] for r in rows8.values())
    cpu_s = {arm: median(r["host_cpu_s"] for r in rows.values()) for arm, (_, rows) in arms.items()}
    unreadable4 = sum(r["verdict"] not in ("confirmed", "check-suggested") for r in arms["igpu-int4"][1].values())
    det_setting = ("ASUS Zenbook 14X (i7-1260P, Iris Xe, 16 logical CPUs), AC power, Windows 11; detector v4-S (the ONNX model "
                   "the app runs; OpenVINO 2026.4.1 IR, INT8 by NNCF calibrated on warehouse-2/3), 256 pre-letterboxed frames of "
                   "warehouse-1, host NMS included; `detector/i3bench.py`")
    vlm_setting = ("Same Zenbook; Qwen2-VL-2B-Instruct exported by optimum-cli (`--weight-format int8` / `int4`), OpenVINO GenAI "
                   f"2026.4.1, look-v2-fast `{device_prompt[:12]}`, greedy, frame padded and resized to 336 as on the device; "
                   "UGen300 answers from `device/look-fast-bench-3a` (2026-11-10)")
    return [
        Fact("intel.detector_fps", fps,
             f"{show(fps[0], 2)} FPS on the CPU with ONNX Runtime (as the app runs it today), {show(fps[1], 1)} FPS with OpenVINO INT8 "
             f"on the CPU, {show(fps[2], 1)} FPS with OpenVINO INT8 on the Iris Xe iGPU in batches of eight ({show(fps[3], 1)} FP16)",
             f"`{base}/detector/runs/*.json`", det_setting,
             "One run each, 2026-11-14. ONNX Runtime 4 threads, one frame at a time; OpenVINO CPU INT8 one frame at a time. The "
             "UGen300 on the same laptop: `device3a.max_path_fps`. The i7-1260P has no NPU."),
        Fact("intel.int8_boxes", [Decimal(agree["ref_boxes_matched_iou50"]), Decimal(agree["ref_boxes"]), dec(agree["mean_iou_matched"])],
             f"{agree['ref_boxes_matched_iou50']} of {agree['ref_boxes']} ONNX boxes found again by the iGPU INT8 model, mean IoU "
             f"{show(dec(agree['mean_iou_matched']), 3)} (a match needs IoU ≥ 0.5)", f"`{base}/detector/summary.json`", det_setting,
             "Same 256 frames; the reference is the FP32 ONNX model through ONNX Runtime."),
        Fact("intel.decode_contention", [min(unpaced), max(unpaced), min(paced), max(paced)],
             f"{show(min(unpaced), 1)}–{show(max(unpaced), 1)} times longer to decode a recording with d3d11va while the iGPU runs "
             f"the detector unpaced, {show(min(paced), 2)}–{show(max(paced), 2)} times with the detector paced to 25 frames/s",
             f"`{base}/detector/contention.jsonl`", f"{det_setting}; ffmpeg d3d11va on the same iGPU, `detector/contention.py`",
             "Four synthetic ten-minute recordings (H.264 and H.265, keyframes 1 s and 2 s), one run each."),
        Fact("intel.vlm_seconds", [seconds["igpu-int8"], ttft8, seconds["cpu-int4"]],
             f"{show(seconds['igpu-int8'], 2)} s per crop (median) for Qwen2-VL-2B INT8 on the Iris Xe iGPU, {show(ttft8, 2)} s of it "
             f"to the first token; {show(seconds['cpu-int4'], 2)} s with INT4 on the CPU",
             f"`{base}/vlm/*/answers.jsonl`", vlm_setting,
             "The UGen300 took 1.99 s per crop on the same crops (`device3a.fast_bench`, another session). Generation only, the "
             "model loaded; one run per arm."),
        Fact("intel.vlm_host_cpu", [cpu_s["igpu-int8"], cpu_s["cpu-int4"]],
             f"{show(cpu_s['igpu-int8'], 1)} host CPU-seconds per crop (median) on the iGPU, {show(cpu_s['cpu-int4'], 1)} on the CPU",
             f"`{base}/vlm/*/answers.jsonl`", vlm_setting, "Process user + system time across each call (psutil)."),
        Fact("intel.vlm_agreement", [Decimal(same), Decimal(len(natural)), Decimal(kept), Decimal(len(real)), Decimal(rejected), Decimal(len(false))],
             f"{same} of {len(natural)} crops given the same verdict by iGPU INT8 as by the UGen300; {kept} of {len(real)} true "
             f"pairs kept and {rejected} of {len(false)} false candidates rejected",
             f"`{base}/vlm/igpu-int8/answers.jsonl` against `{bench}/answers.jsonl`", vlm_setting,
             "Different quantizations of one model; neither is a reference. The prompt was tuned on the device's answers."),
        Fact("intel.vlm_int4", [Decimal(unreadable4), Decimal(len(natural))],
             f"{unreadable4} of {len(natural)} answers unreadable with INT4 weights on the iGPU", f"`{base}/vlm/igpu-int4/answers.jsonl`",
             vlm_setting, "INT4 on the CPU (same files) gave 3 unreadable answers."),
    ]


def scan_rate(root: Path, folder: str) -> dict:
    """Detection-phase rate of one host_load_m1.py run: camera-hours of footage per wall hour, with each file's hashes."""
    record, extract = load(root, f"{folder}/run.json"), load(root, f"{folder}/extract.json")
    if record["backend"] != "hailo" or record["review_requested"] != 0 or record["device"]["hefs"]["detector"]["sha256"] != O2S_MAX_SHA \
            or "Windows" not in record["host"]["platform"]:
        raise FactError(f"{folder}/run.json: not a detection-only run of detector o2s_max on the Zenbook")
    phase = next(p for p in record["phases"] if p["phase"] == "detection")
    files = extract["files"]
    if phase["exit_code"] != 0 or any(f["state"] != "done" for f in files):
        raise FactError(f"{folder}: a file did not finish")
    wall = dec(phase["end"]) - dec(phase["start"])
    footage = sum(Decimal(f["timing"]["sampled_frames"]) for f in files) / 3600  # 1 frame/s
    mean = lambda key: sum(dec(f["timing"][key]) for f in files) / len(files)
    return {"rate": footage / (wall / 3600), "wall": wall, "footage": footage, "workers": record["settings"]["decode_workers"],
            "candidates": sum(f["events"] for f in files), "frames": sum(f["observations"] for f in files),
            "hashes": {f["path"]: (f["events_sha256"], f["observations_gz_sha256"]) for f in files},
            "file_wall": mean("wall_s"), "hash": mean("hash_s"), "evidence": mean("evidence_s")}


def capacity(root: Path) -> list:
    """Scan throughput with parallel decode workers (M1) and after the throughput fix (data/evaluation/stage2/capacity)."""
    base = f"{EVAL}/stage2/capacity"
    m1 = {p.name: scan_rate(root, f"{base}/m1/{p.name}") for p in sorted((root / base / "m1").iterdir()) if (p / "run.json").is_file()}
    tp = {p.name: scan_rate(root, f"{base}/tp/{p.name}") for p in sorted((root / base / "tp").iterdir()) if (p / "run.json").is_file()}
    for runs in (m1, tp):
        for name, r in runs.items():
            if f"-k{r['workers']}" != name[name.index("-k"):]:
                raise FactError(f"{base}: run {name} recorded {r['workers']} decode workers")
    identical = [n for n in m1 if not n.endswith("-k1") and m1[n]["hashes"] == m1[n.split("-k")[0] + "-k1"]["hashes"]]
    larger = [n for n in m1 if not n.endswith("-k1")]
    tp_same = [n for n in tp if tp[n]["hashes"] == m1[n]["hashes"]]
    rate = lambda runs, name: runs[name]["rate"]
    chip = max(r["frames"] / r["wall"] for r in m1.values())
    g1 = m1["g1-k1"]
    setting = (f"{ZENBOOK_3A}; detector o2s_max, HailoRT 5.3.2; detection phase only, 1 frame/s, Fast search; harness "
               "`m1/zenbook-helpers/host_load_m1.py`")
    footage = ("Synthetic 1080p H.264: g1 = 16 one-hour recordings, keyframes 1 s apart, software decode of keyframes only "
               "(about 240 candidates per camera-hour); g1z = the same with a whole-frame forklift ignore zone (no candidates); "
               "g2 = 8 one-hour recordings, keyframes 2 s apart, d3d11va on the Iris Xe")
    note = ("One run per cell. 3 (g1) and 2 (g2) distinct files behind hard links, so concurrent readers may share the page cache.")
    return [
        Fact("capacity.m1_dense", [rate(m1, "g1-k1"), rate(m1, "g1-k4"), rate(m1, "g1-k8")],
             f"{show(rate(m1, 'g1-k1'), 1)} camera-hours of footage per hour of detection with one decode worker, "
             f"{show(rate(m1, 'g1-k4'), 1)} with four and {show(rate(m1, 'g1-k8'), 1)} with eight (g1, synthetic density)",
             f"`{base}/m1/g1-k*/run.json`, `extract.json`", f"{setting}; {footage}; before the throughput fix (2026-11-16/17)", note),
        Fact("capacity.m1_sparse", [rate(m1, "g1z-k1"), rate(m1, "g1z-k4"), rate(m1, "g1z-k8"), chip],
             f"{show(rate(m1, 'g1z-k1'), 1)}, {show(rate(m1, 'g1z-k4'), 1)} and {show(rate(m1, 'g1z-k8'), 1)} camera-hours per "
             f"hour with one, four and eight workers when no candidate forms (g1z); at most {show(chip, 1)} frames/s reached the chip",
             f"`{base}/m1/g1z-k*/`", f"{setting}; {footage}; before the throughput fix",
             f"{note} The chip's own rate in the soak was about 450–480 frames/s (`soak.fps`)."),
        Fact("capacity.m1_long_gop", [rate(m1, "g2-k1"), rate(m1, "g2-k2"), rate(m1, "g2-k8")],
             f"{show(rate(m1, 'g2-k1'), 1)} camera-hours per hour with one worker, {show(rate(m1, 'g2-k2'), 1)} with two and "
             f"{show(rate(m1, 'g2-k8'), 1)} with eight on 2 s-keyframe footage (g2, decoding every frame, download before select)",
             f"`{base}/m1/g2-k*/`", f"{setting}; {footage}; before the throughput fix", note),
        Fact("capacity.m1_identical", [Decimal(len(identical)), Decimal(len(larger))],
             f"{len(identical)} of {len(larger)} runs with more than one decode worker gave every file the same candidates and "
             "observations as one worker", f"`{base}/m1/*/extract.json`", setting,
             "SHA-256 per file of the candidate list (times and pairs) and of the decompressed observations."),
        Fact("capacity.time_split", [g1["hash"], g1["hash"] / g1["file_wall"] * 100, g1["evidence"], g1["evidence"] / g1["file_wall"] * 100, g1["file_wall"]],
             f"{show(g1['hash'], 1)} s per recording re-hashing ({show(g1['hash'] / g1['file_wall'] * 100, 1)}%) against "
             f"{show(g1['evidence'], 1)} s waiting for evidence images ({show(g1['evidence'] / g1['file_wall'] * 100, 1)}%), of "
             f"{show(g1['file_wall'], 1)} s per recording (means, one decode worker, synthetic density)",
             f"`{base}/m1/g1-k1/extract.json`", f"{setting}; g1 before the throughput fix",
             "Each evidence image was its own ffmpeg run, waited for in line; the re-hash was not the bottleneck."),
        Fact("capacity.after_fix", [rate(tp, "g1-k1"), rate(tp, "g1-k8"), rate(tp, "g2-k1"), rate(tp, "g2-k8"), rate(tp, "g1z-k1"), rate(tp, "g1z-k8")],
             f"{show(rate(tp, 'g1-k1'), 1)} and {show(rate(tp, 'g1-k8'), 1)} camera-hours per hour with one and eight decode workers "
             f"on g1, {show(rate(tp, 'g2-k1'), 1)} and {show(rate(tp, 'g2-k8'), 1)} on g2 (longer keyframe interval), "
             f"{show(rate(tp, 'g1z-k1'), 1)} and {show(rate(tp, 'g1z-k8'), 1)} on g1z (no candidates)",
             f"`{base}/tp/*/run.json`, `extract.json`",
             f"{setting}; {footage}; after the fix (2026-11-17): hash in the first read, evidence images off the scan path, decoder "
             "chosen per file (g2: d3d11va with select before download)",
             "Against before: g1 1.24× and g2 2.56× with one worker, g2 1.83× with eight; g1 and g1z with eight workers unchanged "
             f"(the host CPU is the limit). {note}"),
        Fact("capacity.after_identical", [Decimal(len(tp_same)), Decimal(len(tp))],
             f"{len(tp_same)} of {len(tp)} runs after the fix gave every file the same candidates and observations as before it",
             f"`{base}/tp/*/extract.json` against `{base}/m1/*/extract.json`", setting),
    ]


def concurrency(root: Path) -> list:
    """Three and four models resident on one UGen300, each driven by its own thread with no turn lock (stage2/concurrency)."""
    base = f"{EVAL}/stage2/concurrency"
    main, four = (jsonl(root, f"{base}/conc/conc_{name}.jsonl") for name in ("main", "four"))
    scenarios = {r["name"]: r for r in main + four if r["step"] == "scenario"}
    if four[-1]["step"] != "done" or any(r["hung"] for r in scenarios.values()):
        raise FactError(f"{base}/conc/conc_four.jsonl: the run did not finish or a worker hung")
    loads = {r["model"]: dec(r["s"]) for r in four if r["step"] == "load"}
    det = lambda name, key: dec(scenarios[name]["det"][key])
    genai = ["det_rate+vlm", "det_max+vlm", "det_rate+wsp", "det_max+wsp", "det_rate+vlm+wsp", "det_max+vlm+wsp",
             "det_rate+vlm+wsp_base_four_resident"]
    fps_during = [det(n, "fps") for n in genai]
    cpu = max(dec(scenarios[n]["proc_cpu_pct_of_one_core"]) for n in genai)
    vlm = lambda name, key: dec(scenarios[name]["vlm"][key])
    verdicts = [r for r in four if r["step"] == "verdict"]
    setting = (f"{ZENBOOK_3A}; HailoRT 5.3.2 Python API; one process, one VDevice (ROUND_ROBIN scheduler, group SHARED, as "
               "TraceBrief opens it); detector o2s_max in batches of eight, Qwen2-VL-2B HEF (look-v2-fast verdicts), Whisper-Small "
               "(and Whisper-Base as a fourth model), each driven by its own thread with no turn lock; `code/concurrency_lab.py`")
    note = "One run per scenario (60 s; 30 s for the detector alone), 2026-11-17. TraceBrief itself runs one model at a time in phases."
    return [
        Fact("conc.detector_resident", [det("det_max_truly_alone", "fps"), det("det_max_resident_idle", "fps"), det("det_max_four_resident_idle", "fps")],
             f"{show(det('det_max_truly_alone', 'fps'), 1)} FPS for the detector driven back to back with nothing else loaded, "
             f"{show(det('det_max_resident_idle', 'fps'), 1)} with the VLM and Whisper-Small resident and idle, "
             f"{show(det('det_max_four_resident_idle', 'fps'), 1)} with Whisper-Base resident as well",
             f"`{base}/conc/conc_main.jsonl`, `{base}/conc/conc_four.jsonl`", setting,
             f"Through the Python API, host NMS included; paced at the scan's 17 frames/s the detector kept 17.1 FPS in all three. {note}"),
        Fact("conc.genai_blocks_detector", [max(fps_during), min(fps_during), det("det_rate+vlm", "batch_ms_p50") / 1000, cpu],
             f"{show(max(fps_during), 1)} FPS at most, down to {show(min(fps_during), 1)}, for the detector thread while a GenAI "
             f"call (VLM verdict or Whisper transcription) ran in the same process; a batch waited {show(det('det_rate+vlm', 'batch_ms_p50') / 1000, 1)} s "
             f"(median) beside the VLM, with the process at no more than {show(cpu, 1)}% of one CPU core",
             f"`{base}/conc/conc_four.jsonl`", setting,
             "In HailoRT 5.3.2 a GenAI call blocks the detector thread of the same process; the idle CPU shows it is not host "
             f"compute (the 5.3.2 GenAI binding holds the Python GIL while it reads). {note}"),
        Fact("conc.vlm_with_whisper", [vlm("vlm_alone", "s_per_verdict_p50"), vlm("vlm+wsp", "s_per_verdict_p50"), vlm("vlm+wsp", "ttft_s_p50")],
             f"{show(vlm('vlm_alone', 's_per_verdict_p50'), 2)} s per verdict with the other models resident and idle, "
             f"{show(vlm('vlm+wsp', 's_per_verdict_p50'), 2)} s while Whisper-Small transcribed in another thread "
             f"({show(vlm('vlm+wsp', 'ttft_s_p50'), 2)} s to the first token)", f"`{base}/conc/conc_four.jsonl`", setting,
             f"The two take turns; Whisper's real-time factor moved only from 0.31 to 0.36. {note}"),
        Fact("conc.loads", [loads["detector"], loads["qwen2vl"], loads["whisper_small"], loads["whisper_base"]],
             f"{show(loads['detector'], 2)} s, {show(loads['qwen2vl'], 1)} s, {show(loads['whisper_small'], 1)} s and "
             f"{show(loads['whisper_base'], 1)} s to load the detector, the VLM, Whisper-Small and Whisper-Base into one VDevice",
             f"`{base}/conc/conc_four.jsonl`", setting,
             f"An earlier attempt (`conc_main`) failed to load Whisper-Small (HAILO_COMMUNICATION_CLOSED, USB re-enumeration, no "
             f"replug needed); this retry loaded all four. {len(verdicts)} verdict texts identical across scenarios, but every crop "
             "answered \"Yes. Yes.\" with this lab prompt copy, so that checks drift only."),
    ]


def real_footage(root: Path) -> list:
    """Real factory CCTV (Mendeley, CC BY 4.0) through the overnight scan, with ignore zones and ignore objects (stage2/real-footage)."""
    base = f"{EVAL}/stage2/real-footage"
    plain, zoned = (load(root, f"{base}/{name}/summary.json") for name in ("v4-no-zones", "v4-zones"))
    v5_plain, v5_zoned = (load(root, f"{base}/{name}/summary.json") for name in ("v5-val-no-zones", "v5-val-zones"))
    replay = load(root, f"{base}/objects/replay.json")["runs"]
    v4, v5 = replay["v4-night"]["totals"], replay["v5-val"]["totals"]
    rows, candidates = plain["night_summary"]["events"], plain["scanned"]["candidates"]
    hours = dec(plain["night_summary"]["footage_hours"])
    confirmed = plain["night_summary"]["counts"]["confirmed"]
    if (v4["rows_none"], v4["rows_zones"]) != (rows, zoned["night_summary"]["events"]) or plain["scanned"]["files"] != 566 \
            or (v5["rows_none"], v5["rows_zones"]) != (v5_plain["night_summary"]["events"], v5_zoned["night_summary"]["events"]):
        raise FactError(f"{base}/objects/replay.json: the replay does not reproduce the end-to-end rows")
    ignored = zoned["night_summary"]["ignored"]
    dropped_f = sum(c["forklift"] for c in ignored.values())
    dropped_p = sum(c["person"] for c in ignored.values())
    cam03 = replay["v5-val"]["per_camera"]["CAM03"]
    data = ("Önal and Dandıl (2024), Video Dataset for Safe and Unsafe Behaviours, Mendeley Data, CC BY 4.0: 566 train/val clips "
            "of three factory cameras laid out as one night (no test-role clip)")
    setting = f"{ZENBOOK_3A}; the overnight scan end to end, Fast search at 1 frame/s, look-v2-fast visual checks"
    caveat = ("No labels: whether a row is a real close call is a judgement from the images. Short curated clips, one run each.")
    return [
        Fact("real.rows_no_zones", [Decimal(rows), Decimal(candidates), hours, Decimal(rows) / hours, Decimal(confirmed)],
             f"{rows} morning-list rows from {candidates} candidates in {show(hours, 3)} camera-hours ({show(Decimal(rows) / hours, 1)} "
             f"rows per camera-hour) with detector v4 and no ignore rules; {confirmed} confirmed by the visual check",
             f"`{base}/v4-no-zones/summary.json`", f"{setting}; detector o2s_max (v4) at 0.25; {data}",
             f"Judged from the images, every row's \"forklift\" is fixed machinery; the synthetic footage gives about 240 per "
             f"camera-hour. {caveat}"),
        Fact("real.rows_zones", [Decimal(zoned["night_summary"]["events"]), Decimal(dropped_f), Decimal(dropped_p)],
             f"{zoned['night_summary']['events']} row left with three forklift-only ignore zones; {dropped_f} forklift and "
             f"{dropped_p} person detections dropped", f"`{base}/v4-zones/summary.json`, `{base}/v4-zones/site-ignore.json`",
             f"{setting}; detector v4; one zone from the scan's own suggestion (accepted as offered), two drawn by hand on one camera "
             f"from its stills; {data}",
             f"In-sample: the zones were set on the same footage they are scored on. The remaining row is a control cabinet. {caveat}"),
        Fact("real.objects_v4", [Decimal(v4["rows_none"]), Decimal(v4["rows_zones"]), Decimal(v4["rows_objects"])],
             f"{v4['rows_none']} rows with no ignore rules, {v4['rows_zones']} with the zones, {v4['rows_objects']} with ignore "
             "objects instead (detector v4, the same night)", f"`{base}/objects/replay.json`",
             "Replay of the night's saved detections through the ignore rules (`objects/replay_objects.py`); objects at min IoU 0.7",
             f"In-sample: one object from the scan's suggestion, the others picked by the operator from the stable boxes of this "
             f"same footage. {caveat}"),
        Fact("real.objects_v5", [Decimal(v5["rows_none"]), Decimal(v5["rows_zones"]), Decimal(v5["rows_objects"]),
                                 Decimal(replay["v5-val"]["files"]), Decimal(cam03["frames_forklift_objects"]), Decimal(cam03["frames_forklift_none"])],
             f"{v5['rows_none']} rows with detector v5 and no ignore rules, {v5['rows_zones']} with the zones, {v5['rows_objects']} "
             f"with ignore objects, on {replay['v5-val']['files']} clean val clips; on the forklift-area camera "
             f"{cam03['frames_forklift_objects']} of {cam03['frames_forklift_none']} frames with a forklift box kept",
             f"`{base}/objects/replay.json`; end-to-end rows `{base}/v5-val-no-zones/summary.json`, `{base}/v5-val-zones/summary.json`",
             "Detector v5 HEF (o2s_max build) at 0.40; replay of the saved detections; objects at min IoU 0.7",
             "In-sample twice over: v5 was selected on val-role clips, and the objects (die plates, press) were picked from these "
             f"clips' stable boxes. 0.18 camera-hours. A synthetic test bounds what an object can hide (`objects/synthetic_crossing.json`). {caveat}"),
    ]


def settings(root: Path, configs: dict, tests: int) -> list:
    rates = {name: dec(cfg["sample_fps"]) for name, cfg in configs.items()}
    threads = {name: int(cfg["threads"]) for name, cfg in configs.items()}
    if len(set(rates.values())) != 1 or len(set(threads.values())) != 1:
        raise FactError(f"The search profiles differ in sample_fps or threads: {rates} {threads}")
    names = ", ".join(f"`config/{name}`" for name in sorted(configs))
    manifest = load(root, "config/hailo-manifest.json")
    models = manifest.get("models") or {}
    recorded = sum(1 for entry in models.values() if entry.get("sha256"))
    return [
        Fact("config.sample_fps", [next(iter(rates.values()))], f"{show(next(iter(rates.values())))} frame per second in every search profile", names,
             "Matches every freeze record (see below)", "5 frames/s appears only as the Fast sensitivity run and as a UGen300 sizing scenario."),
        Fact("config.threads", [Decimal(next(iter(threads.values())))], f"{next(iter(threads.values()))} CPU threads for the detectors", names, "As frozen"),
        Fact("hailo.hailort", [dec(manifest["hailort"])], f"HailoRT {manifest['hailort']} (any {manifest['hailort']}.x is accepted)",
             "`config/hailo-manifest.json`", "The release ASUS ships for the UGen300",
             "The device code's HailoRT calls were checked against the 5.3, 5.4 and 5.5 Python API sources and ran on a UGen300 "
             "with HailoRT 5.3.2 (UGen300 section)."),
        Fact("hailo.hef_hashes", [Decimal(recorded), Decimal(len(models))], f"{recorded} of {len(models)} HEF SHA-256 values recorded",
             "`config/hailo-manifest.json`", "Device mode refuses a HEF without a recorded hash",
             "The detector HEFs (detector v5, the default, and the optional detector v4) are built from calibration frames outside "
             "the repository, so this manifest records no hash for them; the device runs used a local manifest "
             "(`data/evaluation/stage2/device/README.md`)."),
        Fact("tests.collected", [Decimal(tests)], f"{tests} test cases", "`python -m pytest --collect-only -q tests`", "Current `tests/`",
             "Collected count; tests that need a UGen300, the real models (`TRACEBRIEF_TEST_MODELS=1`), a real browser "
             "(`TRACEBRIEF_TEST_BROWSER=1`), Python 3.11 or a recorded device buffer skip themselves."),
    ]


def prompt_sha256(root: Path) -> str:
    """SHA-256 of look_prompt.PROMPT, read as source so nothing from src/ is imported."""
    tree = ast.parse((root / "src" / "tracebrief" / "look_prompt.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PROMPT" for t in node.targets):
            return hashlib.sha256(ast.literal_eval(node.value).encode()).hexdigest()
    raise FactError("src/tracebrief/look_prompt.py defines no PROMPT")


def freeze_checks(root: Path, configs: dict) -> list:
    same = lambda frozen, current, skip=(): all(current.get(k) == v for k, v in frozen.items() if k not in skip) and \
        all(k in frozen for k in current if k not in skip)
    compact = load(root, f"{EVAL}/compact/v1/FREEZE.json")
    v4 = load(root, f"{EVAL}/stage2/detector-v4/freeze/v4-S/FREEZE.json")
    v4_code = load(root, f"{EVAL}/stage2/detector-v4/PREREG.json")["external_code_sha256"]
    look = load(root, f"{EVAL}/look/FREEZE.json")
    generation = load(root, f"{EVAL}/generation/FREEZE.json")["code_sha256"]
    return [
        FreezeCheck("`compact/v1/FREEZE.json`", "`config/vision-compact.json` (all settings but the model path) and `src/tracebrief/compact_vision.py`",
                    same(compact["settings"], configs["vision-compact.json"], ("model_path",))
                    and compact["compact_vision_sha256"] == text_sha256(root / "src/tracebrief/compact_vision.py")),
        FreezeCheck("`stage2/detector-v4/freeze/v4-S/FREEZE.json`",
                    "`config/vision-compact-v4.json` (all settings but the model path), `weights/yolox-s-warehouse-v4.onnx` and "
                    "`src/tracebrief/compact_vision.py` (as registered in `stage2/detector-v4/PREREG.json`)",
                    same(v4["app_settings"], configs["vision-compact-v4.json"], ("model_path",))
                    and hashlib.sha256((root / configs["vision-compact-v4.json"]["model_path"]).read_bytes()).hexdigest() == v4["onnx_sha256"]
                    and v4_code["tracebrief/src/tracebrief/compact_vision.py"] == text_sha256(root / "src/tracebrief/compact_vision.py")),
        FreezeCheck("`freeze.json` and `phase2/comparator_v1/freeze.json`", "`config/vision-broader.json` and `config/vision.json`",
                    all(same(load(root, f"{EVAL}/{record}")["settings"], configs[name])
                        for record in ("freeze.json", "phase2/comparator_v1/freeze.json") for name in ("vision-broader.json", "vision.json"))),
        FreezeCheck("`phase2/freeze.json`", "`config/vision-stricter.json`",
                    same(load(root, f"{EVAL}/phase2/freeze.json")["settings"], configs["vision-stricter.json"])),
        FreezeCheck("`look/FREEZE.json`", "`scripts/look_local.py`, `src/tracebrief/look.py` and the prompt in `src/tracebrief/look_prompt.py`",
                    all(text_sha256(root / path) == digest for path, digest in look["files"].items())
                    and look["prompt_sha256"] == prompt_sha256(root)),
        FreezeCheck("`generation/FREEZE.json`", "`scripts/generate_local.py` and `src/tracebrief/generation.py`",
                    all(text_sha256(root / path.split("/", 1)[1]) == generation[path]
                        for path in ("tracebrief/scripts/generate_local.py", "tracebrief/src/tracebrief/generation.py")),
                    required=False, note="Superseded on purpose: draft-v2 (2026-10-20) and the later source checks; "
                                         "GENERATION_RESULTS.md reports the evaluated version as recorded."),
    ]


def signed(value, places: int) -> str:
    """A value printed with a leading + when it is above zero (the number itself is what the documents compare)."""
    return ("+" if dec(value) > 0 else "") + show(value, places)


def event_matching(root: Path, configs: dict) -> list:
    """Event-level recall and precision of the Fast search profile on held-out synthetic runs, under five matching rules,
    with the single-camera distance estimate (data/evaluation/stage2/eval-events, corrected truth of amendment 1)."""
    base = f"{EVAL}/stage2/eval-events"
    result, frozen = load(root, f"{base}/results_amendment1.json"), load(root, f"{base}/results.json")
    if (result["runs"], result["gt_events"], result["candidates"]) != (33, 33, 31) or (frozen["runs"], frozen["candidates"]) != (33, 31):
        raise FactError(f"{base}/results*.json: not 33 runs, 33 events and 31 candidates")
    fast = configs["vision-compact.json"]
    metrics = result["metrics"]

    def counts(name):
        recall, precision = metrics[name]["strict_recall"], metrics[name]["precision"]
        if recall["n"] != 33 or precision["n"] != 31 or metrics[name]["false_candidates"] != precision["n"] - precision["k"]:
            raise FactError(f"{base}/results_amendment1.json: metrics {name} do not count 33 events and 31 candidates")
        return recall, precision, metrics[name]["false_candidates"]

    source = f"`{base}/results_amendment1.json`"
    setting = (f"Fast search profile as of 2026-11-04 on the host CPU (`config/vision-compact.json`: Stage I YOLOX-tiny, {fast['sample_fps']:g} frame/s, "
               f"confidence {show(fast['confidence'])}, gap ratio {show(fast['gap_ratio'])}, at least {fast['min_samples']} samples, {fast['threads']} threads); "
               "protocol frozen before scoring (`FREEZE.json`, `FREEZE_AMENDMENT_1.json` in the study folder)")
    setting_note = ("33 held-out synthetic warehouse runs (10 s, one worker and one forklift, one close call each); 24 of them never processed by the "
                    "detector, 9 its Stage I test runs. One generator, one camera per run; no clip without a close call, so false alarms on safe footage are not measured.")
    facts = []
    for key, name, label, note in (
            ("events.strict", "primary_peak_time_and_location", "peak in the event window and the person within 2.5 m of the truth person (strict)", setting_note),
            ("events.interval", "interval_overlap_with_location", "candidate interval overlapping the event window and the person within 2.5 m (lenient)",
             "Same candidates as the strict rule; only the match changes. Pre-registered as a sensitivity variant, not the headline."),
            ("events.onset", "onset_first_evidence_with_location", "first evidence frame in the event window and the person within 2.5 m",
             "Same candidates; stricter in time than the peak rule.")):
        recall, precision, false = counts(name)
        facts.append(Fact(key, [Decimal(recall["k"]), Decimal(recall["n"]), Decimal(precision["k"]), Decimal(precision["n"]), Decimal(false)],
                          f"{recall['k']} of {recall['n']} events found and {precision['k']} of {precision['n']} candidates correct ({false} false), "
                          f"matching rule: {label}", source, setting, note))
    recall, precision, _ = counts("primary_peak_time_and_location")
    facts.append(Fact("events.strict_ci", [dec(x) * 100 for x in recall["wilson95"] + precision["wilson95"]],
                      f"{show(dec(recall['wilson95'][0]) * 100, 0)}–{show(dec(recall['wilson95'][1]) * 100, 0)}% event recall and "
                      f"{show(dec(precision['wilson95'][0]) * 100, 0)}–{show(dec(precision['wilson95'][1]) * 100, 0)}% candidate precision: "
                      "Wilson 95% intervals of the strict rule", source, setting, "Small sample: 33 events; the intervals are about 14 points wide on each side."))
    cohort = result["by_cohort"]["gdino_v1_primary"]
    facts.append(Fact("events.unseen_runs", [Decimal(cohort["strict_recall"]["k"]), Decimal(cohort["strict_recall"]["n"]),
                                             Decimal(cohort["precision"]["k"]), Decimal(cohort["precision"]["n"])],
                      f"{cohort['strict_recall']['k']} of {cohort['strict_recall']['n']} events found and {cohort['precision']['k']} of {cohort['precision']['n']} "
                      "candidates correct on the runs the detector had never processed (strict rule)", source, setting,
                      f"The other {result['by_cohort']['phase2_primary']['runs']} runs were the detector's own Stage I test runs."))
    causes = result["miss_causes"]
    late, single, apart = (causes[k] for k in ("candidate interval overlaps but its peak is outside the window",
                                               "one positive 1 Hz sample only (grouping requires 2)",
                                               "both actors detected but image-space gap above rule threshold"))
    if late + single + apart != recall["n"] - recall["k"] or len(result["misses"]) != recall["n"] - recall["k"] \
            or late != metrics["primary_peak_time_and_location"]["false_candidates"]:
        raise FactError(f"{base}/results_amendment1.json: the miss causes do not add up to the missed events")
    facts.append(Fact("events.misses", [Decimal(recall["n"] - recall["k"]), Decimal(late), Decimal(single), Decimal(apart)],
                      f"{recall['n'] - recall['k']} events missed under the strict rule: {late} had a candidate whose interval covers the event but whose peak falls "
                      f"before the window, {single} had a single positive 1 frame/s sample (two are required), {apart} had both actors detected in every "
                      "sample but the image gap never under the rule", source, setting,
                      "The four late-peak cases are also the four false candidates: the peak is the first sampled frame where the boxes touch."))
    nearest = result["single_camera_distance"]["candidates_peak_bottom_edge"]
    old = frozen["single_camera_distance"]["candidates_peak_bottom_edge"]
    facts.append(Fact("events.distance_error", [dec(nearest["median_error_m"]), dec(nearest["mae_m"]), dec(nearest["share_unsafe_estimate_farther"]) * 100,
                                                dec(nearest["share_within_1m"]) * 100, Decimal(nearest["n"])],
                      f"{signed(nearest['median_error_m'], 2)} m median error and {show(nearest['mae_m'], 2)} m mean absolute error of the single-camera "
                      f"distance estimate at the candidates' peak frames; {show(dec(nearest['share_unsafe_estimate_farther']) * 100, 0)}% of the errors on the unsafe side "
                      f"(estimate farther than truth) and {show(dec(nearest['share_within_1m']) * 100, 0)}% within a metre ({nearest['n']} candidates)",
                      source, setting,
                      f"Corrected truth (amendment 1). Before the correction the same measures were median {signed(old['median_error_m'], 2)} m, "
                      f"MAE {show(old['mae_m'], 2)} m, {show(dec(old['share_unsafe_estimate_farther']) * 100, 0)}% unsafe (`{base}/results.json`). "
                      "Uses the simulator's exact camera matrices; a real site would need its own calibration."))
    return facts


def ground_distance(root: Path) -> list:
    """Floor-plane distance prototype on synthetic multi-camera footage (data/evaluation/stage2/ground-distance); not a shipped alert rule."""
    base = f"{EVAL}/stage2/ground-distance"
    record = load(root, f"{base}/distance_eval.json")
    overall, confusion = record["overall"], record["close_1p5m_confusion_gt_boxes"]["true/edge_depth"]
    source = f"`{base}/distance_eval.json`"
    setting = ("Prototype method `edge_depth` (person box bottom against the nearest edge of the forklift box, on the floor plane), run on the host CPU "
               f"({show(record['wall_s'], 1)} s for the whole evaluation); not part of the shipped alert rules. Synthetic multi-camera warehouse scenes, "
               "a re-used test set used here for geometry only, 1 frame/s, pairs with true distance at most 8 m, both boxes clear of the bottom edge")
    gt, det = overall["gt/true/edge_depth"], overall["det/true/edge_depth"]
    s2, s5 = overall["gt/site2/edge_depth"], overall["gt/site5/edge_depth"]
    if s2["n"] != s5["n"] or confusion["true_close_est_close"] + confusion["true_close_est_far"] != 54 \
            or sum(confusion.values()) != gt["n"] or det["n"] != 524:
        raise FactError(f"{base}/distance_eval.json: unexpected pair counts")
    close = confusion["true_close_est_close"] + confusion["true_close_est_far"]
    far = confusion["true_far_est_close"] + confusion["true_far_est_far"]
    return [
        Fact("ground.floor_error", [dec(gt["mae_median_m"]), dec(gt["p90_abs_m"]), dec(gt["within_0p5m"]) * 100, dec(gt["within_1m"]) * 100, dec(gt["bias_m"]), Decimal(gt["n"])],
             f"{show(gt['mae_median_m'], 2)} m median and {show(gt['p90_abs_m'], 2)} m 90th-percentile absolute floor-distance error; "
             f"{show(dec(gt['within_0p5m']) * 100, 0)}% of pairs within half a metre and {show(dec(gt['within_1m']) * 100, 0)}% within a metre; "
             f"mean bias {signed(gt['bias_m'], 2)} m ({gt['n']} pairs; annotated boxes, the dataset's own floor homography)",
             source, setting, "The simulator's annotated 2D boxes, so detector errors are not included. The truth distance uses the vehicle's 3D box, which excludes a carried load."),
        Fact("ground.site_calibrated", [dec(s2["mae_median_m"]), dec(s2["p90_abs_m"]), dec(s5["mae_median_m"]), dec(s5["p90_abs_m"]), Decimal(s2["n"])],
             f"{show(s2['mae_median_m'], 2)} m median and {show(s2['p90_abs_m'], 2)} m 90th-percentile error with a simulated site calibration (variant site2), "
             f"{show(s5['mae_median_m'], 2)} m and {show(s5['p90_abs_m'], 2)} m with more click noise (variant site5); {s2['n']} pairs each",
             source, setting, "The site calibration is a floor rectangle clicked in the image; site2 and site5 are the two noise levels the evaluation script simulates "
             "(2 px and 5 px per `ground-distance/README.md` in the study folder). The real-site error is inferred from these synthetic results, not measured."),
        Fact("ground.detector_boxes", [dec(det["mae_median_m"]), dec(det["p90_abs_m"]), dec(det["within_1m"]) * 100, Decimal(det["n"])],
             f"{show(det['mae_median_m'], 2)} m median and {show(det['p90_abs_m'], 2)} m 90th-percentile absolute floor-distance error with the Stage I detector's "
             f"boxes; {show(dec(det['within_1m']) * 100, 0)}% within a metre ({det['n']} pairs)", source, setting,
             "Detector boxes matched to the annotated boxes at IoU 0.5 or more; fewer and easier pairs than the annotated-box row."),
        Fact("ground.close_calls", [Decimal(confusion["true_close_est_close"]), Decimal(close), Decimal(confusion["true_far_est_close"]), Decimal(far)],
             f"{confusion['true_close_est_close']} of {close} pairs truly under the close-call distance were estimated under it; "
             f"{confusion['true_far_est_close']} of {far} farther pairs were also estimated under it (distance 1.5 m)", source, setting,
             "Annotated boxes, dataset homography. At a 1.5 m threshold the method misses "
             f"{confusion['true_close_est_far']} close pairs; the estimate is a ranking hint, not a gate."),
    ]


def vlm_start_failure(night: dict, where: str) -> str:
    """The HailoRT status of a failed night's VLM creation, read from the night's recorded error tail."""
    found = re.search(r"Failed to create VLM with status (HAILO_\w+\(\d+\))", "\n".join(night.get("err_tail") or []))
    if not found:
        raise FactError(f"{where}: night {night['night']} failed without a recorded VLM creation error")
    return (f"The night's recorded error tail shows HailoRT failing to create the visual-check model at startup with {found[1]}, "
            "before any job ran. The same night's runtime was kept for diagnosis.")


def workflow_soak(root: Path) -> list:
    """86 back-to-back full-workflow nights on the UGen300 at 3 A, as the harness recorded them (data/evaluation/stage2/workflow-soak)."""
    base = f"{EVAL}/stage2/workflow-soak"
    nights = jsonl(root, f"{base}/nights.ndjson")
    if [n["night"] for n in nights] != list(range(1, len(nights) + 1)):
        raise FactError(f"{base}/nights.ndjson: not nights 1 to {len(nights)} in order")
    passed = [n for n in nights if n["ok"]]
    failed = [n for n in nights if not n["ok"]]
    if len(failed) != 1 or any(not (n["candidates"] == 9 and n["events"] == n["records"] == n["verified_ok"] == 8 and n["layer_problems"] == 0 and n["exit"] == 0
                                    and n["never_interleaved"] and "HailoRT 5.3.2" in n["hardware"]) for n in passed):
        raise FactError(f"{base}/nights.ndjson: not one failed night and every other with 9 candidates, 8 events, 8 of 8 records verified")
    bad = failed[0]
    after = [n for n in nights if n["night"] > bad["night"]]
    if not after or not all(n["ok"] for n in after) or after[0]["replug_message"] or bad["device_before"] == bad["device_after"] or bad["replug_message"] or bad["jobs"] != 0:
        raise FactError(f"{base}/nights.ndjson: the failed night is not a device error without a replug request followed by only passing nights")
    hours = Decimal((datetime.fromisoformat(nights[-1]["end"]) - datetime.fromisoformat(nights[0]["start"])).total_seconds()) / 3600
    stalls = sum(n["hang"] for n in nights) + sum(n["killed"] for n in nights)
    replugs = sum(n["replug_message"] for n in nights)
    fingerprints = len({n["det_fp"] for n in passed}) + len({n["draft_fp"] for n in passed})
    walls = [dec(n["wall_s"]) for n in passed]
    mean = sum(walls) / len(walls)
    first, last = sum(walls[:5]) / 5, sum(walls[-5:]) / 5
    drift = (last / first - 1) * 100
    readings = [json.loads(line)["reading"]["ts0_temperature"] for line in read_text(root / base / "temps.ndjson").splitlines() if line.strip()]
    hottest, start, end = dec(max(readings)), dec(readings[0]), dec(readings[-1])
    source = f"`{base}/nights.ndjson`"
    setting = (f"{ZENBOOK_3A}; HailoRT 5.3.2, firmware 5.3.2; detector `yolox_s_warehouse_v5_o2s_max.hef` and Qwen2-VL-2B HEF; Fast search profile; "
               "fresh analysis process per night; each night the demo site of nine "
               "synthetic recordings (`scripts/make_demo_site.py`, one outside the scan window): scan, candidates, visual checks on the chip, "
               "device draft attempts, with two template fallbacks per passing night. The harness also checked events and verified records. "
               "One night started after the previous one ended, 2026-11-28 17:01 to 11-29 00:58")
    return [
        Fact("workflow.nights", [Decimal(len(passed)), Decimal(len(nights)), Decimal(len(failed)), Decimal(bad["night"])],
             f"{len(passed)} of {len(nights)} back-to-back nights passed and {len(failed)} failed (night {bad['night']}, exit {bad['exit']}); each passing night "
             "ended with exit 0, 9 candidates, 8 events and 8 of 8 event records verified", source, setting,
             "Counted from the harness's record of every night; none was left out. The detection and draft fingerprints are identical on all passing nights"
             f" ({fingerprints} distinct values in all). Nine candidates and eight events are the same demo site every night: this is repeatability, not accuracy."),
        Fact("workflow.failed_night", [Decimal(bad["night"]), Decimal(bad["exit"]), Decimal(len(after))],
             f"Night {bad['night']} ended with exit {bad['exit']} and no jobs. All {len(after)} subsequent nights passed. The harness flagged a device error "
             f"and recorded a new UGen300 USB address ({bad['device_before']} to {bad['device_after']}). The next night passed with no replug request logged.",
             source, setting, vlm_start_failure(bad, f"{base}/nights.ndjson")),
        Fact("workflow.hours", [hours, Decimal(len(nights)), Decimal(stalls), Decimal(replugs)],
             f"{show(hours, 2)} hours of back-to-back full-workflow nights ({len(nights)} nights, first start to last end); {stalls} hangs or kills and "
             f"{replugs} replug requests", source, setting,
             f"A hang is a night folder with no new file for 10 minutes. The failed night (night {bad['night']}) is included in the hours."),
        Fact("workflow.wall_s", [min(walls), max(walls), mean, drift],
             f"{show(min(walls), 1)}–{show(max(walls), 1)} s per passing night (mean {show(mean, 1)} s) in the phased run; the last five passing nights' mean is "
             f"{show(drift, 1)}% above the first five", source, setting,
             "Two groups of about 290 s and 306 s, from the drafts phase. The last five against the first five is the drift measure; first night to last night differ more."),
        Fact("workflow.temperature", [hottest, start, end],
             f"{show(hottest, 1)} °C highest chip temperature (sensor ts0, read between nights), from {show(start, 1)} °C before the first night; "
             f"{show(end, 1)} °C after the last", f"`{base}/temps.ndjson`", setting, f"{len(readings)} readings, one every sixth night, taken between nights, not during them."),
    ]


def meva_new_site(root: Path) -> list:
    """False detections at 12 unseen non-warehouse cameras with no forklifts (MEVA, CC BY 4.0; stage2/meva-new-site)."""
    base = f"{EVAL}/stage2/meva-new-site"
    r = load(root, f"{base}/results.json")
    v5, v4 = r["models"]["v5"], r["models"]["v4-S"]
    if r["camera_minutes"] != 60 or v5["settings"]["confidence"] != 0.4 or r["ignore_zones"]:
        raise FactError(f"{base}/results.json: not the registered 60 camera-minutes at v5's frozen 0.40 without ignore rules")
    review, second = r["visual_review"], r["secondary"]
    if review["status"] != "complete" or review["industrial_truck_boxes"] or second["status"] != "run":
        raise FactError(f"{base}/results.json: box review incomplete, an industrial truck found, or the visual check did not run")
    count = lambda m, k: m["totals"]["metrics"][k]["count"]
    cameras = len(v5["cameras"])
    source = f"`{base}/results.json`, `{base}/PREREG.md`"
    setting = ("MEVA (Kitware Inc. and IARPA, CC BY 4.0): one five-minute daytime clip from each of 12 fixed cameras at a school, "
               "bus station, hospital and admin building; TraceBrief's overnight detection stage on the host CPU at 1 frame/s, "
               "no ignore rules; protocol written before the run")
    return [
        Fact("meva.false_rate", [Decimal(count(v5, "P3")), Decimal(count(v5, "P1")), Decimal(count(v4, "P3")), Decimal(count(v4, "P1"))],
             f"{count(v5, 'P3')} false close-call candidates and {count(v5, 'P1')} false forklift boxes per camera-hour for detector v5 at "
             f"unseen non-warehouse cameras with no forklifts ({'twelve' if cameras == 12 else cameras} cameras, one hour), against {count(v4, 'P3')} and {count(v4, 'P1')} for v4-S",
             source, setting, f"All {review['reviewed_boxes']} boxes of both models were looked at; none showed a forklift or similar industrial truck. "
             "A negative test: it says nothing about forklift recall at a new warehouse."),
        Fact("meva.visual_check", [Decimal(second["forklift_no"]), Decimal(second["checked"])],
             f"{second['forklift_no']} of {second['checked']} of those v5 candidates marked by the visual check (look-v2-fast, Qwen2-VL-2B on the CPU) "
             "as showing no forklift, so each reaches the morning list flagged as doubted", source, setting, ""),
    ] + meva_device(root, base)


def meva_device(root: Path, base: str) -> list:
    """The same 12 clips through the released overnight scan on the UGen300, end to end (stage2/meva-new-site/device)."""
    run = load(root, f"{base}/device/device_result.json")
    jobs = load(root, f"{base}/device/device_jobs.json")
    if run["scan_rc"] != 0 or run["done"] != 12 or run["failed"] or round(run["footage_s"] / 60) != 60:
        raise FactError(f"{base}/device/device_result.json: not a clean run of the 12 clips")
    if any("Hailo-10H" not in j["detector"]["backend"] for j in jobs):
        raise FactError(f"{base}/device/device_jobs.json: a file was not detected on the UGen300")
    checks = [e["check"] for j in jobs for e in j["events"]]
    if len(checks) != run["candidates"] or any(c["runtime"] != "hailo" or c["prompt_version"] != "look-v2-fast" for c in checks):
        raise FactError(f"{base}/device/device_jobs.json: a candidate was not checked on the UGen300 with look-v2-fast")
    rate = Decimal(str(run["footage_s"])) / Decimal(str(run["wall_s"]))
    doubted = sum(c["status"] != "confirmed" for c in checks)
    wall = sum(Decimal(str(j["timing"]["wall_s"])) for j in jobs)
    decode = sum(Decimal(str(j["timing"]["decode_wait_s"])) for j in jobs)
    infer = sum(Decimal(str(j["timing"]["inference_s"])) for j in jobs)
    source = f"`{base}/device/device_result.json`, `{base}/device/device_jobs.json`, `{base}/device/device_scan.log`"
    setting = ("UGen300 on the Thunderbolt 4 USB-C port of an ASUS Zenbook 14X (i7-1260P), AC power; the released overnight scan "
               "(`python -m tracebrief.scan --until-idle`) with shipped site defaults: detector v5 HEF at 0.40, 1 frame/s, one decode worker, "
               "look-v2-fast visual check with Qwen2-VL-2B on the chip, drafts on open; one run")
    return [
        Fact("meva.device_rate", [rate.quantize(Decimal("0.1")), Decimal(str(run["wall_s"])).quantize(Decimal("1"))],
             f"{rate:.1f} camera-hours per hour end to end on the UGen300: one camera-hour of unseen 1080p CCTV from twelve cameras "
             f"scanned and every candidate checked in {run['wall_s']:.0f} s from launch, including start-up and the 30 s wait for files to settle",
             source, setting, "Per-file scanning alone ran at "
             f"{Decimal(str(run['footage_s'])) / Decimal(str(run['status_scanned']['processing_s'])):.1f}x real time."),
        Fact("meva.device_split", [infer.quantize(Decimal("0.1")), decode.quantize(Decimal("0.1")), wall.quantize(Decimal("0.1"))],
             f"{infer:.1f} s of detector inference and {decode:.1f} s waiting for decoded frames in {wall:.1f} s of per-file detection wall time: "
             "decoding, not the chip, set the pace", source, setting, ""),
        Fact("meva.device_check", [Decimal(run["candidates"]), Decimal(doubted)],
             f"{run['candidates']} false close-call candidates from the detector v5 HEF, {doubted} of them marked as doubted by the visual check on the chip "
             "(it answered yes to a forklift on all of them; the same prompt on the CPU marked every ONNX candidate as showing no forklift)",
             source, setting, "The three crops show a school entrance with people and an underpass with a bench and one person; none shows a forklift."),
    ]


def device_v5_accuracy(root: Path) -> list:
    """Detector v5 HEF on the UGen300 at 3 A against v5 ONNX on the real-image test sets (data/evaluation/stage2/device/v5-o2s-max)."""
    base = f"{EVAL}/stage2/device/v5-o2s-max"
    run = load(root, f"{base}/device_run.json")
    loco, kb = load(root, f"{base}/loco_test_results.json"), load(root, f"{base}/kb_test_results.json")
    mend = load(root, f"{base}/mendeley_clean29_device_vs_onnx.json")
    for name, r in (("loco_test", loco), ("kb_test", kb)):
        if r["confidence"] != 0.4 or r["reference"]["confidence"] != 0.4:
            raise FactError(f"{base}/{name}_results.json: not scored at v5's frozen confidence 0.40")
    lines = [json.loads(line.split(" ", 1)[1]) for line in (root / base / "device_detect.out").read_text().splitlines() if line.strip()]
    if len(lines) != 5 or any(e["raw_parser_mismatching_frames"] or not e["batch8_equals_batch1"] for e in lines):
        raise FactError(f"{base}/device_detect.out: expected five sets with batch 8 = batch 1 and no parser mismatch")
    frames = sum(e["frames"] for e in lines)
    ld, lr = loco["summary"]["forklift"], loco["reference"]["summary"]["forklift"]
    kd, kr = kb["summary"]["forklift"], kb["reference"]["summary"]["forklift"]
    md, mr = mend["models"]["v5-device"]["metrics"]["forklift"], mend["models"]["v5-onnx"]["metrics"]["forklift"]
    ci = loco["bootstrap"]["diff_vs_ref_ci95"]["forklift_ap50"]
    source = f"`{base}/loco_test_results.json`, `{base}/kb_test_results.json`, `{base}/mendeley_clean29_device_vs_onnx.json`"
    device = (f"HEF {Path(run['hef'].replace(chr(92), '/')).name} (SHA-256 {run['hef_sha256'][:12]}…, the default detector entry of the kit manifest); "
              f"HailoRT {run['hailort_version']}; UGen300 at 3 A on a Zenbook 14X")
    setting = (f"{device}; TraceBrief's HailoDetector on the app's letterboxed frames; "
               "scored with the same scorers and frozen confidence 0.40 as v5's ONNX results")
    single_s, batch_s = sum(dec(e["batch1_s"]) for e in lines), sum(dec(e["batch8_s"]) for e in lines)
    if any(e["batch8_frames_per_submission"] != 8 for e in lines):
        raise FactError(f"{base}/device_detect.out: a set was not submitted in batches of eight")
    return [
        Fact("device5.real_ap", [dec(ld["ap50"]), dec(lr["ap50"]), dec(kd["ap50"]), dec(kr["ap50"]), dec(md["ap50"]), dec(mr["ap50"])],
             f"{show(ld['ap50'], 3)} against {show(lr['ap50'], 3)} forklift AP50 at the held-out real site (LOCO), {show(kd['ap50'], 3)} against "
             f"{show(kr['ap50'], 3)} on keremberke and {show(md['ap50'], 3)} against {show(mr['ap50'], 3)} on the Mendeley factory CCTV test, "
             "detector v5 on the UGen300 against the same model as ONNX on the CPU", source, setting,
             f"Paired bootstrap 95% interval of the LOCO AP50 difference {show(ci[0], 3)} to {show(ci[1], 3)}; the keremberke interval also includes zero."),
        Fact("device5.agreement", [Decimal(len(lines)), Decimal(len(lines)), Decimal(frames)],
             f"{len(lines)} of {len(lines)} test sets ({frames} frames) gave exactly the same detections in batches of eight as one frame at a time, "
             "and TraceBrief's NMS-buffer parser matched HailoRT's own conversion on every frame", f"`{base}/device_detect.out`", setting, ""),
        Fact("device5.path_fps", [frames / single_s, frames / batch_s, Decimal(frames)],
             f"{show(frames / single_s, 1)} FPS one frame at a time and {show(frames / batch_s, 1)} FPS in batches of eight through `HailoDetector` "
             f"for the detector v5 HEF, over the {frames} frames of the five test sets of its accuracy run, host NMS included",
             f"`{base}/device_detect.out`",
             f"{device}; `{EVAL}/stage2/device/o2s-max/detect/device_detect.py` on pre-letterboxed frames, detections kept from confidence {show(run['confidence'])}, "
             f"NMS IoU {show(run['nms_iou'])}; one pass per set",
             f"All frames divided by the summed per-set times, which the record keeps to 0.01 s ({show(single_s)} s and {show(batch_s)} s). The "
             "one-frame loop also compares the two NMS-buffer parsers on every frame inside the timed section. Other frames and a lower confidence "
             "than the 256-frame benchmark of `device3a.max_path_fps` (v4 build), so the two are not a like-for-like comparison."),
    ]


def device_v5_pair_check(root: Path) -> list:
    """Detector v5 HEF on the UGen300 against v5 ONNX on the Stage I pair check, run by scripts/hailo/compare_hef_onnx.py."""
    base = f"{EVAL}/stage2/device/v5-o2s-max/pair-check"
    run, built = load(root, f"{base}/run.json"), load(root, f"{EVAL}/stage2/device/v5-o2s-max/device_run.json")
    hef, onnx = load(root, f"{base}/hef_scores.json"), load(root, f"{base}/onnx_scores.json")
    if run["hef"]["sha256"] != built["hef_sha256"]:
        raise FactError(f"{base}/run.json: not the HEF of the accuracy records in the folder above")
    if run["exit_code"] != 0 or any(scores["n_runs"] != run["videos"] or scores["n_frames"] != run["sampled_frames"] for scores in (hef, onnx)):
        raise FactError(f"{base}: the comparison did not score every video on both halves")
    h, o = hef["pair_evidence"], onnx["pair_evidence"]
    if min(h["precision"] - o["precision"], h["recall"] - o["recall"]) < -0.02:
        raise FactError(f"{base}: the HEF is more than two points below the ONNX model")
    values = [dec(h["precision"]), dec(h["recall"]), Decimal(h["tp"]), Decimal(h["fp"]), Decimal(h["fn"]),
              dec(o["precision"]), dec(o["recall"]), Decimal(o["tp"]), Decimal(o["fp"]), Decimal(o["fn"])]
    return [
        Fact("device5.pair_check", values,
             f"{h['precision']:.3f} pair precision and {h['recall']:.3f} pair recall ({h['tp']} matched, {h['fp']} false and {h['fn']} missed pairs) "
             f"for the detector v5 HEF on the UGen300, against {o['precision']:.3f} and {o['recall']:.3f} ({o['tp']}, {o['fp']} and {o['fn']}) "
             "for the same model as ONNX on the CPU",
             f"`{base}/hef_scores.json`, `{base}/onnx_scores.json`",
             f"`scripts/hailo/compare_hef_onnx.py` at the search's frozen settings (confidence {show(run['confidence'])}) on the {run['videos']} "
             f"scorable Stage I test runs ({run['sampled_frames']} sampled frames), both halves through the app's own detector paths; HEF "
             f"{run['hef']['file']} (SHA-256 {run['hef']['sha256'][:12]}…); HailoRT {run['hailort_version']}; UGen300 on a Zenbook 14X, {run['date']}",
             "The script's pass rule: neither HEF figure more than two points below the ONNX model's. The ONNX half repeats the pair counts of `v5.gate_n1a`."),
    ]


def detector_v5(root: Path) -> list:
    """Detector v5 (v4-S fine-tuned with real factory CCTV): the pre-registered gates it was held to (data/evaluation/stage2/detector-v5)."""
    base = f"{EVAL}/stage2/detector-v5"
    summary, prereg = load(root, f"{base}/out/summary.json"), load(root, f"{base}/PREREG.json")
    results, criteria = summary["results"], summary["criteria"]
    v5, s = results["v5"], results["v4-S"]
    found = re.fullmatch(r"SDG Stage I pair precision >= ([\d.]+) and recall >= ([\d.]+)", prereg["criteria"]["N1a"])
    if not found:
        raise FactError(f"{base}/PREREG.json: criterion N1a has an unexpected form")
    floor = dec(found[1])
    for name, model in (("v5", v5), ("v4-S", s)):
        pair = model["stage1"]
        if abs(dec(pair["precision"]) - pct(pair["tp"], pair["tp"] + pair["fp"]) / 100) > Decimal("1e-9") \
                or criteria[name]["N1a"]["pass"] != (dec(pair["precision"]) >= floor):
            raise FactError(f"{base}/out/summary.json: {name} N1a does not follow from its pair counts and the registered floor")
    if criteria["v5"]["all_pass"] is not False or criteria["v5"]["N1a"]["pass"] is not False or criteria["v4-S"]["all_pass"] is not True:
        raise FactError(f"{base}/out/summary.json: unexpected verdicts")
    gates = {arm: [k for k in criteria[arm] if k != "all_pass"] for arm in ("v5", "v4-S")}
    passed = {arm: sum(criteria[arm][k]["pass"] for k in gates[arm]) for arm in gates}
    source = f"`{base}/out/summary.json`, `{base}/PREREG.json`"
    setting = (f"YOLOX-s fine-tuned from v4-S with pseudo-labels on real factory CCTV frames, confidence {show(v5['freeze']['confidence'])}, frozen "
               f"{v5['freeze']['frozen_utc']} before any test inference; gates registered {prereg['written_utc']} (`stage2/detector-v5/PREREG.json`); "
               "ONNX models scored on the host CPU")
    pair, ref = v5["stage1"], s["stage1"]
    loco, loco_ref = v5["loco_test"], s["loco_test"]
    kb, kb_ref = v5["kb_test"], s["kb_test"]
    mbase = f"{base}/mendeley-test"
    clean, every, report = (load(root, f"{mbase}/results_clean29.json"), load(root, f"{mbase}/results_all32.json"),
                            load(root, f"{mbase}/label_report.json"))
    mt = clean["criteria"]
    mt_passed = sum(bool(v) for v in mt.values())
    if clean["mendeley_test_pass"] != (mt_passed == len(mt)) or len(mt) != 5:
        raise FactError(f"{mbase}/results_clean29.json: MT verdict does not follow from its criteria")
    mv, ms = clean["models"]["v5"], clean["models"]["v4-S"]
    if mv["confidence"] != v5["freeze"]["confidence"]:
        raise FactError(f"{mbase}/results_clean29.json: v5 scored at a confidence other than its frozen one")
    av = every["models"]["v5"]["metrics"]
    vm, sm = mv["metrics"], ms["metrics"]
    audit = report["audit_round1"]
    checked = len(report["hard_selected"]) + len(audit["ids"])
    labels = load(root, f"{mbase}/labels_clean29.json")
    clips = len({frame.rsplit("_", 1)[0] for frame in labels["frames"]})
    if clips != 29:
        raise FactError(f"{mbase}/labels_clean29.json: frames from {clips} clips, not the 29 clean test clips")
    msource = f"`{mbase}/results_clean29.json`, `{mbase}/results_all32.json`, `{mbase}/labels_clean29.json`"
    msetting = (f"{vm['frames_scored']} frames at 1 fps from 29 held-out test clips of the Mendeley CCTV dataset (one factory, three fixed cameras); "
                "the 3 test clips byte-identical to training clips are excluded; v5 was fine-tuned on other clips of the same three cameras, so this "
                f"is a test on new clips of known cameras, not on a new site; pre-registered scorer, v5 at {show(mv['confidence'])}, v4-S at "
                f"{show(ms['confidence'])}, ONNX on the host CPU")
    mlabels = (f"Test labels: two models and an object detector labelled every frame independently; a third model decided their disagreements; "
               f"the project owner checked {checked} frames (the {len(report['hard_selected'])} hardest and {len(audit['ids'])} drawn at random); "
               f"{audit['changed_scoring_relevant']} of the {len(audit['ids'])} random frames needed a scoring-relevant change.")
    return [
        Fact("v5.cctv_scope", [Decimal(clips), Decimal(checked)],
             f"{clips} deduplicated test clips of known cameras at one factory, forklift detection scored on CPU ONNX; test labels checked "
             f"by a person on {checked} frames", msource, msetting, mlabels),
        Fact("v5.mendeley_test", [Decimal(mt_passed), Decimal(len(mt)), dec(vm["forklift"]["ap50"]), dec(sm["forklift"]["ap50"]),
                                  Decimal(vm["events_detected"]), Decimal(vm["event_clips"]), Decimal(sm["events_detected"]), Decimal(checked)],
             f"{mt_passed} of {len(mt)} pre-registered criteria passed by v5: forklift AP50 {show(vm['forklift']['ap50'], 3)} against "
             f"{show(sm['forklift']['ap50'], 3)} for v4-S, and {vm['events_detected']} of {vm['event_clips']} clips with a person and a forklift "
             f"together detected, against {sm['events_detected']} for v4-S; test labels checked by a person on {checked} frames",
             msource, msetting, mlabels + f" With all 32 test clips v5 scores {show(av['forklift']['ap50'], 3)} forklift AP50."),
        Fact("v5.mendeley_detail", [dec(vm["forklift"]["recall"]), dec(vm["forklift"]["precision"]), dec(vm["person"]["ap50"]),
                                    dec(sm["person"]["ap50"]), dec(sm["forklift"]["recall"])],
             f"{show(vm['forklift']['recall'], 3)} forklift recall and {show(vm['forklift']['precision'], 3)} precision for v5 at its frozen confidence; "
             f"person AP50 {show(vm['person']['ap50'], 3)} against {show(sm['person']['ap50'], 3)} for v4-S; v4-S forklift recall "
             f"{show(sm['forklift']['recall'], 3)}", msource, msetting, mlabels),
        Fact("v5.mendeley_fixed_fp", [dec(vm["forklift"]["fixed_fp_per_min"]), dec(sm["forklift"]["fixed_fp_per_min"]),
                                      dec(vm["negative_false_forklift_frames_per_min"]), dec(sm["negative_false_forklift_frames_per_min"])],
             f"{show(vm['forklift']['fixed_fp_per_min'], 2)} fixed false forklift boxes per minute for v5 against "
             f"{show(sm['forklift']['fixed_fp_per_min'], 2)} for v4-S; {show(vm['negative_false_forklift_frames_per_min'], 2)} against "
             f"{show(sm['negative_false_forklift_frames_per_min'], 2)} frames with a false forklift per minute on clips without any forklift",
             msource, msetting, "A fixed false box recurs at the same place in at least half of the clip's other frames (for example a press machine)."),

        Fact("v5.gate_n1a", [dec(pair["precision"]), floor, Decimal(pair["tp"]), Decimal(pair["fp"]), Decimal(pair["fn"]),
                             Decimal(ref["tp"]), Decimal(ref["fp"]), Decimal(ref["fn"])],
             f"{show(pair['precision'], 3)} pair precision for v5 on the Stage I test frames against a pre-registered minimum of {show(floor)} "
             f"(gate N1a, not passed); {pair['tp']} / {pair['fp']} / {pair['fn']} TP / FP / FN against {ref['tp']} / {ref['fp']} / {ref['fn']} for v4-S",
             source, setting, "Two more false pairs out of 57. The registered rule required all six gates to pass. "
             f"Pair recall is unchanged ({show(pair['recall'], 3)})."),
        Fact("v5.gates", [Decimal(passed["v5"]), Decimal(len(gates["v5"])), Decimal(passed["v4-S"]), Decimal(len(gates["v4-S"]))],
             f"v5 passed {passed['v5']} of {len(gates['v5'])} gates and did not meet the pre-registered adoption rule. "
             f"v4-S passed {passed['v4-S']} of {len(gates['v4-S'])} gates. v5 passed {mt_passed} of {len(mt)} criteria (MT1 to MT5) on the "
             "real-CCTV test clips (v5.mendeley_test); under the registered rule v5 is still not adopted, because gate N1a failed.",
             source, setting, "Since 2026-11-27 the project configures v5 at confidence 0.40 as the Fast search default on the CPU and UGen300 (README.md). "
             "`config/hailo-manifest.json` points the default `detector` entry to `models/hailo/yolox_s_warehouse_v5.hef`. "
             "The optional v4 HEF is selected with `TRACEBRIEF_HAILO_DETECTOR=detector_v4`."),
        Fact("v5.loco", [dec(loco["forklift"]["ap50"]), dec(loco["forklift"]["recall"]), dec(loco["forklift"]["precision"]),
                         dec(loco_ref["forklift"]["ap50"]), dec(loco_ref["forklift"]["recall"]), dec(loco_ref["forklift"]["precision"])],
             f"{show(loco['forklift']['ap50'], 3)} / {show(loco['forklift']['recall'], 3)} / {show(loco['forklift']['precision'], 3)} forklift AP50 / recall / precision "
             f"for v5 at the held-out real site (LOCO), against {show(loco_ref['forklift']['ap50'], 3)} / {show(loco_ref['forklift']['recall'], 3)} / "
             f"{show(loco_ref['forklift']['precision'], 3)} for v4-S", source, setting,
             f"{loco['images']} images; the difference to v4-S is inside the bootstrap interval for AP50 and recall (gate N2a passed)."),
        Fact("v5.keremberke", [dec(kb["forklift"]["ap50"]), dec(kb["person"]["ap50"]), dec(kb["pair"]["recall"]),
                               dec(kb_ref["forklift"]["ap50"]), dec(kb_ref["person"]["ap50"]), dec(kb_ref["pair"]["recall"])],
             f"{show(kb['forklift']['ap50'], 3)} / {show(kb['person']['ap50'], 3)} / {show(kb['pair']['recall'], 2)} forklift AP50 / person AP50 / pair recall "
             f"for v5 on the keremberke test split, against {show(kb_ref['forklift']['ap50'], 3)} / {show(kb_ref['person']['ap50'], 3)} / "
             f"{show(kb_ref['pair']['recall'], 2)} for v4-S", source, setting,
             f"{kb['images']} images; all three are lower than v4-S, within the registered non-inferiority margins (gate N2b passed)."),
    ]


def device_o2s_max_accuracy(root: Path) -> list:
    """Accuracy of the o2s_max detector build on the UGen300 on the two real-image test sets, against the same model as ONNX."""
    base = f"{EVAL}/stage2/device/o2s-max"
    scores = f"{base}/scores/device_hailo"
    run = load(root, f"{base}/detect/o2s_max/device_run.json")
    loco, kb = load(root, f"{scores}/loco_test_results.json"), load(root, f"{scores}/kb_test_results.json")
    v4 = load(root, f"{EVAL}/stage2/detector-v4/out/v4-S/loco_test_results.json")["summary"]["forklift"]
    if run["hef_sha256"] != O2S_MAX_SHA or loco["confidence"] != 0.25 or kb["confidence"] != 0.25 \
            or run["sets"]["loco_test"]["frames"] != loco["summary"]["images"] or run["sets"]["kb_test"]["frames"] != kb["summary"]["images"] \
            or dec(loco["reference"]["summary"]["forklift"]["ap50"]) != dec(v4["ap50"]):
        raise FactError(f"{scores}: not o2s_max at confidence 0.25 on the LOCO and keremberke frames, or a different ONNX reference from detector v4-S")
    dev, ref = loco["summary"]["forklift"], loco["reference"]["summary"]["forklift"]
    ci = loco["bootstrap"]["ci95"]
    kdev, kref = kb["summary"], kb["reference"]["summary"]
    source = f"`{scores}/loco_test_results.json`, `{scores}/kb_test_results.json`"
    setting = (f"{ZENBOOK_3A}; HailoRT 5.3.2, firmware 5.3.2; detector HEF o2s_max `{O2S_MAX_SHA[:12]}`, confidence 0.25, NMS IoU 0.45; "
               "the reference is the same v4-S weights as ONNX on the host CPU, scored by the same scorer")
    return [
        Fact("device3a.loco_ap50", [dec(dev["ap50"]), dec(dev["precision"]), dec(dev["recall"]), Decimal(dev["tp"]), Decimal(dev["fp"]),
                                    dec(ref["ap50"]), dec(ref["precision"]), dec(ref["recall"]), Decimal(ref["tp"]), Decimal(ref["fp"])],
             f"{show(dev['ap50'], 3)} / {show(dev['precision'], 3)} / {show(dev['recall'], 3)} forklift AP50 / precision / recall on the UGen300 "
             f"({dev['tp']} TP, {dev['fp']} FP), against {show(ref['ap50'], 3)} / {show(ref['precision'], 3)} / {show(ref['recall'], 3)} for the same model as ONNX "
             f"({ref['tp']} TP, {ref['fp']} FP), at the held-out real site (LOCO)", source, setting,
             f"{loco['summary']['images']} images, {dev['gt']} forklifts, one site. o2s gives the same detections on these frames (device3a.max_identical), so the figures hold for both builds. "
             "The bootstrap interval of the difference to ONNX includes zero for AP50 and recall."),
        Fact("device3a.loco_ci", [dec(x) for x in ci["forklift_ap50"] + ci["forklift_recall"]],
             f"{show(ci['forklift_ap50'][0], 2)}–{show(ci['forklift_ap50'][1], 2)} forklift AP50 and {show(ci['forklift_recall'][0], 2)}–{show(ci['forklift_recall'][1], 2)} "
             "recall on the UGen300: bootstrap 95% intervals at the held-out real site", source, setting,
             "Image-level bootstrap; the images come from one site, so they are correlated and the intervals are optimistic."),
        Fact("device3a.kb_ap50", [dec(kdev["forklift"]["ap50"]), dec(kdev["person"]["ap50"]), dec(kdev["pair"]["recall"]),
                                  dec(kref["forklift"]["ap50"]), dec(kref["person"]["ap50"]), dec(kref["pair"]["recall"])],
             f"{show(kdev['forklift']['ap50'], 3)} / {show(kdev['person']['ap50'], 3)} / {show(kdev['pair']['recall'], 2)} forklift AP50 / person AP50 / pair recall on the "
             f"UGen300 on the keremberke test split, against {show(kref['forklift']['ap50'], 3)} / {show(kref['person']['ap50'], 3)} / {show(kref['pair']['recall'], 2)} "
             "for the same model as ONNX", source, setting, f"{kdev['images']} images, {kdev['pair']['pair_images']} with a person and a forklift; real forklift photos."),
    ]


def power_rapl(root: Path) -> list:
    """Host CPU package energy per analysed recording, host-CPU backend against the UGen300 backend (data/evaluation/stage2/power-rapl)."""
    base = f"{EVAL}/stage2/power-rapl"
    unit = Decimal("3.6e-9")  # joules per count of the Energy Meter counter (pico-watt-hour)
    summary = load(root, f"{base}/summary.json")

    def rows(name):
        with open(root / base / name, encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    runs = {}
    for mode in ("cpu", "hailo"):
        jobs, samples = load(root, f"{base}/{mode}-jobs-jobs.json"), rows(f"{mode}-jobs-samples.csv")
        if [j["run"] for j in jobs] != [1, 2, 3] or any(j["status"] != "completed" for j in jobs):
            raise FactError(f"{base}/{mode}-jobs-jobs.json: not three completed runs")
        out = []
        for job, saved in zip(jobs, summary["runs"][mode]):
            window = [r for r in samples if int(r["run"]) == job["run"] and r["tag"] in ("start", "job", "end")]
            seconds = dec(window[-1]["t"]) - dec(window[0]["t"])
            joules = (dec(job["energy_end"]) - dec(job["energy_start"])) * unit
            if abs(joules - dec(saved["energy_J"])) > Decimal("0.06") or job["id"] != saved["job_id"]:
                raise FactError(f"{base}: run {job['run']} of {mode} differs from summary.json")
            out.append((dec(job["wall_s"]), joules, joules / seconds))
        runs[mode] = out
    idle = rows("idle-baseline-samples.csv")
    idle_s = dec(idle[-1]["t"]) - dec(idle[0]["t"])
    idle_w = (dec(idle[-1]["pkg_energy"]) - dec(idle[0]["pkg_energy"])) * unit / idle_s
    if abs(idle_w - dec(summary["idle"]["idle_no_server"]["mean_W"])) > Decimal("0.001"):
        raise FactError(f"{base}/idle-baseline-samples.csv differs from summary.json")
    stat = lambda mode, i: [r[i] for r in runs[mode]]
    mean = lambda values: sum(values) / len(values)
    cpu_j, hailo_j = stat("cpu", 1), stat("hailo", 1)
    ratio = mean(cpu_j) / mean(hailo_j)
    source = f"`{base}/cpu-jobs-jobs.json`, `{base}/hailo-jobs-jobs.json`, `{base}/*-samples.csv`"
    setting = ("ASUS Zenbook UX5400ZF (Core i7-1260P), Windows 11, AC power, UGen300 on USB; Intel RAPL package counter "
               "(`\\Energy Meter(RAPL_Package0_PKG)\\Energy`, Windows performance counters), joules from the counter difference between the start and end of each "
               "analysis job; Fast search profile, bundled `warehouse-1` sample, models warm (one unmeasured warm-up job per backend), the two backends run one after the other")
    scope = ("Intel RAPL package counter on the laptop; excludes the UGen300's own power draw (not measured); "
             "one 9 s sample recording, 3 runs per backend")
    note = ("Package energy is not total system energy: the display, drive, fan, adapter losses and the accelerator itself are outside it, "
            "so the UGen300 figure understates the cost of that path. No estimate of the device's own draw is made.")

    def energy(key, mode, label):
        j, wh = stat(mode, 1), [x / 3600 for x in stat(mode, 1)]
        return Fact(key, [mean(j), mean(wh), min(j), max(j), min(wh), max(wh)],
                    f"{show(mean(j), 0)} J ({show(mean(wh), 3)} Wh) mean host CPU package energy per analysed recording on the {label}, "
                    f"range {show(min(j), 0)}–{show(max(j), 0)} J ({show(min(wh), 3)}–{show(max(wh), 3)} Wh); {scope}", source, setting, note)

    def pair(key, index, places, text):
        c, h = stat("cpu", index), stat("hailo", index)
        return Fact(key, [mean(c), min(c), max(c), mean(h), min(h), max(h)],
                    f"{show(mean(c), places)} ({show(min(c), places)}–{show(max(c), places)}) {text[0]} on the host-CPU backend and "
                    f"{show(mean(h), places)} ({show(min(h), places)}–{show(max(h), places)}) {text[0]} on the UGen300 backend{text[1]}; {scope}",
                    source, setting, note)

    return [
        energy("power.cpu_energy", "cpu", "host-CPU backend"),
        energy("power.hailo_energy", "hailo", "UGen300 backend"),
        pair("power.mean_w", 2, 1, ("W mean package power (mean, range of the three runs)", "")),
        pair("power.wall_s", 0, 1, ("s from job submission to completion (mean, range of the three runs)", "")),
        Fact("power.idle_w", [idle_w, idle_s], f"{show(idle_w, 2)} W mean package power with no server running, over {show(idle_s, 0)} s; {scope}",
             f"`{base}/idle-baseline-samples.csv`", setting, "Idle is spiky (background Windows activity); the mean is above the median, so energy above idle is uncertain by about 20 J per job."),
        Fact("power.ratio", [ratio, mean(cpu_j), mean(hailo_j)],
             f"{show(ratio, 1)} times less host CPU package energy per recording on the UGen300 backend ({show(mean(cpu_j), 0)} J against {show(mean(hailo_j), 0)} J, "
             f"ranges do not overlap); {scope}", source, setting,
             note + " Wall time is about the same on both backends, so the difference is power, not speed. Draft text comes from a different model on each backend."),
    ]


def voice_accuracy(root: Path) -> list:
    """Whisper-Small on the UGen300 over 480 synthetic voice-note clips: English WER and Chinese CER, clean and at 10 dB SNR
    (data/evaluation/stage2/voice-accuracy)."""
    base = f"{EVAL}/stage2/voice-accuracy"
    summary = load(root, f"{base}/summary.json")
    rows = [r for r in jsonl(root, f"{base}/results.jsonl") if "clip" in r]
    clips = {r["clip"] for r in jsonl(root, f"{base}/clips.jsonl")}
    if summary["problems"] or summary["n_results"] != 480 or len(rows) != 480 or {r["clip"] for r in rows} != clips or any(r["error"] for r in rows) \
            or any(r["model"]["file"] != "Whisper-Small.hef" or r["model"]["hailort_version"] != "5.3.2" or r["model"]["runtime"] != "hailo" for r in rows):
        raise FactError(f"{base}: not 480 distinct clips, each run on Whisper-Small.hef on the device with HailoRT 5.3.2 and no error")
    cells = summary["cells"]
    for key, cell in cells.items():  # the unreadable-character counts of the summary against the raw hypotheses
        if key.endswith("/all"):
            mine = [r for r in rows if r["language"] == cell["language"] and r["condition"] == cell["condition"]]
            if len(mine) != cell["n_clips"] or sum("\ufffd" in r["hypothesis"] for r in mine) != cell["clips_with_fffd"] \
                    or sum(r["hypothesis"].count("\ufffd") for r in mine) != cell["fffd_chars"]:
                raise FactError(f"{base}/summary.json: {key} differs from results.jsonl")
    en = {c: cells[f"en/{c}/all"] for c in ("clean", "noise10")}
    zh = {c: cells[f"zh/{c}/all"] for c in ("clean", "noise10")}
    if any(x["n_scored"] != 120 for x in list(en.values()) + list(zh.values())) or summary["noise_effect"]["en/all"]["n_sentences"] != 60:
        raise FactError(f"{base}/summary.json: not 120 scored clips per cell and 60 paired sentences")
    percent = lambda value: dec(value) * 100
    interval = lambda cell: [percent(x) for x in cell["ci95"]]
    sign = lambda value: ("+" if value > 0 else "-") + show(abs(value), 1)
    source = f"`{base}/summary.json`, `{base}/results.jsonl`"
    language_scope = "language selected explicitly (English or Chinese)"
    setting = (f"Whisper-Small HEF (the one the app uses), HailoRT 5.3.2, on the UGen300 of the ASUS Zenbook 14X laptop; {language_scope}; synthetic speech from an offline "
               "text-to-speech model, two voices per language, synthetic noise at 10 dB SNR; error rates are corpus-level (sum of edits over sum of reference words or "
               f"characters), intervals are bootstrap 95% over sentences ({summary['bootstrap_draws']} draws, seed {summary['seed']}); protocol written before any result "
               "(`PROTOCOL.md`)")
    scope = f"synthetic text-to-speech speech (offline, two voices per language), synthetic noise, run on the UGen300 with the Whisper HEF the app uses; {language_scope}"
    scope_zh = (scope + "; the Chinese voices are Mainland Mandarin reading Simplified text, and the runtime's decoder emits U+FFFD when a character "
                "spans tokens")
    facts = []
    lo = {k: interval(v) for k, v in en.items()}
    facts.append(Fact("voice.en_wer", [percent(en["clean"]["rate"]), *lo["clean"], percent(en["noise10"]["rate"]), *lo["noise10"], Decimal(en["clean"]["n_scored"])],
                      f"{show(percent(en['clean']['rate']), 1)}% ({show(lo['clean'][0], 1)}–{show(lo['clean'][1], 1)}%) English word error rate on clean speech and "
                      f"{show(percent(en['noise10']['rate']), 1)}% ({show(lo['noise10'][0], 1)}–{show(lo['noise10'][1], 1)}%) with noise added, {en['clean']['n_scored']} clips each "
                      f"(60 sentences, two voices); noise at 10 dB SNR; {scope}", source, setting,
                      "Numbers are spoken as words in the reference and the transcript is folded to the same form before scoring."))
    lo = {k: interval(v) for k, v in zh.items()}
    facts.append(Fact("voice.zh_cer", [percent(zh["clean"]["rate"]), *lo["clean"], percent(zh["noise10"]["rate"]), *lo["noise10"], Decimal(zh["clean"]["n_scored"])],
                      f"{show(percent(zh['clean']['rate']), 1)}% ({show(lo['clean'][0], 1)}–{show(lo['clean'][1], 1)}%) Chinese character error rate on clean speech and "
                      f"{show(percent(zh['noise10']['rate']), 1)}% ({show(lo['noise10'][0], 1)}–{show(lo['noise10'][1], 1)}%) with noise added (folded: Traditional and Simplified "
                      f"forms count as the same), {zh['clean']['n_scored']} clips each (60 sentences, two voices); noise at 10 dB SNR; {scope_zh}", source, setting,
                      "Roughly one character in three is wrong. The folded rate is the primary figure of the protocol; the strict rate is the next fact."))
    facts.append(Fact("voice.zh_cer_strict", [percent(zh["clean"]["rate_strict"]), percent(zh["noise10"]["rate_strict"]), Decimal(zh["clean"]["n_scored"])],
                      f"{show(percent(zh['clean']['rate_strict']), 1)}% Chinese character error rate on clean speech and {show(percent(zh['noise10']['rate_strict']), 1)}% "
                      f"with noise added when a Simplified character where the reference is Traditional counts as an error (script-strict), {zh['clean']['n_scored']} clips each; "
                      f"noise at 10 dB SNR; {scope_zh}", source, setting, "The summary gives no bootstrap interval for the strict rate."))
    facts.append(Fact("voice.zh_fffd", [Decimal(zh["clean"]["clips_with_fffd"]), Decimal(zh["clean"]["n_scored"]), Decimal(zh["clean"]["fffd_chars"]),
                                        Decimal(zh["noise10"]["clips_with_fffd"]), Decimal(zh["noise10"]["n_scored"]), Decimal(zh["noise10"]["fffd_chars"])],
                      f"{zh['clean']['clips_with_fffd']} of {zh['clean']['n_scored']} clean Chinese clips contain the replacement character U+FFFD "
                      f"({zh['clean']['fffd_chars']} characters) and {zh['noise10']['clips_with_fffd']} of {zh['noise10']['n_scored']} noisy ones "
                      f"({zh['noise10']['fffd_chars']} characters); noise at 10 dB SNR; {scope_zh}", source, setting,
                      "Counted from the raw transcripts. The replacement characters count as errors in the rates above; no English clip contains one."))
    for key, language, label, scope_text in (("voice.en_noise_effect", "en", "English word error rate", scope), ("voice.zh_noise_effect", "zh", "Chinese character error rate", scope_zh)):
        effect = summary["noise_effect"][f"{language}/all"]
        diff, (low, high) = percent(effect["difference"]), (percent(x) for x in effect["ci95"])
        facts.append(Fact(key, [abs(diff), abs(low), abs(high), Decimal(effect["n_sentences"])],
                          f"{sign(diff)} points paired difference in {label}, noisy minus clean (bootstrap confidence interval {sign(low)} to {sign(high)}), over {effect['n_sentences']} paired sentences "
                          f"(two voices each); noise at 10 dB SNR; {scope_text}", source, setting,
                          "The interval includes zero" + (": the data neither show a noise effect nor rule one out." if low < 0 < high else ".")))
    for key, language, scope_text in (("voice.en_speed", "en", scope), ("voice.zh_speed", "zh", scope_zh)):
        mine = [r for r in rows if r["language"] == language]
        seconds, factor = median([r["seconds"] for r in mine]), median([dec(r["seconds"]) / dec(r["audio_seconds"]) for r in mine])
        facts.append(Fact(key, [seconds, factor, Decimal(len(mine))],
                          f"{show(seconds, 2)} s median device time per clip and a median real-time factor of {show(factor, 2)} ({len(mine)} {'English' if language == 'en' else 'Chinese'} "
                          f"clips, clean and noisy together); {scope_text}", source, setting,
                          "Time from the start of the transcription call to its result, model already loaded; real-time factor is device time over audio length."))
    return facts


def workflow_soak_1202(root: Path) -> list:
    """The second full-workflow soak (2026-12-02 to 12-03, build of 12-02), with the figures of both soaks added up
    (data/evaluation/stage2/workflow-soak-1202 and workflow-soak)."""
    base, first_base = f"{EVAL}/stage2/workflow-soak-1202", f"{EVAL}/stage2/workflow-soak"
    nights, earlier = jsonl(root, f"{base}/nights.ndjson"), jsonl(root, f"{first_base}/nights.ndjson")
    events = jsonl(root, f"{base}/events.ndjson")
    if [n["night"] for n in nights] != list(range(1, len(nights) + 1)):
        raise FactError(f"{base}/nights.ndjson: not nights 1 to {len(nights)} in order")
    passed, failed = [n for n in nights if n["ok"]], [n for n in nights if not n["ok"]]
    if len(failed) != 1 or any(not (n["candidates"] == 9 and n["events"] == n["records"] == n["verified_ok"] == 8 and n["layer_problems"] == 0 and n["exit"] == 0
                                    and n["never_interleaved"] and "HailoRT 5.3.2" in n["hardware"]) for n in passed):
        raise FactError(f"{base}/nights.ndjson: not one failed night and every other with 9 candidates, 8 events, 8 of 8 records verified")
    bad = failed[0]
    after = [n for n in nights if n["night"] > bad["night"]]
    if not after or not all(n["ok"] for n in after) or after[0]["replug_message"] or bad["device_before"] == bad["device_after"] or bad["replug_message"] or bad["jobs"] != 0:
        raise FactError(f"{base}/nights.ndjson: the failed night is not a device error without a replug request followed by only passing nights")
    hours = Decimal((datetime.fromisoformat(nights[-1]["end"]) - datetime.fromisoformat(nights[0]["start"])).total_seconds()) / 3600
    stalls = sum(n["hang"] for n in nights) + sum(n["killed"] for n in nights)
    replugs = sum(n["replug_message"] for n in nights)
    walls = [dec(n["wall_s"]) for n in passed]
    mean = sum(walls) / len(walls)
    drift = (sum(walls[-5:]) / sum(walls[:5]) - 1) * 100
    readings = [json.loads(line)["reading"]["ts0_temperature"] for line in read_text(root / base / "temps.ndjson").splitlines() if line.strip()]
    coolest, hottest = dec(min(readings)), dec(max(readings))
    foreign = sorted({e["data"]["night"] for e in events if e["kind"] == "foreign-python-during-night"})
    earlier_passed = [n for n in earlier if n["ok"]]
    draft_counts = {tuple(sorted(n["methods"].items())) for n in passed + earlier_passed}
    if len(draft_counts) != 1:
        raise FactError(f"{base}/nights.ndjson: the passing nights of both soaks do not share one count per draft method")
    methods = dict(next(iter(draft_counts)))
    if set(methods) != {"ugen300-qwen2-vl-draft", "fixed-template-after-local-rejection"}:
        raise FactError(f"{base}/nights.ndjson: unexpected draft methods {sorted(methods)}")
    prints = {key: {n[key] for n in passed + earlier_passed} for key in ("det_fp", "draft_fp")}
    if any(len({n[key] for n in passed}) != 1 for key in prints) or any(len(v) != 1 for v in prints.values()):
        raise FactError(f"{base}/nights.ndjson: the passing nights do not share one detection and one draft fingerprint with the 11-28 soak")
    total, total_passed = len(nights) + len(earlier), len(passed) + len(earlier_passed)
    source = f"`{base}/nights.ndjson`"
    setting = (f"{ZENBOOK_3A.split(' (3 A)')[0].split(';')[0].replace(' on the Thunderbolt 4 USB-C port of', ' on')}; HailoRT 5.3.2, firmware 5.3.2; "
               "detector `yolox_s_warehouse_v5_o2s_max.hef` and Qwen2-VL-2B HEF; Fast search profile; build of 2026-12-02; same harness as the 11-28 soak; "
               "fresh analysis process per night; each night the demo site of nine "
               "synthetic recordings (`scripts/make_demo_site.py`, one outside the scan window): scan, candidates, visual checks on the chip, "
               "device draft attempts, with two template fallbacks per passing night. The harness also checked events and verified records. "
               "One night started after the previous one ended, 2026-12-02 18:32 to 12-03 04:27")
    return [
        Fact("workflow2.nights", [Decimal(len(passed)), Decimal(len(nights)), Decimal(len(failed)), Decimal(bad["night"])],
             f"{len(passed)} of {len(nights)} back-to-back nights passed and {len(failed)} failed (night {bad['night']}, exit {bad['exit']}); each passing night "
             "ended with exit 0, 9 candidates, 8 events and 8 of 8 event records verified", f"{source}, `{base}/events.ndjson`", setting,
             "Counted from the harness's record of every night; none was left out. Nine candidates and eight events are the same demo site every night: this is repeatability, "
             f"not accuracy. The harness also logged an unrelated Python process on the laptop during {len(foreign)} nights (nights "
             f"{', '.join(str(n) for n in foreign)}; event `foreign-python-during-night`); every one of those nights is counted as it ended."),
        Fact("workflow2.failed_night", [Decimal(bad["night"]), Decimal(bad["exit"]), Decimal(len(after))],
             f"Night {bad['night']} ended with exit {bad['exit']} and no jobs. All {len(after)} subsequent nights passed. The harness flagged a device error "
             f"and recorded a new UGen300 USB address ({bad['device_before']} to {bad['device_after']}). The next night passed with no replug request logged.",
             source, setting, vlm_start_failure(bad, f"{base}/nights.ndjson")),
        Fact("workflow2.hours", [hours, Decimal(len(nights)), Decimal(stalls), Decimal(replugs)],
             f"{show(hours, 2)} hours of back-to-back full-workflow nights ({len(nights)} nights, first start to last end); {stalls} hangs or kills and "
             f"{replugs} replug requests", source, setting, f"A hang is a night folder with no new file for 10 minutes. The failed night (night {bad['night']}) is included in the hours."),
        Fact("workflow2.wall_s", [min(walls), max(walls), mean, abs(drift)],
             f"{show(min(walls), 1)}–{show(max(walls), 1)} s per passing night (mean {show(mean, 1)} s) in the phased run; the last five passing nights' mean is "
             f"{show(abs(drift), 1)}% {'above' if drift >= 0 else 'below'} the first five", source, setting,
             "Drift is the last five passing nights against the first five."),
        Fact("workflow2.temperature", [coolest, hottest],
             f"{show(coolest, 1)} °C lowest and {show(hottest, 1)} °C highest chip temperature (sensor ts0, read between nights)", f"`{base}/temps.ndjson`", setting,
             f"{len(readings)} readings, the first before the first night, then one every sixth night, taken between nights, not during them."),
        Fact("workflow2.fingerprints", [Decimal(len(passed)), Decimal(len(earlier_passed))],
             f"{len(passed)} passing nights share one detection fingerprint and one draft fingerprint, and both are the same two values as on the {len(earlier_passed)} "
             "passing nights of the 11-28 soak", f"{source}, `{first_base}/nights.ndjson`", setting,
             "Computed from the per-night records of both soaks, passing nights only; the failed night has no fingerprints of its own (the harness records a placeholder), "
             "which is why the study's own summary reports them as not identical. Same output on two builds a few days apart is repeatability, not accuracy."),
        Fact("workflow2.combined", [Decimal(total), Decimal(total_passed), Decimal(total - total_passed)],
             f"{total} full-workflow nights across fresh analysis processes, {total_passed} passed and {total - total_passed} failed (soaks of 11-28 and 12-02). "
             "After each device error, the next night passed with no replug request logged.", f"{source}, `{first_base}/nights.ndjson`",
             f"{ZENBOOK_3A}; HailoRT 5.3.2, firmware 5.3.2; detector `yolox_s_warehouse_v5_o2s_max.hef` and Qwen2-VL-2B HEF; "
             "Fast search profile; both soaks used one demo site and a fresh analysis process per night.",
             f"{len(earlier)} nights on 11-28 ({len(earlier_passed)} passed) and {len(nights)} on 12-02 ({len(passed)} passed). The soaks used different application builds."),
        Fact("workflow2.draft_methods", [Decimal(methods["ugen300-qwen2-vl-draft"]), Decimal(methods["fixed-template-after-local-rejection"]),
                                         Decimal(len(passed) + len(earlier_passed))],
             f"{methods['ugen300-qwen2-vl-draft']} device drafts accepted and {methods['fixed-template-after-local-rejection']} template fallbacks "
             f"after the source checks on each of the {len(passed) + len(earlier_passed)} passing nights of both soaks",
             f"{source}, `{first_base}/nights.ndjson`", setting,
             "Counted from the draft methods in every passing night's record; the same nine candidates are drafted every night."),
    ]


REMEDY = f"{EVAL}/stage2/remedy-1208"
REMEDY_RUNS = f"{REMEDY}/device/collected"
TAIPEI = timezone(timedelta(hours=8))


def fixed(value, places: int) -> str:
    """A value rounded half-up to exactly `places` decimals, trailing zeros kept (78.0, not 78)."""
    return format(dec(value).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP), "f")


def iso_time(text: str) -> datetime:
    """An ISO 8601 time; PowerShell writes seven fractional digits, which Python 3.10 does not parse."""
    return datetime.fromisoformat(re.sub(r"(\.\d{6})\d+", r"\1", text))


def verdict_key(reply: dict):
    answer = reply.get("answer")
    return [answer["forklift"], answer["person"]] if answer else None


def remedy_models(root: Path, record: dict, where: str) -> str:
    """The pre-registered HEFs, the VLM pinned as in config/hailo-manifest.json; returns the detector's short hash."""
    models, pinned = record["models"], load(root, "config/hailo-manifest.json")["models"]
    if (record["hailort"] != "5.3.2" or not models["detector"]["sha256"].startswith("14296717d80d")
            or models["vlm"]["sha256"] != pinned["vlm"]["sha256"]):
        raise FactError(f"{where}: not HailoRT 5.3.2 with the pre-registered detector v5 and Qwen2-VL-2B HEFs")
    return models["detector"]["sha256"][:12]


def soak_fingerprints(root: Path) -> set:
    """The one detection and one draft fingerprint of every passing night of the 12-02 workflow soak."""
    passed = [n for n in jsonl(root, f"{EVAL}/stage2/workflow-soak-1202/nights.ndjson") if n["ok"]]
    prints = {(n["det_fp"], n["draft_fp"]) for n in passed}
    if len(prints) != 1:
        raise FactError(f"{EVAL}/stage2/workflow-soak-1202/nights.ndjson: the passing nights do not share one pair of fingerprints")
    return prints


def good_night(attempt: dict, prints: set) -> bool:
    """A first attempt that passed the soak harness's checks: the demo site's 8 events verified, the soaks' fingerprints."""
    totals = attempt["totals"]
    return bool(attempt["ok"] and attempt["exit"] == 0 and not attempt["hang"] and not attempt["killed"]
                and attempt["files_done"] == attempt["jobs"] == 8 and attempt["candidates"] == 9
                and totals["events"] == totals["records"] == totals["verified_ok"] == 8 and totals["layer_problems"] == 0
                and (attempt["det_fp"], attempt["draft_fp"]) in prints)


def remedy_scheduler(root: Path) -> list:
    """E1: detector frames inside each Qwen2-VL-2B verdict call, four arms with scheduler priority 16, 31, 31, 16."""
    base = f"{REMEDY_RUNS}/quick01/scheduler"
    result, controls, runtime = load(root, f"{base}/result.json"), load(root, f"{base}/controls.json"), load(root, f"{base}/runtime.json")
    capabilities = load(root, f"{base}/capabilities.json")
    detector = remedy_models(root, runtime, f"{base}/runtime.json")
    arms = [load(root, f"{base}/arm-{index}.json") for index in range(1, 5)]
    if [arm["priority"] for arm in arms] != [16, 31, 31, 16]:
        raise FactError(f"{base}: the arms did not run at priority 16, 31, 31 and 16")
    solo = [verdict_key(reply) for reply in controls["vlm_alone"]]
    if len(solo) != 8 or not all(solo) or any([verdict_key(reply) for reply in arm["verdicts"]] != solo for arm in arms):
        raise FactError(f"{base}: an arm's verdicts differ from the VLM-only run")
    batch = Decimal(runtime["batch_size"])
    rates, calls = [], []
    for index, arm in enumerate(arms, 1):
        inside = sum(reply["start"] <= end < reply["end"] for reply in arm["verdicts"] for _, end, _ in arm["batches"])
        seconds = sum(dec(reply["end"]) - dec(reply["start"]) for reply in arm["verdicts"])
        rate = batch * inside / seconds
        if abs(rate - dec(result["fps"][str(index)])) > Decimal("1e-6"):
            raise FactError(f"{base}/arm-{index}.json: in-call detector rate {rate} differs from result.json")
        rates.append(rate)
        calls.append(median([dec(reply["end"]) - dec(reply["start"]) for reply in arm["verdicts"]]))
    idle = dec(controls["detector_with_idle_vlm"]["wall_fps"])
    if idle != dec(result["idle_detector_fps"]) or result["outcome"] != "miss" or min(rates[1:3]) >= 40:
        raise FactError(f"{base}/result.json: the idle rate or the outcome does not follow from the arms")
    if not capabilities["detector_methods"]["set_scheduler_priority"] or capabilities["vlm_scheduler_attributes"]:
        raise FactError(f"{base}/capabilities.json: not a priority setter on the detector and none on the VLM")
    return [
        Fact("remedy.overlap_fps", [min(rates), max(rates), idle],
             f"{fixed(min(rates), 2)}–{fixed(max(rates), 2)} FPS for the detector inside Qwen2-VL-2B verdict calls and {fixed(idle, 1)} FPS "
             f"with the VLM loaded but idle; scheduler priority 16, 31, 31 and 16 in the four arms made no measurable difference, "
             f"and all {sum(len(arm['verdicts']) for arm in arms)} verdicts matched the VLM-only run",
             f"`{base}/arm-1.json` to `arm-4.json`, `{base}/controls.json`, `{base}/result.json`",
             f"{ZENBOOK_3A}; HailoRT 5.3.2; detector v5 HEF ({detector}…) and Qwen2-VL-2B HEF in one process on one VDevice, "
             f"each with its own turn lock; a second thread drove detector batches of {batch} back to back; verdicts on 8 fixed central "
             f"crops of `warehouse-1.mp4` frames 30 to 240; `{REMEDY}/device/device_calls.py scheduler`; protocol written before the run",
             f"Rate: {batch} frames per detector batch completed inside a verdict call, over the summed call time; median call "
             f"{fixed(min(calls), 2)}–{fixed(max(calls), 2)} s per arm. The installed HailoRT exposes a priority setter on the detector "
             "and no scheduler setting on the VLM (`capabilities.json`). Stage I target and pre-registered gate, at least 40 FPS in "
             "both priority-31 arms: missed."),
    ]


def remedy_short_calls(root: Path) -> list:
    """E2: detector batches between short verdict calls, six serial arms (long, split, short, short, split, long)."""
    base = f"{REMEDY_RUNS}/quick01/short-calls"
    result, runtime = load(root, f"{base}/result.json"), load(root, f"{base}/runtime.json")
    remedy_models(root, runtime, f"{base}/runtime.json")
    arms = [load(root, f"{base}/arm-{index}.json") for index in range(1, 7)]
    if [arm["kind"] for arm in arms] != ["long", "split", "short", "short", "split", "long"]:
        raise FactError(f"{base}: the arms did not run in the order long, split, short, short, split, long")
    batch = Decimal(runtime["batch_size"])
    answers = [[verdict_key(cycle["verdict"]) for cycle in arm["cycles"]] for arm in arms]
    if len(answers[0]) != 8 or not all(answers[0]) or any(a != answers[0] for a in answers):
        raise FactError(f"{base}: the verdict fields differ between arms")
    measured = {}
    for index, arm in enumerate(arms, 1):
        times = [dec(t) for t in arm["completion_times"]]
        if len(times) - 1 != 8 * 32:
            raise FactError(f"{base}/arm-{index}.json: not 32 detector batches per crop")
        rate = batch * (len(times) - 1) / (times[-1] - times[0])
        gap = max(b - a for a, b in zip(times, times[1:]))
        stored = result["arms"][str(index)]
        if abs(rate - dec(stored["effective_fps"])) > Decimal("1e-6") or abs(gap - dec(stored["max_completion_gap_s"])) > Decimal("1e-6"):
            raise FactError(f"{base}/arm-{index}.json: rate or gap differs from result.json")
        measured.setdefault(arm["kind"], []).append((rate, gap))
    if any(not (cycle["description"] or {}).get("description") or cycle["description"].get("context") != "follow-up"
           for arm in arms if arm["kind"] == "split" for cycle in arm["cycles"]):
        raise FactError(f"{base}: a split arm lacks a follow-up description")
    limit = min(Decimal(5), min(gap for _, gap in measured["long"]) / 2)  # PREREG: 5 s and half the smaller long-arm maximum
    met = {kind: all(rate >= Decimal("16.8") and gap <= limit for rate, gap in measured[kind]) for kind in ("split", "short")}
    if not (met["split"] and met["short"] and result["outcome"] == "pass" and result["short_only_pass"]):
        raise FactError(f"{base}/result.json: the gates do not follow from the arms")
    values, parts = [], []
    for kind, how in (("short", "with only the fast verdict before each crop's detector batches"),
                      ("split", "with the verdict, then the description halfway through the batches"),
                      ("long", "with verdict and description in one call before the batches")):
        low, high = min(r for r, _ in measured[kind]), max(r for r, _ in measured[kind])
        gap = max(g for _, g in measured[kind])
        values += [low, high, gap]
        parts.append(f"{fixed(low, 1)}–{fixed(high, 1)} FPS and {'at most ' if kind == 'short' else ''}{fixed(gap, 1)} s"
                     f"{' between batch completions' if kind == 'short' else ''} {how}")
    return [
        Fact("remedy.short_calls", values,
             f"{parts[0].replace(' FPS and', ' FPS effective detector rate and', 1)}; {parts[1]}; {parts[2]}; "
             "the verdict fields matched in all six arms",
             f"`{base}/arm-1.json` to `arm-6.json`, `{base}/result.json`",
             f"{ZENBOOK_3A}; HailoRT 5.3.2; detector v5 HEF and Qwen2-VL-2B HEF in one process on one VDevice; the 8 crops of "
             f"`remedy.overlap_fps`, each followed by 32 detector batches of {batch} frames ({8 * 32 * batch} frames per arm), one call at a time; "
             f"arms in the order long, split, short, short, split, long; `{REMEDY}/device/device_calls.py short-calls`; protocol written before the run",
             "Effective rate: detector frames over the arm's elapsed time, verdict and description calls included; a gap is the time "
             "between consecutive batch completions, from the arm's start. Pre-registered gates for split and for short only "
             f"(at least 16.8 FPS, gaps of at most {fixed(limit, 1)} s, verdicts equal to both long arms, follow-up descriptions for split): "
             "both passed. The calls take turns: no detector frame runs during a VLM call."),
    ]


def remedy_capacity(root: Path) -> list:
    """E3: the 12 MEVA clips of meva.device_rate replayed three times as a phased night, against an ideal-overlap bound."""
    base = f"{REMEDY_RUNS}/cap02"
    result, inputs, provenance = load(root, f"{base}/result.json"), load(root, f"{base}/meva-inputs.json"), load(root, f"{base}/provenance.json")
    remedy_models(root, provenance, f"{base}/provenance.json")
    clips = load(root, f"{EVAL}/stage2/meva-new-site/clips.json")["clips"]
    if len(inputs) != 12 or sorted(inputs.values()) != sorted(clip["sha256"] for clip in clips) or not result["inputs_unchanged"]:
        raise FactError(f"{base}/meva-inputs.json: not the 12 unchanged MEVA clips of meva-new-site/clips.json")
    runs = result["runs"]
    if len(runs) != 3 or result["outcome"] != "pass":
        raise FactError(f"{base}/result.json: not three replays with a recorded outcome")
    walls, ideals, footage, checks, phases = [], [], Decimal(0), set(), []
    for index, run in enumerate(runs, 1):
        night = load(root, f"{base}/meva-{index}/night-summary.json")
        verdicts = night["verdicts"]
        if not (run["valid"] and run["exit"] == 0 and night["exit_code"] == 0 and night["phases_never_interleaved"]
                and night["files"] == night["files_done"] == 12 and night["drafts"] == "on-open" and not verdicts.get("unavailable")
                and night["candidates"] == verdicts.get("confirmed", 0) + verdicts.get("check-suggested", 0)
                and abs(dec(night["footage_s"]) - Decimal("3600.5")) <= 1 and "(3 A)" in night["conditions"]):
            raise FactError(f"{base}/meva-{index}/night-summary.json: not a complete phased replay of the 12 clips at 3 A")
        wall = dec(run["seconds"])
        detection, visual = (dec(night["phase_totals"][phase]["seconds"]) for phase in ("detection", "visual_check"))
        ideals.append(max(Decimal(0), wall - detection - visual) + max(detection, visual))
        walls.append(wall)
        footage += dec(night["footage_s"])
        checks.add(night["candidates"])
        phases.append((detection, visual))
    pooled = footage / sum(walls)  # footage seconds per wall second = camera-hours per hour
    if abs(pooled - dec(result["pooled_camera_hours_per_hour"])) > Decimal("1e-9") or len(checks) != 1:
        raise FactError(f"{base}/result.json: the pooled rate does not follow from the replays")
    if any(visual >= detection for detection, visual in phases):
        raise FactError(f"{base}: the visual checks are not the shorter phase of every replay, as the note states")
    workload = Decimal(14 * 12)
    hours = workload / pooled
    cut = [(wall - ideal) / wall * 100 for wall, ideal in zip(walls, ideals)]
    shown = ", ".join(fixed(w, 1) for w in walls[:-1]) + f" and {fixed(walls[-1], 1)}"
    return [
        Fact("remedy.capacity", [pooled, Decimal(len(inputs)), *walls, workload, Decimal(14), Decimal(12), hours,
                                 min(ideals), max(ideals), min(cut), max(cut)],
             f"{fixed(pooled, 2)} camera-hours per hour pooled over three fresh replays of one camera-hour per replay from {len(inputs)} "
             f"non-warehouse cameras ({shown} s), so {workload} camera-hours (14 cameras × 12 h) would take {fixed(hours, 2)} h; ideal overlap of "
             f"detection and visual checks would give {fixed(min(ideals), 1)}–{fixed(max(ideals), 1)} s per replay, {fixed(min(cut), 1)}–{fixed(max(cut), 1)}% less",
             f"`{base}/result.json`, `{base}/meva-1/night-summary.json` to `meva-3/night-summary.json`, `{base}/meva-inputs.json`",
             f"{ZENBOOK_3A}; HailoRT 5.3.2; detector v5 HEF and Qwen2-VL-2B HEF; the 12 five-minute MEVA clips (CC BY 4.0) of `meva.device_rate`, "
             "their hashes recorded before and checked after the runs; a phased night (detection, then visual checks) through the timing helper "
             "of the workflow soaks, 1 frame/s, drafts on open, a fresh process and runtime per replay, timed from launch to exit; "
             f"`{REMEDY}/device/workflow.py capacity`; protocol written before the run",
             f"Pre-registered gate, at least 16.8 camera-hours per hour (168 camera-hours in 10 h): passed. Each replay checked its "
             f"{checks.pop()} candidates. Ideal overlap keeps the rest of the wall time and removes the shorter phase, the visual checks "
             f"({fixed(min(v for _, v in phases), 1)}–{fixed(max(v for _, v in phases), 1)} s against "
             f"{fixed(min(d for d, _ in phases), 1)}–{fixed(max(d for d, _ in phases), 1)} s of detection). The released scan command "
             "took 206 s on the same clips (`meva.device_rate`), a different harness."),
    ]


def remedy_smoke(root: Path, prints: set) -> list:
    """E4 smoke: one demo night through the soak controller, retries off."""
    base = f"{REMEDY_RUNS}/smoke01"
    result, attempt = load(root, f"{base}/result.json"), load(root, f"{base}/n001-first/attempt.json")
    verify, night = load(root, f"{base}/n001-first/out/verify.json"), load(root, f"{base}/n001-first/out/night-summary.json")
    remedy_models(root, load(root, f"{base}/provenance.json"), f"{base}/provenance.json")
    if (result["mode"] != "soak-smoke" or result["logical_nights"] != 1 or result["raw_successes"] != 1 or not good_night(attempt, prints)
            or verify["totals"] != attempt["totals"] or not night["phases_never_interleaved"] or night["exit_code"] != 0
            or "firmware 5.3.2" not in night["hardware"] or "HailoRT 5.3.2" not in night["hardware"]):
        raise FactError(f"{base}: not one passing night with the soaks' fingerprints")
    # The flag is false because the controller script changed during the run; every other tracked input kept its hash.
    before = load(root, f"{base}/provenance.json")["files"]
    after = load(root, f"{REMEDY_RUNS}/soak01-partial/provenance.json")["files"]
    changed = sorted(name for name in before if before[name] != after.get(name))
    if result["recorded_inputs_unchanged"] or [name.replace("\\", "/").rsplit("/", 1)[-1] for name in changed] != ["workflow.py"]:
        raise FactError(f"{base}/provenance.json: changed inputs {changed}, expected only the controller script")
    totals = attempt["totals"]
    return [
        Fact("remedy.smoke", [Decimal(1), dec(attempt["seconds"]), Decimal(night["files_done"]), Decimal(night["files"]),
                              Decimal(attempt["candidates"]), Decimal(totals["events"]), Decimal(totals["verified_ok"]), Decimal(totals["records"])],
             f"1 demo night in {fixed(attempt['seconds'], 0)} s from launch to exit: {night['files_done']} of {night['files']} recordings "
             f"scanned (one lies outside the scan window), {attempt['candidates']} candidates, {totals['events']} events and "
             f"{totals['verified_ok']} of {totals['records']} event records verified, with the detection and draft fingerprints of the 12-02 soak",
             f"`{base}/n001-first/attempt.json`, `{base}/n001-first/out/verify.json`, `{base}/n001-first/out/night-summary.json`, `{base}/result.json`",
             f"{ZENBOOK_3A}; HailoRT 5.3.2, firmware 5.3.2; detector v5 HEF and Qwen2-VL-2B HEF; the soak controller "
             f"`{REMEDY}/device/workflow.py soak-smoke` around the inner night harness of the 11-28 and 12-02 soaks; retries off",
             "The run's smoke_pass flag is false: its check that the tracked inputs stayed unchanged covers the controller script, which was "
             "edited during the run (see the folder's README). Its recorded hash differs from soak01's; every other tracked input hash is the same."),
    ]


def soak_window(events: list) -> tuple:
    """First night start and last event of a soak controller's events.ndjson, as +08:00 times."""
    started = [e for e in events if e["kind"] == "started"] or events
    return iso_time(started[0]["utc"]).astimezone(TAIPEI), iso_time(events[-1]["utc"]).astimezone(TAIPEI)


def remedy_soak01(root: Path, prints: set) -> tuple:
    """E4 first 12-hour attempt: stopped by the controller's own error after 30 passing nights."""
    base = f"{REMEDY_RUNS}/soak01-partial"
    events, result = jsonl(root, f"{base}/events.ndjson"), load(root, f"{base}/result.json")
    remedy_models(root, load(root, f"{base}/provenance.json"), f"{base}/provenance.json")
    nights = [e for e in events if e["kind"] == "logical-night"]
    attempts = [e for e in events if e["kind"] == "attempt"]
    errors = [e for e in events if e["kind"] == "experiment-error"]
    started = [e for e in events if e["kind"] == "started"]
    if ([n["night"] for n in nights] != list(range(1, len(nights) + 1)) or len(attempts) != len(nights)
            or any(n["retry"] is not None or not n["raw_ok"] for n in nights) or not all(good_night(a, prints) for a in attempts)):
        raise FactError(f"{base}/events.ndjson: not consecutive first-attempt nights that all passed")
    if (len(started) != len(nights) + 1 or len(errors) != 1 or events[-1] is not errors[0]
            or result.get("outcome") != "incomplete" or not result["error"].startswith("FileNotFoundError")):
        raise FactError(f"{base}: not one more night started and then a FileNotFoundError in the controller")
    last = len(nights) + 1
    stages = read_text(root / f"{base}/n{last:03d}-first/stages.txt").splitlines()
    console = read_text(root / f"{base}/n{last:03d}-first/console.log")
    if not stages[-1].endswith(" end 0") or '"verified_ok": 8' not in console or "firmware 5.3.2" not in console:
        raise FactError(f"{base}/n{last:03d}-first: the night did not end with exit 0 and 8 verified records")
    lag = (iso_time(errors[0]["utc"]) - iso_time(stages[-1].split(" ", 1)[0])).total_seconds()
    if not 0 <= lag < 5:
        raise FactError(f"{base}: the controller error is not right after night {last} ended")
    hours = (dec(nights[-1]["first"]["end_tick"]) - dec(nights[0]["first"]["start_tick"])) / 3600
    addresses = {a["device_before"] for a in attempts} | {a["device_after"] for a in attempts}
    if len(addresses) != 1:
        raise FactError(f"{base}/events.ndjson: the UGen300 changed its USB address during the run")
    begin, end = soak_window(events)
    source = f"`{base}/events.ndjson`, `{base}/n{last:03d}-first/stages.txt`, `{base}/n{last:03d}-first/console.log`, `{base}/result.json`"
    fact = Fact("remedy.soak01_partial", [Decimal(len(nights)), Decimal(len(nights)), hours],
                f"{len(nights)} of {len(nights)} full-workflow nights passed on the first attempt in {fixed(hours, 2)} h (first start to the "
                f"end of night {len(nights)}); night {last} also ended with exit 0 and 8 of 8 event records verified, then the experiment "
                f"harness stopped {fixed(lag, 2)} s later on its own error while walking the folder the night had just deleted",
                source,
                f"{ZENBOOK_3A}; HailoRT 5.3.2, firmware 5.3.2; detector v5 HEF and Qwen2-VL-2B HEF; the inner night harness of the 11-28 "
                f"and 12-02 soaks (demo site, fresh analysis process, event verification, fingerprints) under the soak controller "
                f"`{REMEDY}/device/workflow.py soak`; {begin:%Y-%m-%d %H:%M} to {end:%H:%M} +08:00",
                f"Each passing night: exit 0, 9 candidates, 8 of 8 event records verified, the 12-02 soak's fingerprints. No night needed "
                f"a retry and the UGen300 kept one USB address ({addresses.pop()}). The controller's file-activity watcher walked the "
                "night folder while the night harness's cleanup deleted it and raised FileNotFoundError; the fixed controller tolerates "
                "a folder that vanishes mid-walk, and the 12-hour run restarted as soak02. A stopped run cannot pass the 12-hour gate.")
    return fact, (begin, end)


def netwatch(root: Path, relative: str, key: str, label: str, window: tuple) -> Fact:
    """Offline check: TCP connections and UDP endpoints owned by python or ffmpeg processes, sampled during a soak."""
    rows = jsonl(root, relative)
    times = [iso_time(row["t"]) for row in rows]
    connections = sum(len(row["conns"]) for row in rows)
    active = sum(row["nproc"] > 0 for row in rows)
    gaps = [Decimal(str((b - a).total_seconds())) for a, b in zip(times, times[1:])]
    begin, end = window
    if times != sorted(times) or times[0] > end or times[-1] < end:
        raise FactError(f"{relative}: the samples do not cover the end of {label}")
    lead = (times[0] - begin).total_seconds()
    first, last = times[0].astimezone(TAIPEI), times[-1].astimezone(TAIPEI)
    span = (f"{first:%H:%M:%S} to {last:%H:%M:%S} on {first:%Y-%m-%d}" if first.date() == last.date()
            else f"{first:%Y-%m-%d %H:%M:%S} to {last:%Y-%m-%d %H:%M:%S}")
    return Fact(key, [Decimal(connections), Decimal(len(rows)), Decimal(active), min(gaps), max(gaps)],
                f"{connections} TCP connections or UDP endpoints owned by a python, pythonw, ffmpeg or ffprobe process in {len(rows)} samples, "
                f"{active} of them with such a process running, taken every {fixed(min(gaps), 1)}–{fixed(max(gaps), 1)} s from "
                f"{span} (+08:00), covering {label} ({begin:%H:%M} to {end:%H:%M})",
                f"`{relative}`, `{REMEDY}/device/netwatch.ps1`",
                "The same laptop as the soak; `netwatch.ps1` in a separate PowerShell process, Get-NetTCPConnection and Get-NetUDPEndpoint "
                "without admin rights, the soak's own Python included",
                "Wi-Fi stayed on for remote access, so the laptop had a network throughout. A connection opened and closed between two samples "
                f"would not be seen. The first sample came {abs(lead):.0f} s {'after' if lead >= 0 else 'before'} the soak's first night started"
                f"{'; sampling continued after the soak stopped' if last > end + timedelta(seconds=60) else ''}.")


def remedy_soak02(root: Path, prints: set) -> list:
    """The restarted 12-hour soak, once its records are copied to remedy-1208/soak02/ (events.ndjson and result.json as the
    controller writes them, netwatch/samples.ndjson optional). No fact until then."""
    base = f"{REMEDY}/soak02"
    if not (root / base / "events.ndjson").is_file():
        return []
    events = jsonl(root, f"{base}/events.ndjson")
    result = load(root, f"{base}/result.json") if (root / base / "result.json").is_file() else {}
    nights = [e for e in events if e["kind"] == "logical-night"]
    if not nights or [n["night"] for n in nights] != list(range(1, len(nights) + 1)):
        raise FactError(f"{base}/events.ndjson: not logical nights 1 to {len(nights)} in order")
    # Counted by the controller's own flags; a night it passed must also meet the demo site's checks.
    if any(not good_night(n["retry"] or n["first"], prints) for n in nights if n["policy_ok"]) or \
            any(not good_night(n["first"], prints) for n in nights if n["raw_ok"]):
        raise FactError(f"{base}/events.ndjson: a night counted as passing lacks 8 verified records or the soaks' fingerprints")
    raw, policy = sum(bool(n["raw_ok"]) for n in nights), sum(bool(n["policy_ok"]) for n in nights)
    retried = [n for n in nights if n["retry"] is not None]
    recovered = sum(bool(n["policy_ok"]) for n in retried)
    hours = (dec(nights[-1]["first"]["end_tick"]) - dec(nights[0]["first"]["start_tick"])) / 3600
    complete = result.get("mode") == "soak"
    if complete and (result["logical_nights"] != len(nights) or result["raw_successes"] != raw
                     or result["policy_successes"] != policy or result["retried"] != len(retried)):
        raise FactError(f"{base}/result.json: the counts do not follow from events.ndjson")
    begin, end = soak_window(events)
    if complete:
        outcome = (f"pre-registered raw gate {'passed' if result['raw_pass'] else 'missed'} and policy gate "
                   f"{'passed' if result['policy_pass'] else 'missed'}; the controller ended on: {result['reason']}")
    elif result:
        outcome = f"the run stopped before its scheduled end ({result.get('error', 'no error recorded')})"
    else:
        outcome = "the run had not ended when the records were copied"
    passed = [n["first"]["seconds"] for n in nights if n["raw_ok"]]
    notes = [f"The {len(passed)} first attempts that passed took {fixed(median(passed), 0)} s each at the median "
             f"({fixed(min(passed), 0)}–{fixed(max(passed), 0)} s) from launch to exit."] if passed else []
    for n in nights:
        if n["raw_ok"]:
            continue
        first, retry = n["first"], n["retry"]
        moved = (f"; the UGen300 then enumerated at a new USB address ({first['device_before']} to {first['device_after']})"
                 if first["device_before"] != first["device_after"] else "")
        after = ("It was not retried." if retry is None else
                 f"Its retry {'passed' if n['policy_ok'] else 'failed'} in {fixed(retry['seconds'], 0)} s"
                 + (f" and added {fixed(n['retry_added_s'], 0)} s to the run." if n.get("retry_added_s") is not None else "."))
        notes.append(f"Night {n['night']}'s first attempt counts as a raw failure: it exited {first['exit']} after "
                     f"{fixed(first['seconds'], 0)} s with {first['jobs']} jobs started{moved}. {after}")
    facts = [Fact("remedy.soak02", [Decimal(raw), Decimal(len(nights)), Decimal(policy), Decimal(len(nights)), hours],
                  f"{raw} of {len(nights)} logical nights passed on the first attempt and {policy} of {len(nights)} after at most one retry, "
                  f"over {fixed(hours, 2)} h (first start to the last first attempt's end); {len(retried)} retried, {recovered} recovered; {outcome}",
                  f"`{base}/events.ndjson`" + (f", `{base}/result.json`" if result else ""),
                  f"{ZENBOOK_3A}; HailoRT 5.3.2; the fixed soak controller `{REMEDY}/device/workflow.py soak`, otherwise as "
                  f"`remedy.soak01_partial`; {begin:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} +08:00",
                  "Counted from the controller's record of every logical night; a passing night has 9 candidates, 8 of 8 event records "
                  "verified and the 12-02 soak's fingerprints. A retry follows only a VLM start-up failure, once, in a fresh process (PREREG.md)."
                  + "".join(" " + note for note in notes))]
    if (root / base / "netwatch" / "samples.ndjson").is_file():
        facts.append(netwatch(root, f"{base}/netwatch/samples.ndjson", "remedy.offline_soak02", "soak02", (begin, end)))
    return facts


POST = f"{REMEDY}/post1208"
POST_SETTING = (f"{ZENBOOK_3A}; HailoRT 5.3.2, firmware 5.3.2; no other workload; one experiment at a time through "
                f"`{POST}/run2.py`; protocol in `{POST}/PREREG2.md`, written before the runs")


def post_run(root: Path, name: str) -> dict:
    """A finished post-soak experiment: its result.json, which must record the pre-registered target as missed or met."""
    result = load(root, f"{POST}/{name}/result.json")
    if result["mode"] != name or result["status"] not in ("target_missed", "target_met") \
            or result["target_met"] != (result["status"] == "target_met"):
        raise FactError(f"{POST}/{name}/result.json: not a finished {name} run with a recorded target outcome")
    return result


def remedy_strict_prompt(root: Path) -> list:
    """E5: the shipped look-v2-fast prompt against the strict Stage I look-v3 prompt on the 216 frozen 3 A benchmark crops."""
    base = f"{POST}/E5"
    result, settings = post_run(root, "E5"), load(root, f"{base}/settings.json")
    rows = jsonl(root, f"{base}/answers.jsonl")
    bench = f"{EVAL}/stage2/device/look-fast-bench-3a"
    items = {i["item_id"]: i for i in load(root, f"{bench}/items_test.json")["items"]}
    natural = {k: i for k, i in items.items() if i["group"] in ("natural_true", "natural_false")}
    pinned = load(root, "config/hailo-manifest.json")["models"]["vlm"]["sha256"]
    prompts = settings["prompts"]
    if (settings["model"]["sha256"] != pinned or settings["identity"]["hailort_version"] != "5.3.2" or settings["seed"] != 19
            or prompts["look-v3"]["sha256"] != "c66630a1fd5c2b30c4d186351ef3c3cc7234e10cc3860f0d10efb807078dc935"
            or prompts["look-v2-fast"]["max_tokens"] != 6 or prompts["look-v3"]["max_tokens"] != 160):
        raise FactError(f"{base}/settings.json: not the pinned Qwen2-VL-2B HEF with the pre-registered prompts and seed")
    arms = {}
    for arm in ("look-v2-fast", "look-v3"):
        mine = {r["id"]: r for r in rows if r["prompt"] == arm}
        if (len(mine) != sum(r["prompt"] == arm for r in rows) or set(mine) != set(natural)
                or any(r["crop_sha256"] != natural[k]["crop_sha256"] or r["label"] != natural[k]["label"] for k, r in mine.items())):
            raise FactError(f"{base}/answers.jsonl: {arm} did not answer each of the 216 frozen benchmark crops once, with its label")
        real = [r for r in mine.values() if r["label"] == 1]
        false = [r for r in mine.values() if r["label"] == 0]
        key = lambda r: verdict_key(r) if r.get("answer") else None
        arms[arm] = {
            "real": len(real), "false": len(false),
            "kept": sum(key(r) == ["yes", "yes"] for r in real),
            "rejected": sum(key(r) is not None and "no" in key(r) for r in false),
            "bad_real": sum(key(r) is None for r in real), "bad_false": sum(key(r) is None for r in false),
            "seconds": median(r["seconds"] for r in mine.values()), "ttft": median(r["ttft_s"] for r in mine.values()),
        }
        stored = result["measurement"]["arms"][arm]
        a = arms[arm]
        if ((stored["real_total"], stored["false_total"], stored["real_kept"], stored["false_rejected"], stored["unparseable_real"],
             stored["unparseable_false"]) != (a["real"], a["false"], a["kept"], a["rejected"], a["bad_real"], a["bad_false"])
                or dec(stored["seconds_per_crop_median"]) != a["seconds"] or dec(stored["ttft_median_s"]) != a["ttft"]):
            raise FactError(f"{base}/result.json: the {arm} counts or medians do not follow from answers.jsonl")
    fast, strict = arms["look-v2-fast"], arms["look-v3"]
    more, fewer = strict["rejected"] - fast["rejected"], fast["kept"] - strict["kept"]
    met = more >= 12 and fewer <= 5 and fast["bad_real"] + fast["bad_false"] == 0  # PREREG2.md E5
    if met != result["target_met"] or (fast["real"], fast["false"]) != (104, 112):
        raise FactError(f"{base}/result.json: the target outcome does not follow from the answers")
    slower = strict["seconds"] / fast["seconds"]
    return [
        Fact("remedy.strict_prompt",
             [Decimal(len(natural)), Decimal(fast["real"]), Decimal(fast["false"]), Decimal(fast["kept"]), Decimal(fast["real"]),
              Decimal(fast["rejected"]), Decimal(fast["false"]), fast["seconds"], Decimal(strict["kept"]), Decimal(strict["real"]),
              Decimal(strict["rejected"]), Decimal(strict["false"]), strict["seconds"], Decimal(strict["bad_real"]),
              Decimal(strict["bad_false"]), Decimal(more), Decimal(fewer), slower],
             f"Pre-registered target {'met' if met else 'missed'}: on the same {len(natural)} frozen crops, mostly rendered scenes ({fast['real']} true "
             f"person-forklift pairs, {fast['false']} false candidates), the shipped fast prompt (look-v2-fast) kept {fast['kept']} of "
             f"{fast['real']} true pairs and rejected {fast['rejected']} of {fast['false']} false candidates, {fixed(fast['seconds'], 2)} s "
             f"per crop at the median; the strict Stage I prompt (look-v3) kept {strict['kept']} of {strict['real']} and rejected "
             f"{strict['rejected']} of {strict['false']}, {fixed(strict['seconds'], 2)} s per crop, with {strict['bad_real']} real and "
             f"{strict['bad_false']} false answer unparseable. The strict prompt rejects {more} more false candidates but keeps {fewer} "
             f"fewer true pairs and is {fixed(slower, 1)} times slower, so the fast prompt stays",
             f"`{base}/answers.jsonl`, `{base}/result.json`, `{base}/settings.json`, `{bench}/items_test.json`",
             f"{POST_SETTING}; Qwen2-VL-2B HEF `{pinned[:12]}…` loaded once, greedy, seed {settings['seed']}; look-v2-fast "
             f"`{prompts['look-v2-fast']['sha256'][:12]}` ({prompts['look-v2-fast']['max_tokens']} tokens, two-word parser) and look-v3 "
             f"`{prompts['look-v3']['sha256'][:12]}` ({prompts['look-v3']['max_tokens']} tokens, JSON parser), alternating which runs "
             f"first; the {len(natural)} natural candidates of `device3a.fast_bench`; `{POST}/look_trials.py`",
             f"A real pair is kept when both fields are yes; a false candidate is rejected when a parseable answer has a no. Pre-registered "
             f"target (PREREG2.md E5): at least 12 more false candidates rejected with at most 5 fewer true pairs kept, and every fast "
             f"answer parseable: {'met' if met else 'missed'}. The fast arm repeats `device3a.fast_bench` (103 kept, 18 rejected, "
             f"1.99 s per crop). Median first-token time {fixed(fast['ttft'], 3)} s (fast) and {fixed(strict['ttft'], 3)} s (strict); "
             "generation time only, the model load timed separately."),
    ]


def remedy_crop_ttft(root: Path) -> list:
    """E10: first-token time and verdicts of look-v2-fast on the 148 Stage I crops at long-side caps of 448, 336 and 224 px."""
    base = f"{POST}/E10"
    result, settings = post_run(root, "E10"), load(root, f"{base}/settings.json")
    rows = jsonl(root, f"{base}/answers.jsonl")
    # The reference file holds a verdict row and a describe row per crop, under the same id; only the verdicts are compared.
    reference = {r["id"]: r for r in jsonl(root, f"{EVAL}/stage2/device/zenbook-3a/look_fast_answers.jsonl")
                 if r.get("mode") == "look-v2-fast"}
    pinned = load(root, "config/hailo-manifest.json")["models"]["vlm"]["sha256"]
    if settings["model"]["sha256"] != pinned or settings["identity"]["hailort_version"] != "5.3.2":
        raise FactError(f"{base}/settings.json: not the pinned Qwen2-VL-2B HEF on HailoRT 5.3.2")
    caps, cells = [448, 336, 224], []
    stored = {arm["crop_long_side_cap"]: arm for arm in result["measurement"]["arms"] if arm["prompt"] == "look-v2-fast"}
    for cap in caps:
        mine = {r["id"]: r for r in rows if r["prompt"] == "look-v2-fast" and r["crop_long_side_cap"] == cap}
        if set(mine) != set(reference) or any(r["crop_sha256"] != reference[k]["crop_sha256"] for k, r in mine.items()):
            raise FactError(f"{base}/answers.jsonl: the {cap} px cell is not the 148 hash-checked Stage I crops")
        same = sum(r.get("answer") is not None and verdict_key(r) == verdict_key(reference[k]) for k, r in mine.items())
        cell = {"cap": cap, "crops": len(mine), "same": same, "ttft": median(r["ttft_s"] for r in mine.values()),
                "seconds": median(r["seconds"] for r in mine.values())}
        arm = stored[cap]
        if (arm["crops"], arm["verdicts_identical"], arm["ttft_samples"]) != (cell["crops"], same, len(mine)) \
                or dec(arm["ttft_median_s"]) != cell["ttft"] or dec(arm["seconds_per_crop_median"]) != cell["seconds"] \
                or arm["reference_gate_pass"] != (same == len(mine)):
            raise FactError(f"{base}/result.json: the {cap} px cell does not follow from answers.jsonl")
        cells.append(cell)
    short = {cap: sum(r.get("answer") is not None for r in rows if r["prompt"] == "short" and r["crop_long_side_cap"] == cap)
             for cap in caps}
    dev = {cap: sum(r["prompt"] == "short" and r["crop_long_side_cap"] == cap for r in rows) for cap in caps}
    qualified = all(short[cap] == dev[cap] == 30 for cap in caps)
    if {str(c): n for c, n in short.items()} != result["measurement"]["short_dev_parseable_of_30"] \
            or qualified != result["measurement"]["short_test_eligible"] or set(dev.values()) != {30}:
        raise FactError(f"{base}/result.json: the shorter prompt's qualification does not follow from answers.jsonl")
    control = cells[0]
    faster = [c for c in cells[1:] if c["same"] == c["crops"] and c["ttft"] <= control["ttft"] * Decimal("0.9")]
    met = bool(faster) and control["same"] == control["crops"]
    if met != result["target_met"]:
        raise FactError(f"{base}/result.json: the target outcome does not follow from the cells")
    per_crop = {c["seconds"] for c in cells}
    seconds_values = [cells[0]["seconds"]] if len(per_crop) == 1 else [c["seconds"] for c in cells]
    seconds_text = (f"{fixed(cells[0]['seconds'], 3)} s per crop at the median in all three" if len(per_crop) == 1 else
                    ", ".join(fixed(c["seconds"], 3) for c in cells[:-1]) + f" and {fixed(cells[-1]['seconds'], 3)} s per crop at the median")
    total = control["crops"]
    return [
        Fact("remedy.crop_ttft",
             [Decimal(total), *[Decimal(c) for c in caps], *[c["ttft"] for c in cells], *seconds_values,
              *[Decimal(c["same"]) for c in cells], Decimal(total), *[Decimal(short[c]) for c in caps], Decimal(30)],
             f"Pre-registered target {'met' if met else 'missed'}: on {total} Stage I crops with the shipped prompt (look-v2-fast) "
             f"capped at a long side of {caps[0]}, {caps[1]} and {caps[2]} px, the median first-token time was "
             f"{fixed(cells[0]['ttft'], 3)}, {fixed(cells[1]['ttft'], 3)} and {fixed(cells[2]['ttft'], 3)} s and {seconds_text}; "
             f"{cells[0]['same']}, {cells[1]['same']} and {cells[2]['same']} of {total} verdicts equal to the reference, so smaller crops "
             f"changed verdicts without saving time. The shorter prompt parsed in both fields on {short[448]}, {short[336]} and "
             f"{short[224]} of 30 development crops, failed qualification and was not tested",
             f"`{base}/answers.jsonl`, `{base}/result.json`, `{base}/settings.json`, "
             f"`{EVAL}/stage2/device/zenbook-3a/look_fast_answers.jsonl`",
             f"{POST_SETTING}; Qwen2-VL-2B HEF `{pinned[:12]}…` loaded once, fixed 336×336 input, greedy; look-v2-fast "
             f"(6 tokens); crops shrunk to the cap keeping their aspect ratio, never enlarged, then padded and resized as in production; "
             f"`{POST}/look_trials.py`",
             "First-token time is measured on the host from the start of generation to the first token. Gate (PREREG2.md E10): "
             "148 of 148 verdicts equal to the stored device answers of `device3a` for each cell; target: an alternative that passes "
             "the gate with a median first-token time at least 10% below the 448 px control: "
             f"{'met' if met else 'missed'}. The tensor size and number of vision tokens are the same at every cap. Hailo publishes "
             f"{fixed(result['measurement']['published_hailo_ttft_s'], 2)} s for Qwen2-VL-2B on Hailo-10H under its own benchmark conditions."),
    ]


def remedy_replay(root: Path) -> list:
    """E8: a clean demo night, then five trials that kill the analysis worker once and replay the whole night."""
    base = f"{POST}/E8"
    result = post_run(root, "E8")
    pinned = load(root, "config/hailo-manifest.json")["models"]
    clean, trials = result["clean"], result["trials"]
    if (result["identity"]["hailort_version"] != "5.3.2" or result["models"]["vlm"]["sha256"] != pinned["vlm"]["sha256"]
            or not result["models"]["detector"]["sha256"].startswith("14296717d80d")):
        raise FactError(f"{base}/result.json: not HailoRT 5.3.2 with the pre-registered detector v5 and Qwen2-VL-2B HEFs")
    marks = ("detection_fingerprint", "draft_fingerprint", "candidate_fingerprint", "event_fingerprint", "verified_record_fingerprint")

    def complete(night: dict) -> bool:
        totals = night["totals"]
        return bool(night["exit"] == 0 and night["complete_artifacts"] and night["jobs"] == night["files_done"] == 8
                    and totals["candidates"] == 9 and totals["events"] == totals["records"] == totals["verified_ok"] == 8
                    and totals["layer_problems"] == 0 and night["phases_never_interleaved"])

    prints = soak_fingerprints(root)
    if not complete(clean) or (clean["detection_fingerprint"], clean["draft_fingerprint"]) not in prints:
        raise FactError(f"{base}/result.json: the clean control is not a complete night with the soaks' fingerprints")
    reference = collections.Counter(tuple(k) for k in clean["candidate_keys"])
    kills, replays, gaps, ends, natural = [], [], [], [], []
    for trial in trials:
        cut, attempt, replay = trial["injection"], trial["interrupted"], trial["replay"]
        counted = collections.Counter(tuple(k) for k in replay["candidate_keys"])
        lost = sum((reference - counted).values())
        extra = sum(n for k, n in (counted - reference).items() if k not in reference)
        duplicated = sum(n for k, n in (counted - reference).items() if k in reference)
        if (lost, extra, duplicated) != (trial["lost_candidates"], trial["extra_candidates"], trial["duplicated_candidates"]):
            raise FactError(f"{base}/result.json: trial {trial['number']}'s candidate counts do not follow from its candidate keys")
        valid = complete(replay) and all(replay[m] == clean[m] for m in marks) and lost == extra == duplicated == 0
        start = dec(attempt["end_tick"]) - dec(attempt["seconds"])
        end_to_end = dec(replay["end_tick"]) - start
        if abs(end_to_end - dec(trial["time_to_completed_night_s"])) > Decimal("0.01"):
            raise FactError(f"{base}/result.json: trial {trial['number']}'s time to a completed night does not follow from its ticks")
        if cut["killed"] and attempt["exit"] == 137:
            gap = dec(replay["end_tick"]) - dec(cut["injection_tick"])
            if abs(gap - dec(trial["kill_to_completed_night_s"])) > Decimal("0.001"):
                raise FactError(f"{base}/result.json: trial {trial['number']}'s kill-to-completion time does not follow from its ticks")
            kills.append((trial["number"], dec(cut["actual_worker_elapsed_s"])))
            gaps.append(gap)
        else:
            natural.append(trial)
        if valid:
            replays.append(trial["number"])
        ends.append(end_to_end)
    met = len(kills) == len(trials) == 5 and len(replays) == 5 and max(ends) <= 900  # PREREG2.md E8
    if (met != result["target_met"] or result["successful_kills"] != len(kills) or result["completed_replays"] != len(replays)
            or len(natural) != len(trials) - len(kills)):
        raise FactError(f"{base}/result.json: the target outcome or the counts do not follow from the trials")
    values = [Decimal(len(kills)), Decimal(len(trials)), *[at for _, at in kills], Decimal(137)]
    text = (f"Pre-registered target {'met' if met else 'missed'}: {len(kills)} of {len(trials)} planned kills of the analysis worker "
            f"confirmed, at " + ", ".join(fixed(at, 1) for _, at in kills[:-1]) + f" and {fixed(kills[-1][1], 1)} s after its launch "
            "(exit 137)")
    for trial in natural:
        attempt = trial["interrupted"]
        values += [Decimal(trial["number"]), dec(attempt["seconds"]), Decimal(attempt["exit"]), dec(trial["planned_worker_elapsed_s"])]
        moved = (" with the UGen300 enumerating again at a new USB address"
                 if trial["after_interruption"] != attempt["device_before"] else "")
        text += (f"; in trial {trial['number']} the attempt ended by itself after {fixed(attempt['seconds'], 1)} s (exit "
                 f"{attempt['exit']}){moved}, before the planned {fixed(trial['planned_worker_elapsed_s'], 0)} s kill")
    values += [Decimal(len(replays)), Decimal(len(trials)), Decimal(0), Decimal(0), Decimal(0), dec(clean["seconds"]),
               Decimal(clean["totals"]["verified_ok"]), Decimal(clean["totals"]["records"]), Decimal(clean["totals"]["candidates"]),
               min(gaps), max(gaps)]
    text += (f". {len(replays)} of {len(trials)} full-night replays completed with 0 lost, 0 extra and 0 duplicated candidates "
             f"against the clean control night ({fixed(clean['seconds'], 0)} s, {clean['totals']['verified_ok']} of "
             f"{clean['totals']['records']} event records verified, {clean['totals']['candidates']} candidates), "
             f"{fixed(min(gaps), 0)}–{fixed(max(gaps), 0)} s from kill to completed night")
    addresses = "; ".join(f"trial {t['number']}: {t['interrupted']['device_before']} to {t['after_interruption']}" for t in natural)
    return [
        Fact("remedy.replay", values, text, f"`{base}/result.json`, `{base}/controller.log`",
             f"{POST_SETTING}; detector v5 HEF and Qwen2-VL-2B HEF; the installed demo-site night harness of the workflow soaks for "
             f"the clean night and every replay, each in a fresh process and runtime; kill delays drawn with seed {result['seed']} "
             f"from five bands of the clean worker's wall time; `{POST}/fault_night.py`",
             "A valid replay matches the clean night's detection, draft, candidate, event and verified-record fingerprints; candidates "
             "are compared by file, candidate, start, end and peak with multiplicity. Pre-registered target (PREREG2.md E8): five "
             "confirmed kills and five valid replays, each trial at most 900 s from the start of the interrupted attempt to the "
             f"replay's exit: {'met' if met else 'missed'} (longest trial {fixed(max(ends), 0)} s). USB address change ({addresses}); "
             "that attempt's replay also completed and matched the clean night."),
    ]


def remedy(root: Path) -> list:
    """Stage I device targets revisited on the UGen300 at 3 A, pre-registered 2026-12-08 (data/evaluation/stage2/remedy-1208)."""
    prints = soak_fingerprints(root)
    soak01, window = remedy_soak01(root, prints)
    post = (remedy_strict_prompt(root) + remedy_crop_ttft(root) + remedy_replay(root)) if (root / POST).is_dir() else []
    return (remedy_scheduler(root) + remedy_short_calls(root) + remedy_capacity(root) + remedy_smoke(root, prints) + [soak01]
            + [netwatch(root, f"{REMEDY_RUNS}/netwatch-soak01/samples.ndjson", "remedy.offline_soak01", "soak01", window)]
            + remedy_soak02(root, prints) + post)


RECALL_UP = f"{EVAL}/stage2/recall-up"
RECALL_TARGET = Decimal("0.80")  # the pilot target named in PREREG.md §1, not a pass rule


def mean(values) -> Decimal:
    values = [dec(v) for v in values]
    if not values:
        raise FactError("mean of no values")
    return sum(values, Decimal(0)) / len(values)


def close(a, b) -> bool:
    return abs(dec(a) - dec(b)) <= Decimal("1e-9")


def recall_up_model(root: Path, name: str, images: int, gt: int) -> dict:
    """One model's record on the held-out side H; recall and precision at 0.40 must follow from its counts."""
    where = f"{RECALL_UP}/out/{name}/loco_split_results.json"
    record = load(root, where)
    for at in (record["H_at_0.40"], record["H_at_chosen"]):
        if at["images"] != images or at["gt"] != gt or not close(at["recall"], Decimal(at["tp"]) / gt) \
                or not close(at["precision"], Decimal(at["tp"]) / (at["tp"] + at["fp"])):
            raise FactError(f"{where}: recall or precision does not follow from the counts on the {images} held-out images")
    if record["H_at_0.40"]["confidence"] != 0.4 or record["H_at_chosen"]["confidence"] != record["chosen_threshold"]:
        raise FactError(f"{where}: not scored at 0.40 and at its chosen threshold")
    return record


def recall_up(root: Path) -> list:
    """Few-shot site adaptation at the held-out real site (LOCO subset 3), pre-registered 2026-12-09 (data/evaluation/stage2/recall-up)."""
    base = RECALL_UP
    copies = load(root, f"{base}/COPY_MANIFEST.json")["files"]
    registration = dict(line.split(" ", 1) for line in read_text(root / f"{base}/PREREG.sha256.txt").splitlines() if " " in line)
    registered_sha = registration["PREREG.md"].split()[-1]  # "PREREG.md sha256 <hash>"
    if copies["PREREG.md"]["source_sha256"] != registered_sha or text_sha256(root / f"{base}/PREREG.md") != copies["PREREG.md"]["sha256"]:
        raise FactError(f"{base}/PREREG.md: not the registered protocol ({registered_sha[:12]}…) with only the workspace path replaced")
    registered = datetime.strptime(registration["registered_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).astimezone(TAIPEI)

    split, summary = load(root, f"{base}/meta/split.json"), load(root, f"{base}/out/summary.json")
    rule, held = split["rule"], split["stats"]["H"]
    images, gt = held["images"], held["forklift_boxes"]
    if len(split["H"]) != images:
        raise FactError(f"{base}/meta/split.json: the held-out key list and its count differ")
    first, gap_end = dec(rule["A_before_min"]), dec(rule["H_from_min"])
    later = (max(dec(split["time_min"][key]) for key in split["H"]) - gap_end).quantize(Decimal(1), ROUND_HALF_UP)

    # Arm A: the shipped v5 on all of LOCO subset 3, only the threshold lowered. The 0.40 row must reproduce v5.loco (stop rule).
    sweep = {}
    for path in sorted((root / base / "out" / "armA").glob("loco_all_conf*.json")):
        record = load(root, path.relative_to(root).as_posix())
        sweep[dec(record["confidence"])] = record["summary"]
    frozen = load(root, f"{EVAL}/stage2/detector-v5/out/summary.json")["results"]["v5"]["loco_test"]["forklift"]
    shipped = sweep[Decimal("0.4")]["forklift"]
    if fixed(shipped["recall"], 3) != fixed(frozen["recall"], 3) or fixed(shipped["precision"], 3) != fixed(frozen["precision"], 3):
        raise FactError(f"{base}/out/armA/loco_all_conf0.40.json: does not reproduce v5.loco (stop rule)")
    lowest = min(sweep)
    floor = sweep[lowest]["forklift"]
    if max(dec(s["forklift"]["recall"]) for s in sweep.values()) != dec(floor["recall"]):
        raise FactError(f"{base}/out/armA: recall is not highest at the lowest threshold")

    # Arm B: every model against unchanged v5 on the same held-out images.
    v5 = recall_up_model(root, "v5", images, gt)
    ref = v5["H_at_0.40"]
    ref_sweep = {dec(row["confidence"]): row for row in v5["H_sweep"]}
    kb_ref, mend_ref = summary["v5_kb"], summary["v5_mend"]
    groups, walls = {}, []
    for name, entry in summary["arms"].items():
        record = recall_up_model(root, name, images, gt)
        at = record["H_at_0.40"]
        if (record["n"], record["seed"]) != (entry["n"], entry["seed"]) or record["reference"]["H_at_0.40"] != ref \
                or (at["tp"], at["fp"]) != (entry["H_0.40"]["tp"], entry["H_0.40"]["fp"]) or not close(at["ap50"], entry["H_ap50"]):
            raise FactError(f"{base}/out/{name}/loco_split_results.json: differs from out/summary.json")
        kb = load(root, f"{base}/out/{name}/kb_test_results.json")
        mend = load(root, f"{base}/out/{name}/mendeley_clean29_results.json")["models"]
        k, m = kb["summary"], mend[name]["metrics"]
        if not close(kb["reference"]["summary"]["forklift"]["ap50"], kb_ref["forklift_ap50"]) \
                or not close(mend["v5"]["metrics"]["forklift"]["ap50"], mend_ref["forklift_ap50"]):
            raise FactError(f"{base}/out/{name}: the v5 reference differs from out/summary.json")
        margin, rate = Decimal("0.05"), Decimal("0.03")  # PREREG §8, R3
        r3 = (dec(k["forklift"]["ap50"]) >= dec(kb_ref["forklift_ap50"]) - margin and dec(k["person"]["ap50"]) >= dec(kb_ref["person_ap50"]) - margin
              and dec(m["forklift"]["ap50"]) >= dec(mend_ref["forklift_ap50"]) - margin and dec(m["person"]["ap50"]) >= dec(mend_ref["person_ap50"]) - margin
              and dec(at["pallet_truck_rate"]) <= dec(ref["pallet_truck_rate"]) + rate and dec(at["stillage_rate"]) <= dec(ref["stillage_rate"]) + rate)
        if r3 != entry["R3_pass"]:
            raise FactError(f"{base}/out/{name}: R3 does not follow from its keremberke, Mendeley and held-out records")
        finished = load(root, f"{base}/runs/{name}/training_finished.json")
        walls.append(dec(finished["wall_s"]) / 60)
        groups.setdefault(record["n"], []).append((record, r3))

    per = {}
    for n, rows in sorted(groups.items()):
        stored = summary["per_n"][str(n)]
        recalls = [dec(r["H_at_0.40"]["recall"]) for r, _ in rows]
        row = {
            "seeds": len(rows), "recall": mean(recalls), "low": min(recalls), "high": max(recalls),
            "precision": mean(r["H_at_0.40"]["precision"] for r, _ in rows), "ap50": mean(r["H_at_0.40"]["ap50"] for r, _ in rows),
            "chosen": mean(r["H_at_chosen"]["recall"] for r, _ in rows),
            "lowest": mean(next(s["recall"] for s in r["H_sweep"] if dec(s["confidence"]) == lowest) for r, _ in rows),
            "persons": [r["H_at_0.40"]["person_detections_at_conf"] for r, _ in rows], "r3": all(ok for _, ok in rows),
        }
        row["r1"] = (row["recall"] - dec(ref["recall"]) >= Decimal("0.10") and all(r > dec(ref["recall"]) for r in recalls)
                     and row["precision"] >= Decimal("0.70"))
        row["r2"] = row["ap50"] - dec(ref["ap50"]) >= Decimal("0.05")
        if (not close(row["recall"], stored["mean_recall_0.40"]) or not close(row["precision"], stored["mean_precision_0.40"])
                or not close(row["ap50"], stored["mean_ap50"]) or [row["r1"], row["r2"], row["r3"]] != [stored["R1"], stored["R2"], stored["R3_all"]]
                or len(stored["seeds"]) != len(rows)):
            raise FactError(f"{base}/out/summary.json: the N = {n} means or rules do not follow from the per-model records")
        per[n] = row
    if sorted(per) != [0, 50, 100, 200] or any(per[n]["seeds"] != 3 for n in (50, 100, 200)):
        raise FactError(f"{base}/out/summary.json: not the registered arms (N = 0 with one seed; 50, 100, 200 with three)")
    head, control = per[100], per[0]
    if not (head["r1"] and head["r3"]):
        raise FactError(f"{base}: R1 or R3 failed for N = 100, so PREREG §8 allows no sentence that claims a gain")
    if control["r1"]:
        raise FactError(f"{base}: the control without site frames raised recall")
    tuned = [n for n in per if n]
    best = {what: max(per[n][what] for n in tuned) for what in ("recall", "chosen", "lowest")}
    if any(value >= RECALL_TARGET for value in best.values()):
        raise FactError(f"{base}: an arm's seed mean reaches the pilot target; the cost fact no longer holds")
    single = max(((dec(s["recall"]), dec(s["precision"]), dec(s["confidence"]), r["name"])
                  for n in tuned for r, _ in groups[n] for s in r["H_sweep"]), key=lambda x: (x[0], x[1]))
    persons = [Decimal(p) for p in head["persons"]]
    all_r3 = sum(ok for rows in groups.values() for _, ok in rows)
    models = sum(len(rows) for rows in groups.values())

    source = f"`{base}/out/<model>/loco_split_results.json`, `{base}/out/summary.json`, `{base}/meta/split.json`"
    setting = (f"Shipped detector v5 at confidence 0.40, not changed by this study; LOCO subset 3 (one public warehouse, photos from fixed and "
               f"handheld cameras, one day) split on one clock: labelled frames drawn from the first {show(first)} minutes, scores on the "
               f"{images} images ({gt} forklifts) from minute {show(gap_end)} on, the later {show(later)} minutes; fine-tuning 600 iterations "
               f"on the host CPU, ONNX scored with the app's decoder; protocol `{base}/PREREG.md` registered "
               f"{registered:%Y-%m-%d %H:%M} +08:00, before any model was run")
    limits = ("One site and one day; the held-out frames are later footage of the same cameras, so this measures adaptation to a known "
              "site, not a new site.")
    return [
        Fact("recall_up.threshold_only", [dec(floor["recall"]), dec(floor["precision"]), dec(shipped["recall"]), dec(shipped["precision"])],
             f"{fixed(floor['recall'], 3)} forklift recall at precision {fixed(floor['precision'], 3)}, against {fixed(shipped['recall'], 3)} at "
             f"{fixed(shipped['precision'], 3)} at the shipped threshold: the ceiling of lowering v5's threshold alone (down to "
             f"{show(lowest)}), on all {sweep[lowest]['images']} images of the held-out real site (LOCO)",
             f"`{base}/out/armA/loco_all_conf<t>.json`, `{EVAL}/stage2/detector-v5/out/summary.json`",
             f"Shipped detector v5, unchanged; thresholds {', '.join(show(t) for t in sorted(sweep, reverse=True))}; the 0.40 row reproduces "
             f"`v5.loco` (pre-registered stop rule); protocol `{base}/PREREG.md`",
             f"{floor['gt'] - floor['tp']} of the {floor['gt']} forklifts get no box with IoU of at least 0.5 even at {show(lowest)}. "
             f"On the {images} held-out images of the fine-tuning arms, v5 reaches {fixed(ref_sweep[lowest]['recall'], 3)} at "
             f"{show(lowest)} (precision {fixed(ref_sweep[lowest]['precision'], 3)})."),
        Fact("recall_up.n100", [dec(ref["recall"]), head["recall"], head["low"], head["high"], dec(ref["precision"]), head["precision"],
                                dec(ref["ap50"]), head["ap50"]],
             f"{fixed(ref['recall'], 3)} to {fixed(head['recall'], 3)} forklift recall (seeds {fixed(head['low'], 3)}–{fixed(head['high'], 3)}) "
             f"and {fixed(ref['precision'], 3)} to {fixed(head['precision'], 3)} precision, AP50 {fixed(ref['ap50'], 3)} to "
             f"{fixed(head['ap50'], 3)}: v5 fine-tuned on 100 human-labelled frames from the site's first {show(first)} minutes, scored on "
             f"its later {show(later)} minutes at the same threshold, mean of {head['seeds']} seeds, against unchanged v5 on the same images",
             source, setting,
             f"Headline arm fixed in the protocol. Pre-registered rules R1 (recall raised), R2 (AP50 raised) and R3 (keremberke, "
             f"Mendeley CCTV, pallet trucks and stillages within the registered margins) passed for every seed. At the threshold chosen "
             f"on the labelled side, the mean is {fixed(head['chosen'], 3)} recall. The shipped model is not changed. {limits}"),
        Fact("recall_up.n50_n200", [per[50]["recall"], per[50]["precision"], per[200]["recall"], per[200]["precision"]],
             f"{fixed(per[50]['recall'], 3)} forklift recall at {fixed(per[50]['precision'], 3)} precision and "
             f"{fixed(per[200]['recall'], 3)} at {fixed(per[200]['precision'], 3)}, with 50 and with 200 labelled frames instead of 100, "
             f"on the same held-out footage at the shipped threshold, mean of 3 seeds each", source, setting,
             f"Seed ranges {fixed(per[50]['low'], 3)}–{fixed(per[50]['high'], 3)} and {fixed(per[200]['low'], 3)}–{fixed(per[200]['high'], 3)}; "
             f"AP50 {fixed(per[50]['ap50'], 3)} and {fixed(per[200]['ap50'], 3)}. R1, R2 and R3 passed for both. Draws are nested "
             f"(50 within 100 within 200 for a seed). {limits}"),
        Fact("recall_up.control", [control["recall"], control["precision"], dec(ref["recall"]), dec(ref["precision"])],
             f"{fixed(control['recall'], 3)} forklift recall at {fixed(control['precision'], 3)} precision for the control trained on the same "
             f"schedule without any site frames, against {fixed(ref['recall'], 3)} at {fixed(ref['precision'], 3)} for unchanged v5: the "
             f"gain comes from the labelled site frames, not from more training", source, setting,
             f"One seed. AP50 {fixed(control['ap50'], 3)} against {fixed(ref['ap50'], 3)}. The control passed R3 and, as expected, not R1 or R2."),
        Fact("recall_up.costs", [Decimal(ref["person_detections_at_conf"]), min(persons), max(persons), RECALL_TARGET,
                                 best["recall"], best["chosen"], best["lowest"]],
             f"{ref['person_detections_at_conf']} to {show(min(persons))}–{show(max(persons))} person boxes on the held-out footage, and "
             f"no arm's seed mean reaches the {fixed(RECALL_TARGET, 2)} recall target (at most {fixed(best['recall'], 3)} at the shipped "
             f"threshold, {fixed(best['chosen'], 3)} at the threshold chosen on the labelled side, {fixed(best['lowest'], 3)} at the lowest "
             f"threshold); the person boxes are those of unchanged v5 and the three 100-frame models at the shipped threshold, and LOCO has "
             f"no person labels, so it cannot tell how many were real persons",
             f"{source}, `{base}/runs/<model>/training_finished.json`", setting,
             f"Persons in the labelled site frames are unlabelled, so they count as background in training. The best single model, "
             f"{single[3]}, reaches {fixed(single[0], 3)} recall only at {show(single[2])}, at precision {fixed(single[1], 3)}. "
             f"R3 passed for {all_r3} of {models} trained models, the control included. Each fine-tuning run took {fixed(min(walls), 1)}–{fixed(max(walls), 1)} "
             f"min on the host CPU (5 threads, up to 3 runs at once)."),
    ]


def collect(root: Path = ROOT, tests: int | None = None) -> Report:
    root = Path(root)
    configs = {path.name: load(root, f"config/{path.name}") for path in sorted((root / "config").glob("vision*.json"))}
    detection, timing = detector(root, configs)
    report = Report()
    report.sections = [
        ("Detector on the held-out test runs (Stage I models)", detection),
        ("Detector time on the CPU (Stage I models)", timing),
        ("Detector v4 (Stage II, pre-registered; Fast search 2026-11-05 to 2026-11-27, since then the Fast search (detector v4) profile)", detector_v4(root, configs)),
        ("Visual check (Qwen2-VL-2B, CPU)", visual_check(root)),
        ("Frame timing of evidence frames and crops (erratum, 2026-11-06)", frame_timing(root)),
        ("Stage I drafting evaluation (Qwen2.5-1.5B, CPU)", drafting(root)),
        ("Original baseline (v1, 24 runs)", baseline(root)),
        ("UGen300 (Stage II; USB at 0.9 A, reduced-performance mode)", device(root, configs)),
        ("UGen300 visual check and drafts against the CPU path (Stage II; USB at 0.9 A)", device_look(root)),
        ("UGen300 drafts with the Qwen2.5-1.5B HEF, pre-registered (Stage II; USB at 0.9 A)", device_llm(root)),
        ("UGen300 visual check: verdict first (look-v2-fast), pre-registered (Stage II; USB at 0.9 A)", device_look_fast(root)),
        ("UGen300 on a 3 A USB-C port (Stage II; Zenbook 14X, Thunderbolt 4)", device_zenbook(root)),
        ("UGen300 at 3 A: detector build o2s_max, and look-v2-fast on the look benchmark (Stage II; Zenbook 14X)", device_o2s_max(root)),
        ("Host load of a 16-camera synthetic night, CPU only against the UGen300 (Stage II; USB at 0.9 A)", host_load(root)),
        ("Host load of the same night at 3 A, both backends on one laptop (Stage II; Zenbook 14X, Thunderbolt 4)", host_load_3a(root)),
        ("UGen300 soak at 3 A: detector alone for 10.8 hours (Stage II; Zenbook 14X)", soak(root)),
        ("Demo nights back to back on the UGen300 at 3 A (Stage II; Zenbook 14X)", demo_nights(root)),
        ("Event-level matching, strict and lenient, on held-out synthetic runs (Stage II; host CPU)", event_matching(root, configs)),
        ("Floor-plane distance prototype on synthetic scenes (Stage II; host CPU; not a shipped rule)", ground_distance(root)),
        ("Detector v5 against its pre-registered gates (Stage II; host CPU)", detector_v5(root)),
        ("UGen300 at 3 A: detector accuracy on the real-image test sets, against ONNX (Stage II; Zenbook 14X)", device_o2s_max_accuracy(root)),
        ("UGen300 at 3 A: detector v5 HEF accuracy on the real-image test sets, against v5 ONNX (Stage II; Zenbook 14X)", device_v5_accuracy(root)),
        ("UGen300: detector v5 HEF against v5 ONNX on the Stage I pair check, through the app's detector paths (Stage II; Zenbook 14X)", device_v5_pair_check(root)),
        ("Full workflow soak on the UGen300 at 3 A: 86 nights back to back (Stage II; Zenbook 14X)", workflow_soak(root)),
        ("Host CPU package energy per analysed recording, host CPU against the UGen300 (Stage II; Zenbook UX5400ZF; excludes the UGen300's own draw)", power_rapl(root)),
        ("Voice-note transcription accuracy on synthetic speech, Whisper-Small on the UGen300 (Stage II; Zenbook 14X)", voice_accuracy(root)),
        ("Second full workflow soak on the UGen300: 107 nights back to back, build of 12-02, and both soaks together (Stage II; Zenbook 14X)", workflow_soak_1202(root)),
        ("The same laptop's Intel CPU and Iris Xe iGPU against the UGen300 (Stage II; Zenbook 14X, OpenVINO)", intel_igpu(root)),
        ("Scan throughput: parallel decode workers and the throughput fix (Stage II; Zenbook 14X, 3 A, synthetic footage)", capacity(root)),
        ("Several models resident on one UGen300, driven at once (Stage II; Zenbook 14X, 3 A, HailoRT 5.3.2)", concurrency(root)),
        ("Real factory CCTV through the overnight scan, with ignore zones and ignore objects (Stage II; Zenbook 14X, 3 A)", real_footage(root)),
        ("New sites without forklifts: false detections on public CCTV (Stage II; host CPU, MEVA)", meva_new_site(root)),
        ("Stage I device targets revisited on the UGen300 at 3 A, pre-registered 2026-12-08 (Stage II; Zenbook 14X)", remedy(root)),
        ("Forklift recall at the held-out real site after labelling some of its frames, pre-registered 2026-12-09 (Stage II; host CPU, LOCO)", recall_up(root)),
        ("Settings, device manifest and tests", settings(root, configs, count_tests(root) if tests is None else tests)),
    ]
    report.checks = freeze_checks(root, configs)
    keys = [fact.key for _, facts in report.sections for fact in facts]
    if len(keys) != len(set(keys)):
        raise FactError("duplicate fact keys")
    for fact in report.facts().values():  # the text must open with the values, as a document quotes them
        printed = NUMBER.findall(fact.text)[:len(fact.values)]
        if len(printed) != len(fact.values) or not all(agrees(p, v) for p, v in zip(printed, fact.values)):
            raise FactError(f"{fact.key}: text {fact.text!r} does not start with its values {[str(v) for v in fact.values]}")
    return report


def cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render(report: Report) -> str:
    lines = [
        "# Facts",
        "",
        "Generated by `scripts/build_facts.py` from the records in this repository; do not edit by hand. Each value names the file "
        "it is computed from and the frozen setting it depends on (freeze records are named relative to `data/evaluation/`). "
        "README.md and the files in `docs/` mark a quoted value with an HTML comment, `<!-- fact: key -->`, just before the number, "
        "and `tests/test_facts.py` checks every marked number against this list, rounded to the decimals the document prints.",
        "",
        "The original accuracy figures are from a public synthetic warehouse dataset (S9). Later detector studies also report "
        "public real-image tests (LOCO and keremberke) and a re-used test from a public synthetic multi-camera dataset (S21). "
        "Each result names the hardware and workload. Early device runs used a USB source advertising 0.9 A, which triggered "
        "HailoRT's reduced-performance mode. The later device sections identify the port, detector build and workload. The factory "
        "CCTV study reports counts with ignore rules chosen on the footage being scored."
    ]
    for title, facts in report.sections:
        lines += ["", f"## {title}", "", "| Key | Value | Source | Frozen setting | Note |", "|---|---|---|---|---|"]
        lines += [f"| `{f.key}` | {cell(f.text)} | {cell(f.source)} | {cell(f.setting)} | {cell(f.note)} |" for f in facts]
    lines += ["", "## Frozen records and the current code", "",
              "Each freeze record is compared with the settings and files in use now (SHA-256 of the text with LF line endings).", "",
              "| Freeze record | Compared with | Matches | Note |", "|---|---|---|---|"]
    lines += [f"| {c.record} | {cell(c.compared)} | {'yes' if c.matches else 'no'} | {cell(c.note)} |" for c in report.checks]
    return "\n".join(lines) + "\n"


def documents(root: Path) -> list:
    return [root / "README.md"] + sorted(p for p in (root / "docs").glob("*.md") if p.name != Path(FACTS_MD).name)


def check_text(name: str, text: str, facts: dict) -> tuple:
    """Problems with the marked numbers in one document, and how many marks were checked."""
    problems, checked = [], 0
    for match in TAG.finditer(text):
        key, line = match.group(1), text.count("\n", 0, match.start()) + 1
        fact = facts.get(key)
        if fact is None:
            problems.append(f"{name}:{line}: unknown fact '{key}'; the keys are listed in {FACTS_MD}.")
            continue
        rest = text[match.end():]
        end = SPAN_END.search(rest)
        quoted = NUMBER.findall(rest[:end.start()] if end else rest)
        if not quoted:
            problems.append(f"{name}:{line}: the mark for '{key}' is not followed by a number before the next mark, cell border or line end.")
            continue
        pairs = list(zip(quoted, fact.values))
        if not all(agrees(got, want) for got, want in pairs):
            problems.append(f"{name}:{line}: '{key}' is quoted as {' '.join(q for q, _ in pairs)}, but {FACTS_MD} has {fact.text}. "
                            f"Correct the document, or rerun scripts/build_facts.py if the record changed.")
        checked += 1
    return problems, checked


def check_documents(root: Path, report: Report) -> tuple:
    problems, checked, facts = [], 0, report.facts()
    for path in documents(root):
        found, count = check_text(path.relative_to(root).as_posix(), path.read_text(encoding="utf-8"), facts)
        problems += found
        checked += count
    return problems, checked


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Recompute the headline numbers and write docs/FACTS.md.")
    parser.add_argument("--check", action="store_true", help="do not write; exit 1 if FACTS.md is stale or a marked number differs")
    args = parser.parse_args(argv)
    report = collect(ROOT)
    text = render(report)
    target = ROOT / FACTS_MD
    problems = []
    if args.check:
        current = target.read_text(encoding="utf-8").replace("\r\n", "\n") if target.is_file() else ""
        if current != text:
            problems.append(f"{FACTS_MD} is out of date; run python scripts/build_facts.py")
    else:
        with open(target, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        print(f"Wrote {FACTS_MD}: {len(report.facts())} facts.")
    found, checked = check_documents(ROOT, report)
    problems += found
    problems += [f"Frozen setting changed: {c.record} no longer matches {c.compared}." for c in report.checks if c.required and not c.matches]
    print(f"Checked {checked} marked numbers in README.md and docs/.")
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
