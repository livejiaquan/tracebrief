"""docs/FACTS.md is current, and every number marked <!-- fact: KEY --> in README.md and docs/*.md matches it.

scripts/build_facts.py recomputes the facts from data/evaluation/, config/ and a pytest collection, so a
changed record, a stale FACTS.md or an edited number fails here with the file, line and expected value.
"""
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def build():
    spec = importlib.util.spec_from_file_location("build_facts", ROOT / "scripts" / "build_facts.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("build_facts", module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def report(build):
    return build.collect(ROOT)


def test_facts_md_is_current(build, report):
    expected = build.render(report).splitlines()
    path = ROOT / build.FACTS_MD
    actual = path.read_text(encoding="utf-8").replace("\r\n", "\n").splitlines() if path.is_file() else []
    changed = [f"line {n}: expected {e!r}, found {a!r}" for n, (e, a) in enumerate(zip(expected, actual), 1) if e != a]
    if len(expected) != len(actual):
        changed.append(f"expected {len(expected)} lines, found {len(actual)}")
    assert not changed, f"{build.FACTS_MD} is out of date; run `python scripts/build_facts.py`.\n" + "\n".join(changed[:5])


def test_marked_numbers_match_the_facts(build, report):
    problems, checked = build.check_documents(ROOT, report)
    assert not problems, "\n".join(problems)
    assert checked >= 20, f"only {checked} marked numbers found in README.md and docs/"


def test_settings_in_use_are_the_frozen_ones(report):
    changed = [f"{c.record} vs {c.compared}" for c in report.checks if c.required and not c.matches]
    assert not changed, "Frozen settings or files changed: " + "; ".join(changed)


@pytest.mark.parametrize("quote, ok", [
    ("**98.1%** (51/52)", True),
    ("98% (51/52)", True),  # less precise, correctly rounded
    ("98.08%", True),  # more precise, still the same value
    ("**97.1%** (51/52)", False),
    ("98.1% (51/53)", False),
    ("98.1% | 86.4% (51/59)", True),  # a table cell border ends the quote
])
def test_a_marked_number_must_round_to_the_fact(build, report, quote, ok):
    problems, checked = build.check_text("doc.md", f"Fast: <!-- fact: fast.pair_precision -->{quote}\n", report.facts())
    assert checked == 1 and (not problems) == ok, problems


def crop_size_fact_compares_verdict_rows_only(build, tmp_path):
    """The reference file has a verdict row and a describe row per crop under one id; the describe rows must not be compared."""
    fact, = build.remedy_crop_ttft(ROOT)
    assert fact.key == "remedy.crop_ttft" and fact.text.startswith("Pre-registered target missed")
    assert "148, 147 and 146 of 148 verdicts equal to the reference" in fact.text
    keys = [f.key for f in build.remedy(ROOT)]
    assert keys.index("remedy.strict_prompt") < keys.index("remedy.crop_ttft") < keys.index("remedy.replay")
    # A changed reference verdict no longer follows from the stored result.
    reference = f"{build.EVAL}/stage2/device/zenbook-3a/look_fast_answers.jsonl"
    for relative in ("config/hailo-manifest.json", reference):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / relative, tmp_path / relative)
    shutil.copytree(ROOT / build.POST / "E10", tmp_path / build.POST / "E10")
    assert build.remedy_crop_ttft(tmp_path)[0].text == fact.text
    rows = [json.loads(line) for line in (tmp_path / reference).read_text(encoding="utf-8").splitlines() if line.strip()]
    next(r for r in rows if r.get("mode") == "look-v2-fast")["answer"] = None
    (tmp_path / reference).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(build.FactError, match="448 px cell does not follow"):
        build.remedy_crop_ttft(tmp_path)


def test_the_restarted_soak_is_optional_and_counted_once_copied(build, tmp_path):
    crop_size_fact_compares_verdict_rows_only(build, tmp_path / "post1208-crops")  # the post-12-08 facts, from the full tree
    for relative in ("config/hailo-manifest.json", f"{build.EVAL}/stage2/meva-new-site/clips.json",
                     f"{build.EVAL}/stage2/workflow-soak-1202/nights.ndjson"):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / relative, tmp_path / relative)
    shutil.copytree(ROOT / build.REMEDY, tmp_path / build.REMEDY)
    shutil.rmtree(tmp_path / build.REMEDY / "post1208", ignore_errors=True)  # the E5/E8/E10 facts need other inputs
    real = {fact.key: fact for fact in build.remedy(tmp_path)}
    # The copied 12-hour rerun: one first-attempt failure recovered by its retry misses the raw gate and passes the policy gate.
    assert real["remedy.soak02"].values[:4] == [132, 133, 133, 133]
    assert "raw gate missed and policy gate passed" in real["remedy.soak02"].text
    assert "Night 51's first attempt counts as a raw failure" in real["remedy.soak02"].note
    assert real["remedy.offline_soak02"].values[0] == 0 and "2 s before" in real["remedy.offline_soak02"].note
    shutil.rmtree(tmp_path / build.REMEDY / "soak02")
    without = [fact.key for fact in build.remedy(tmp_path)]
    assert without == ["remedy.overlap_fps", "remedy.short_calls", "remedy.capacity", "remedy.smoke", "remedy.soak01_partial",
                       "remedy.offline_soak01"]

    # A soak02 folder as the controller writes it; here soak01's 30 nights, as if an operator had stopped the run.
    lines = (tmp_path / build.REMEDY_RUNS / "soak01-partial" / "events.ndjson").read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines if line.strip()]
    last = max(i for i, e in enumerate(events) if e["kind"] == "logical-night")
    soak02 = tmp_path / build.REMEDY / "soak02"
    (soak02 / "netwatch").mkdir(parents=True)
    write = lambda rows: (soak02 / "events.ndjson").write_text("".join(json.dumps(e) + "\n" for e in rows), encoding="utf-8")
    write(events[:last + 1])
    shutil.copy(tmp_path / build.REMEDY_RUNS / "netwatch-soak01" / "samples.ndjson", soak02 / "netwatch" / "samples.ndjson")
    (soak02 / "result.json").write_text(json.dumps({"mode": "soak", "logical_nights": 30, "raw_successes": 30, "policy_successes": 30,
                                                    "retried": 0, "raw_pass": False, "policy_pass": False, "reason": "operator stop"}))
    facts = {fact.key: fact for fact in build.remedy(tmp_path)}
    assert facts["remedy.soak02"].text.startswith("30 of 30 logical nights passed on the first attempt and 30 of 30 after at most one "
                                                  "retry, over 2.74 h") and "raw gate missed" in facts["remedy.soak02"].text
    assert facts["remedy.offline_soak02"].values[0] == 0

    (soak02 / "result.json").unlink()  # copied while the run was still going
    assert "had not ended" in {fact.key: fact for fact in build.remedy(tmp_path)}["remedy.soak02"].text

    nights = [e for e in events[:last + 1] if e["kind"] == "logical-night"]
    nights[-3]["first"]["det_fp"] = "0" * 64  # a night counted as passing with another detection fingerprint
    write(events[:last + 1])
    with pytest.raises(build.FactError, match="lacks 8 verified records"):
        build.remedy(tmp_path)


def test_recall_up_facts_follow_from_the_per_model_records(build, tmp_path):
    frozen = f"{build.EVAL}/stage2/detector-v5/out/summary.json"
    (tmp_path / frozen).parent.mkdir(parents=True)
    shutil.copy(ROOT / frozen, tmp_path / frozen)
    shutil.copytree(ROOT / build.RECALL_UP, tmp_path / build.RECALL_UP)
    assert [fact.key for fact in build.recall_up(tmp_path)] == ["recall_up.threshold_only", "recall_up.n100", "recall_up.n50_n200",
                                                                "recall_up.control", "recall_up.costs"]
    path = tmp_path / build.RECALL_UP / "out" / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["arms"]["B100_s2"]["H_0.40"]["tp"] += 1  # the summary no longer matches the model's own record
    path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(build.FactError, match="differs from out/summary.json"):
        build.recall_up(tmp_path)


def test_unknown_keys_and_marks_without_a_number_are_reported(build, report):
    problems, _ = build.check_text("doc.md", "a <!-- fact: no.such.key -->1 b <!-- fact: look.crops --> crops\n", report.facts())
    assert len(problems) == 2 and "unknown fact 'no.such.key'" in problems[0] and "not followed by a number" in problems[1]
