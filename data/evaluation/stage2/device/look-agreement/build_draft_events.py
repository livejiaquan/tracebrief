"""The 20 candidates drafted on the UGen300 and on the CPU, fixed before any device draft was made.

Run from the repository root (WSL, any TraceBrief interpreter):

    PYTHONPATH=src python data/evaluation/stage2/device/look-agreement/build_draft_events.py

Pool, in this order, keeping the first candidate of every distinct draft-v2 prompt (greedy decoding gives the
same draft for the same prompt, so repeated prompts add nothing):
  A. every candidate with a visual-check description in the demo-night jobs (data/evaluation/stage2/device/night/jobs,
     checked on the device) and in the stored jobs (.runtime/jobs, checked on the CPU);
  B. the Stage I candidate groups as the app forms them (server.normalize_vision on the detector records of the
     phase2 cohort, three profiles), each with the published CPU look-v2 answer of its key pair
     (data/evaluation/look/results.json) as its visual check.
A gave 7 distinct candidates, so B fills the set to 20: its distinct candidates in the order of the SHA-256 of
their prompt. The split for choosing a device format hint alternates over the 20 in that order (A first, then B):
positions 0, 2, 4, ... form the selection half and 1, 3, 5, ... the held-out half.
Writes draft_events.json next to this script.
"""
import glob
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "src"))
from tracebrief import drafting, look, server  # noqa: E402

EVAL = ROOT / "data" / "evaluation"
OUT = Path(__file__).with_name("draft_events.json")
TOTAL = 20
PROFILES = {"broader": [("primary", "phase2/comparator_v1/predictions", "*/analysis.json")],
            "stricter": [("primary", "phase2/primary/predictions", "*/analysis.json"),
                         ("routine", "phase2/routine/predictions", "*/analysis.json")],
            "fast": [("primary", "compact/v1/predictions/primary", "*.json"),
                     ("routine", "compact/v1/predictions/routine", "*.json")]}


def prompt_sha(event):
    system, user = drafting.prompt(event)
    return hashlib.sha256((system + user).encode()).hexdigest()


def slim(event):
    """What drafting, the source checks and the evidence links read: observations, unknowns and the visual check."""
    check = event["visual_check"]
    return {"id": event["id"], "peak": event.get("peak"),
            "observations": [{k: o[k] for k in ("id", "text", "time")} for o in event["observations"]],
            "uncertainties": list(event.get("uncertainties", [])),
            "visual_check": {k: check[k] for k in ("status", "time", "description", "forklift", "person") if k in check}}


def app_events():
    rows = []
    for path in sorted(glob.glob(str(EVAL / "stage2/device/night/jobs/*.json"))):
        for event in json.loads(Path(path).read_text())["result"]["events"]:
            rows.append((f"night/{Path(path).name}#{event['id']}", "demo night (device visual check)", event))
    for path in sorted(glob.glob(str(ROOT / ".runtime/jobs/*/job.json"))):
        for event in json.loads(Path(path).read_text())["result"]["events"]:
            rows.append((f".runtime/jobs/{Path(path).parent.name}#{event['id']}", "stored job (CPU visual check)", event))
    return [r for r in rows if (r[2].get("visual_check") or {}).get("status") in ("confirmed", "check-suggested")]


def candidate_groups():
    """Every Stage I candidate group as the app forms it, with the published look test item of its key pair."""
    items = json.loads((EVAL / "look/results.json").read_text())["items"]
    index = {}
    for item in items:
        for match in item["profiles"]:
            index[(match["profile"], item["video"], item["frame_index"], tuple(match["person_bbox"]),
                   tuple(match["forklift_bbox"]))] = item
    rows = []
    for profile, sources in PROFILES.items():
        for cohort, directory, pattern in sources:
            for path in sorted(glob.glob(str(EVAL / directory / pattern))):
                raw = json.loads(Path(path).read_text())
                video = Path(raw["video"]["path"]).name
                for event in server.normalize_vision(raw, "0" * 16, Path(video), frame=lambda *a: None):
                    frame, pair = look.key_pair(event)
                    item = index[(profile, video, frame["frame_index"], tuple(pair["person_bbox"]), tuple(pair["forklift_bbox"]))]
                    rows.append({"profile": profile, "cohort": cohort, "video": video, "event": event, "frame": frame, "item": item})
    return rows


def stage1_events():
    rows = []
    for group in candidate_groups():
        item, event, frame = group["item"], group["event"], group["frame"]
        answer = item["model_answer"]
        if not isinstance(answer, dict) or not item.get("description"):
            continue
        event["visual_check"] = {"status": look.verdict(answer), "time": float(frame["time_s"]),
                                 "description": item["description"], **answer}
        rows.append((f"stage1/{group['profile']}/{group['cohort']}/{group['video']}#{event['id']}",
                     f"Stage I candidate group, {group['profile']} (CPU visual check {item['id']})", event))
    return rows


def main():
    seen, pool_a, pool_b = set(), [], []
    for rows, pool in ((app_events(), pool_a), (stage1_events(), pool_b)):
        for source, kind, event in rows:
            digest = prompt_sha(event)
            if digest in seen:
                continue
            seen.add(digest)
            pool.append({"source": source, "kind": kind, "prompt_sha256": digest, "event": slim(event)})
    pool_b.sort(key=lambda r: r["prompt_sha256"])
    chosen = pool_a + pool_b[: TOTAL - len(pool_a)]
    for position, row in enumerate(chosen):
        row["key"] = f"d{position + 1:02d}"
        row["split"] = "selection" if position % 2 == 0 else "held-out"
    record = {"rule": __doc__.split("\n\n", 2)[2].strip(), "distinct_app_events": len(pool_a),
              "distinct_stage1_groups": len(pool_b), "events": chosen}
    OUT.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(len(pool_a), len(pool_b), [(r["key"], r["split"], r["source"][:60]) for r in chosen])


if __name__ == "__main__":
    main()
