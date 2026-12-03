"""Fix the 30 dev crops for the look-v2-fast prompt iteration (run once, before any look-v2-fast answer existed).

Source: the visual-check benchmark development split, whose
crops were built with look.crop_region from the app's detector candidates and labelled from ground truth. Only natural
candidates (no constructed negatives) with both ground-truth fields known (forklift / person present in the crop) are
eligible. A crop is excluded when its SDG run appears in the Stage I look dev or test sets (data/evaluation/look/dev.json,
FREEZE.json) or its SHA-256 equals a Stage I dev or test crop. 15 true pairs and 15 false candidates are drawn, each
ordered by SHA-256("look-fast-dev|" + item_id): true pairs 8 from S21 + 7 from S9; false candidates from every
S21 / S9 negative type in turn (round robin over types in sorted order) until 15 are taken.

    python3 select_dev.py BENCH_ITEMS_JSONL STAGE_I_TEST_CROPS
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE.parents[4]


def key(item_id):
    return hashlib.sha256(f"look-fast-dev|{item_id}".encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("items", type=Path)
    parser.add_argument("stage1_test_crops", type=Path)
    args = parser.parse_args()
    items = [json.loads(line) for line in args.items.read_text(encoding="utf-8").splitlines() if line.strip()]
    stage1_dev = json.loads((APP / "data/evaluation/look/dev.json").read_text())["items"]
    freeze = json.loads((APP / "data/evaluation/look/FREEZE.json").read_text())
    excluded_runs = {i["run"].split(".")[0] for i in stage1_dev}
    excluded_prefixes = {t.split("-")[1] for t in freeze["test_items"]["ids"]}  # Stage I test ids carry the run hash prefix
    excluded_sha = set(freeze["test_items"]["crop_sha256"].values())
    excluded_sha |= {hashlib.sha256(p.read_bytes()).hexdigest() for p in args.stage1_test_crops.glob("*.jpg")}

    def eligible(i):
        if i["split"] != "dev" or i.get("constructed") or i["source"] not in ("smartspaces", "sdg"):
            return False
        if i.get("gt_forklift_in_crop") is None or i.get("gt_person_in_crop") is None:
            return False
        if i["source"] == "sdg" and (i["scene"] in excluded_runs or i["scene"][:8] in excluded_prefixes):
            return False
        return i["crop_sha256"] not in excluded_sha

    pool = sorted((i for i in items if eligible(i)), key=lambda i: key(i["item_id"]))
    chosen = [i for i in pool if i["type"] == "true_pair" and i["source"] == "smartspaces"][:8]
    chosen += [i for i in pool if i["type"] == "true_pair" and i["source"] == "sdg"][:7]
    negatives = {}
    for i in pool:
        if i["label"] == 0:
            negatives.setdefault(i["type"], []).append(i)
    order, taken = sorted(negatives), 0
    while taken < 15:
        for kind in order:
            if negatives[kind] and taken < 15:
                chosen.append(negatives[kind].pop(0))
                taken += 1
    for i in chosen:
        digest = hashlib.sha256(Path(i["crop_path"]).read_bytes()).hexdigest()
        assert digest == i["crop_sha256"], i["item_id"]
    out = {"rule": __doc__.split("\n\n")[0], "source": "Visual-check benchmark, development split",
           "count": len(chosen),
           "items": [{"id": i["item_id"], "crop": f"crops/{Path(i['crop_path']).name}", "crop_sha256": i["crop_sha256"],
                      "source": i["source"], "scene": i["scene"], "type": i["type"],
                      "label": {"forklift": "yes" if i["gt_forklift_in_crop"] else "no",
                                "person": "yes" if i["gt_person_in_crop"] else "no"}} for i in chosen]}
    (HERE / "DEV.json").write_text(json.dumps(out, indent=1) + "\n")
    print(len(chosen), {t: sum(c["type"] == t for c in out["items"]) for t in sorted({c["type"] for c in out["items"]})})


if __name__ == "__main__":
    main()
