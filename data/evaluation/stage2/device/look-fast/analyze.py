"""Score look-v2-fast runs against device look-v2 and the labels (PREREG.json metrics).

    python3 analyze.py dev  <answers.jsonl> [...]   # every fast variant on DEV.json, against look-v2 in the same files
    python3 analyze.py test <answers.jsonl>         # look_fast.PROMPT on the 148 Stage I test crops -> test_results.json
"""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE.parents[4]


def load(paths):
    rows = []
    for path in paths:
        rows += [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def score(fast, reference, labels):
    """fast, reference: {id: row}; labels: {id: {forklift, person}}."""
    ids = sorted(labels)
    readable = [i for i in ids if "answer" in fast[i]]
    agree = [i for i in ids if fast[i]["verdict"] == reference[i]["verdict"]]
    def both(row, i):
        return "answer" in row and all(row["answer"][k] == labels[i][k] for k in ("forklift", "person"))
    seconds = [fast[i]["seconds"] for i in ids]
    return {"items": len(ids), "readable": len(readable), "verdict_agreement": len(agree),
            "field_agreement": {k: sum("answer" in fast[i] and "answer" in reference[i] and fast[i]["answer"][k] == reference[i]["answer"][k]
                                       for i in ids) for k in ("forklift", "person")},
            "labels_both_fields": sum(both(fast[i], i) for i in ids),
            "reference_labels_both_fields": sum(both(reference[i], i) for i in ids),
            "seconds_median": round(statistics.median(seconds), 3), "seconds_p95": round(pct(seconds, 0.95), 3),
            "seconds_range": [min(seconds), max(seconds)],
            "wall_median": round(statistics.median(fast[i]["wall_s"] for i in ids), 3),
            "ttft_median": round(statistics.median(fast[i]["ttft_s"] for i in ids if fast[i].get("ttft_s") is not None), 3),
            "tokens_median": statistics.median(fast[i]["tokens"] for i in ids),
            "reference_seconds_median": round(statistics.median(reference[i]["seconds"] for i in ids), 3),
            "disagreements": [{"id": i, "fast": fast[i].get("answer") or fast[i]["raw_text"], "look_v2": reference[i].get("answer", {}).get("forklift"),
                               "look_v2_answer": {k: reference[i].get("answer", {}).get(k) for k in ("forklift", "person")},
                               "label": labels[i]} for i in ids if i not in agree]}


def describe_cost(rows, ids):
    rows = [r for r in rows if r["mode"] == "describe" and r["id"] in ids]
    if not rows:
        return None
    s = [r["seconds"] for r in rows]
    words = [len(r.get("description", "").split()) for r in rows]
    return {"items": len(rows), "readable": sum("description" in r for r in rows), "seconds_median": round(statistics.median(s), 3),
            "seconds_p95": round(pct(s, 0.95), 3), "tokens_median": statistics.median(r["tokens"] for r in rows),
            "words_median": statistics.median(words), "over_20_words": sum(w > 20 for w in words),
            "repeats_powered_industrial_truck": sum("powered industrial truck" in r.get("description", "").lower() for r in rows)}


def main():
    split, paths = sys.argv[1], sys.argv[2:]
    rows = load(paths)
    if split == "dev":
        dev = json.loads((HERE / "DEV.json").read_text())
        labels = {i["id"]: i["label"] for i in dev["items"]}
        reference = {r["id"]: r for r in rows if r["mode"] == "look-v2"}
        out = {"reference": {"look-v2": score(reference, reference, labels)}, "variants": {}}
        for mode in sorted({r["mode"] for r in rows} - {"look-v2", "describe"}):
            fast = {r["id"]: r for r in rows if r["mode"] == mode}
            if len(fast) == len(labels):
                out["variants"][mode] = score(fast, reference, labels)
        out["describe"] = describe_cost(rows, set(labels))
    else:
        labels_file = json.loads((APP / "data/evaluation/look/test_labels.json").read_text())
        labels = {k: {f: v[f] for f in ("forklift", "person")} for k, v in labels_file["labels"].items()}
        ref_rows = load([HERE.parent / "look-agreement" / "device_answers_fixed.jsonl"])
        reference = {r["id"]: r for r in ref_rows}
        fast = {r["id"]: r for r in rows if r["mode"] == "look-v2-fast"}
        assert set(fast) == set(labels) == set(reference), (len(fast), len(labels), len(reference))
        result = score(fast, reference, labels)
        rule = {"verdict_agreement_min": 141, "labels_min": 139, "seconds_median_max": 4.0}
        result["rule"] = rule
        result["passes"] = {"verdict_agreement": result["verdict_agreement"] >= rule["verdict_agreement_min"],
                            "labels": result["labels_both_fields"] >= rule["labels_min"],
                            "seconds": result["seconds_median"] <= rule["seconds_median_max"]}
        result["adopt"] = all(result["passes"].values())
        out = {"conditions": "UGen300 over USB at 0.9 A (reduced-performance mode)", "test": result,
               "describe": describe_cost(rows, set(labels))}
        (HERE / "test_results.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
