"""Collect every finished arm into out/summary.json and print the RESULTS.md tables (PREREG.md section 8 rules).

Usage: tables.py > out/tables.md
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
import json  # noqa: E402
from pathlib import Path  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
ARMS = [("B50_s1", 50, 1), ("B100_s1", 100, 1), ("B200_s1", 200, 1), ("B0_s1", 0, 1), ("B50_s2", 50, 2), ("B100_s2", 100, 2),
        ("B200_s2", 200, 2), ("B50_s3", 50, 3), ("B100_s3", 100, 3), ("B200_s3", 200, 3)]


def load(p):
    p = BASE / p
    return json.loads(p.read_text()) if p.exists() else None


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def main():
    v5 = load("out/v5/loco_split_results.json")
    v5kb = load("out/v5/kb_test_results.json")["summary"]
    v5me = load("out/v5/mendeley_clean29_results.json")["models"]["v5"]["metrics"]
    summary = {"v5_H": v5["H_at_0.40"], "v5_H_chosen": v5["H_at_chosen"], "v5_chosen": v5["chosen_threshold"], "arms": {},
               "v5_kb": {"forklift_ap50": v5kb["forklift"]["ap50"], "person_ap50": v5kb["person"]["ap50"], "pair_recall": v5kb["pair"]["recall"]},
               "v5_mend": {"forklift_ap50": v5me["forklift"]["ap50"], "person_ap50": v5me["person"]["ap50"],
                           "forklift_recall": v5me["forklift"]["recall"], "forklift_precision": v5me["forklift"]["precision"],
                           "person_recall": v5me["person"]["recall"], "person_precision": v5me["person"]["precision"]}}
    out = []
    for arm, n, seed in ARMS:
        fin = load(f"runs/{arm}/TRAINING_FINISHED")
        sp = load(f"out/{arm}/loco_split_results.json")
        kb = load(f"out/{arm}/kb_test_results.json")
        me = load(f"out/{arm}/mendeley_clean29_results.json")
        if not (fin and sp and kb and me):
            summary["arms"][arm] = {"n": n, "seed": seed, "finished_training": bool(fin), "scored": False}
            continue
        h4, hc = sp["H_at_0.40"], sp["H_at_chosen"]
        mv5, ma = me["models"]["v5"]["metrics"], me["models"][arm]["metrics"]
        kbs, kbr = kb["summary"], kb["reference"]["summary"]
        r3 = {
            "kb_forklift_ap50": kbs["forklift"]["ap50"] >= kbr["forklift"]["ap50"] - 0.05,
            "kb_person_ap50": kbs["person"]["ap50"] >= kbr["person"]["ap50"] - 0.05,
            "mend_forklift_ap50": ma["forklift"]["ap50"] >= mv5["forklift"]["ap50"] - 0.05,
            "mend_person_ap50": ma["person"]["ap50"] >= mv5["person"]["ap50"] - 0.05,
            "H_pallet_truck_rate": h4["pallet_truck_rate"] <= v5["H_at_0.40"]["pallet_truck_rate"] + 0.03,
            "H_stillage_rate": h4["stillage_rate"] <= v5["H_at_0.40"]["stillage_rate"] + 0.03,
        }
        rec = {"n": n, "seed": seed, "scored": True, "s_per_iter": fin["s_per_iter"], "train_wall_s": fin["wall_s"], "threads": fin["threads"],
               "H_ap50": h4["ap50"], "H_0.40": {k: h4[k] for k in ("tp", "fp", "recall", "precision", "pallet_truck_rate", "stillage_rate", "person_detections_at_conf")},
               "chosen": sp["chosen_threshold"], "H_chosen": {k: hc[k] for k in ("tp", "fp", "recall", "precision")},
               "boot": sp["block_bootstrap_H"]["diff_vs_ref_ci95_at_0.40"],
               "kb": {"forklift_ap50": kbs["forklift"]["ap50"], "person_ap50": kbs["person"]["ap50"], "pair_recall": kbs["pair"]["recall"]},
               "mend": {"forklift_ap50": ma["forklift"]["ap50"], "person_ap50": ma["person"]["ap50"], "forklift_recall": ma["forklift"]["recall"],
                        "forklift_precision": ma["forklift"]["precision"], "person_recall": ma["person"]["recall"], "person_precision": ma["person"]["precision"]},
               "R3": r3, "R3_pass": all(r3.values()), "H_sweep": [{k: r[k] for k in ("confidence", "tp", "fp", "recall", "precision")} for r in sp["H_sweep"]]}
        summary["arms"][arm] = rec
    # R1 / R2 per N over finished seeds
    v5r, v5ap = v5["H_at_0.40"]["recall"], v5["H_at_0.40"]["ap50"]
    per_n = {}
    for n in (0, 50, 100, 200):
        xs = [r for r in summary["arms"].values() if r.get("scored") and r["n"] == n]
        if not xs:
            continue
        gains = [x["H_0.40"]["recall"] - v5r for x in xs]
        mp = sum(x["H_0.40"]["precision"] for x in xs) / len(xs)
        apg = [x["H_ap50"] - v5ap for x in xs]
        per_n[n] = {"seeds": [x["seed"] for x in xs], "mean_recall_0.40": sum(x["H_0.40"]["recall"] for x in xs) / len(xs),
                    "range_recall_0.40": [min(x["H_0.40"]["recall"] for x in xs), max(x["H_0.40"]["recall"] for x in xs)],
                    "mean_precision_0.40": mp, "range_precision_0.40": [min(x["H_0.40"]["precision"] for x in xs), max(x["H_0.40"]["precision"] for x in xs)],
                    "mean_recall_gain": sum(gains) / len(gains), "mean_ap50": sum(x["H_ap50"] for x in xs) / len(xs), "mean_ap50_gain": sum(apg) / len(apg),
                    "mean_recall_chosen": sum(x["H_chosen"]["recall"] for x in xs) / len(xs),
                    "mean_precision_chosen": sum(x["H_chosen"]["precision"] for x in xs) / len(xs),
                    "chosen": [x["chosen"] for x in xs],
                    "R1": (sum(gains) / len(gains) >= 0.10) and all(g > 0 for g in gains) and mp >= 0.70,
                    "R2": sum(apg) / len(apg) >= 0.05, "R3_all": all(x["R3_pass"] for x in xs)}
    summary["per_n"] = per_n
    (BASE / "out/summary.json").write_text(json.dumps(summary, indent=1))
    p = out.append
    p("| Arm | seed | H AP50 | H R / P at 0.40 (TP/FP) | chosen t | H R / P at t (TP/FP) | keremberke fk / person AP50 | Mendeley fk / person AP50 | R3 |")
    p("|---|---|---|---|---|---|---|---|---|")
    vc = v5["H_at_chosen"]
    p(f"| v5 (unchanged) | – | {f3(v5ap)} | {f3(v5r)} / {f3(v5['H_at_0.40']['precision'])} ({v5['H_at_0.40']['tp']}/{v5['H_at_0.40']['fp']}) | "
      f"{v5['chosen_threshold']:.2f} | {f3(vc['recall'])} / {f3(vc['precision'])} ({vc['tp']}/{vc['fp']}) | "
      f"{f3(summary.get('v5_kb', {}).get('forklift_ap50'))} / {f3(summary.get('v5_kb', {}).get('person_ap50'))} | "
      f"{f3(summary.get('v5_mend', {}).get('forklift_ap50'))} / {f3(summary.get('v5_mend', {}).get('person_ap50'))} | – |")
    for arm, n, seed in ARMS:
        r = summary["arms"][arm]
        if not r.get("scored"):
            p(f"| B-{n} | {seed} | not finished | | | | | | |")
            continue
        p(f"| B-{n} | {seed} | {f3(r['H_ap50'])} | {f3(r['H_0.40']['recall'])} / {f3(r['H_0.40']['precision'])} ({r['H_0.40']['tp']}/{r['H_0.40']['fp']}) | "
          f"{r['chosen']:.2f} | {f3(r['H_chosen']['recall'])} / {f3(r['H_chosen']['precision'])} ({r['H_chosen']['tp']}/{r['H_chosen']['fp']}) | "
          f"{f3(r['kb']['forklift_ap50'])} / {f3(r['kb']['person_ap50'])} | {f3(r['mend']['forklift_ap50'])} / {f3(r['mend']['person_ap50'])} | "
          f"{'pass' if r['R3_pass'] else 'FAIL ' + ','.join(k for k, v in r['R3'].items() if not v)} |")
    p("")
    p("| N | seeds | mean H recall at 0.40 (range) | mean H precision at 0.40 (range) | mean recall gain | mean H AP50 (gain) | mean R / P at chosen t | R1 | R2 | R3 all seeds |")
    p("|---|---|---|---|---|---|---|---|---|---|")
    for n, s in per_n.items():
        p(f"| {n} | {','.join(map(str, s['seeds']))} | {f3(s['mean_recall_0.40'])} ({f3(s['range_recall_0.40'][0])}–{f3(s['range_recall_0.40'][1])}) | "
          f"{f3(s['mean_precision_0.40'])} ({f3(s['range_precision_0.40'][0])}–{f3(s['range_precision_0.40'][1])}) | {s['mean_recall_gain']:+.3f} | "
          f"{f3(s['mean_ap50'])} ({s['mean_ap50_gain']:+.3f}) | {f3(s['mean_recall_chosen'])} / {f3(s['mean_precision_chosen'])} (t = {','.join(f'{c:.2f}' for c in s['chosen'])}) | "
          f"{'pass' if s['R1'] else 'fail'} | {'pass' if s['R2'] else 'fail'} | {'pass' if s['R3_all'] else 'fail'} |")
    p("")
    p("Held-out sweep (recall / precision, TP/FP) per arm:")
    p("")
    p("| Arm | " + " | ".join(f"{t:.2f}" for t in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)) + " |")
    p("|---|" + "---|" * 8)
    p("| v5 | " + " | ".join(f"{f3(r['recall'])} / {f3(r['precision'])} ({r['tp']}/{r['fp']})" for r in v5["H_sweep"]) + " |")
    for arm, n, seed in ARMS:
        r = summary["arms"][arm]
        if r.get("scored"):
            p(f"| {arm} | " + " | ".join(f"{f3(x['recall'])} / {f3(x['precision'])} ({x['tp']}/{x['fp']})" for x in r["H_sweep"]) + " |")
    p("")
    p("Block bootstrap (2-min blocks) 95% CI of arm − v5 on H at 0.40, and other checks:")
    p("")
    p("| Arm | ΔAP50 CI | Δrecall CI | Δprecision CI | H pallet-truck / stillage false rate | persons ≥ 0.40 on H (v5: "
      f"{v5['H_at_0.40']['person_detections_at_conf']}) | Mendeley fk R / P | s/iter (threads) | train wall |")
    p("|---|---|---|---|---|---|---|---|---|")
    for arm, n, seed in ARMS:
        r = summary["arms"][arm]
        if not r.get("scored"):
            continue
        b = r["boot"]
        p(f"| {arm} | {f3(b['ap50'][0])} to {f3(b['ap50'][1])} | {f3(b['recall'][0])} to {f3(b['recall'][1])} | {f3(b['precision'][0])} to {f3(b['precision'][1])} | "
          f"{f3(r['H_0.40']['pallet_truck_rate'])} / {f3(r['H_0.40']['stillage_rate'])} | {r['H_0.40']['person_detections_at_conf']} | "
          f"{f3(r['mend']['forklift_recall'])} / {f3(r['mend']['forklift_precision'])} | {r['s_per_iter']:.2f} ({r['threads']}) | {r['train_wall_s'] / 60:.1f} min |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
