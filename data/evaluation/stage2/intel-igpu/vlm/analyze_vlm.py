#!/usr/bin/env python3
"""Compare OpenVINO GenAI Qwen2-VL runs with the UGen300 look-v2-fast run on the 216 natural look-bench test crops."""
import json, statistics as st, sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "device" / "look-fast-bench-3a"
items = {i["item_id"]: i for i in json.loads((BASE / "items_test.json").read_text())["items"]}
dev = {a["id"]: a for a in map(json.loads, open(BASE / "answers.jsonl")) if a["mode"] == "verdict"}
natural = [k for k, i in items.items() if i["group"] in ("natural_true", "natural_false")]


def q(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def summary(run_dir):
    meta = json.loads((run_dir / "meta.json").read_text())
    ans = [json.loads(l) for l in open(run_dir / "answers.jsonl")]
    v = {a["id"]: a for a in ans if a["mode"] == "verdict"}
    d = [a for a in ans if a["mode"] == "describe"]
    ids = [k for k in natural if k in v]
    false_ids = [k for k in ids if items[k]["label"] == 0]
    true_ids = [k for k in ids if items[k]["label"] == 1]
    rej = sum(v[k]["verdict"] == "check-suggested" for k in false_ids)
    keep = sum(v[k]["verdict"] == "confirmed" for k in true_ids)
    unav = sum(v[k]["verdict"] == "unavailable" for k in ids)
    agree = sum(v[k]["verdict"] == dev[k]["verdict"] for k in ids)
    # lenient: unavailable counted as check-suggested (what the app does with an unreadable answer: shows it for review)
    secs = [v[k]["seconds"] for k in ids]; ttft = [v[k]["ttft_s"] for k in ids if v[k]["ttft_s"]]
    cpu = [v[k]["host_cpu_s"] for k in ids]
    tps = [v[k]["pm_throughput_tok_s"] for k in ids]
    from collections import Counter
    texts = Counter(v[k]["text"].strip() for k in ids).most_common(8)
    return {"label": meta["label"], "device": meta.get("device_name") or meta["device"], "load_s": meta["load_s"],
            "load_host_cpu_s": meta["load_host_cpu_s"], "rss_after_load_gb": meta.get("rss_after_load_gb"), "peak_rss_gb": meta.get("peak_rss_gb"),
            "warmup_s": meta["warmup"]["seconds"], "n": len(ids),
            "false_rejected": f"{rej}/{len(false_ids)} ({100*rej/len(false_ids):.1f}%)", "real_kept": f"{keep}/{len(true_ids)} ({100*keep/len(true_ids):.1f}%)",
            "unavailable": unav, "same_verdict_as_device": f"{agree}/{len(ids)}",
            "same_verdict_on_readable": f"{sum(v[k]['verdict'] == dev[k]['verdict'] for k in ids if v[k]['verdict'] != 'unavailable')}/{len(ids) - unav}",
            "s_per_crop_median": round(st.median(secs), 3), "s_per_crop_p95": round(q(secs, .95), 3), "s_per_crop_mean": round(st.mean(secs), 3),
            "ttft_median": round(st.median(ttft), 3), "pm_prompt_tokens": v[ids[0]]["pm_prompt_tokens"],
            "decode_tok_s_median(pm)": round(st.median(tps), 2), "tpot_ms_median": round(st.median(v[k]["pm_tpot_ms"] for k in ids), 1),
            "host_cpu_s_per_crop_median": round(st.median(cpu), 3), "host_cpu_s_per_crop_mean": round(st.mean(cpu), 3),
            "run_wall_s": meta.get("run_wall_s"), "run_host_cpu_s": meta.get("run_host_cpu_s"),
            "describe_median_s": round(st.median(a["seconds"] for a in d), 2) if d else None,
            "describe_tok_s_median": round(st.median(a["pm_throughput_tok_s"] for a in d), 2) if d else None,
            "descriptions": [(a["id"], a["text"]) for a in d], "top_texts": texts}


dev_ids = natural
print("device:", {"s_per_crop_median": st.median(dev[k]["seconds"] for k in dev_ids), "ttft_median": st.median(dev[k]["ttft_s"] for k in dev_ids),
                  "tok_s_median": st.median(dev[k]["tokens_per_s"] for k in dev_ids if dev[k]["tokens_per_s"])})
out = {}
for d in sys.argv[1:]:
    out[Path(d).name] = summary(Path(d))
    print(json.dumps(out[Path(d).name], indent=1, ensure_ascii=False))
Path("summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
