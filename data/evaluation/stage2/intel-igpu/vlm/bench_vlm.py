"""Qwen2-VL-2B through OpenVINO GenAI (VLMPipeline) on the 216 natural look-bench test crops, TraceBrief look-v2-fast.

python bench_vlm.py <model dir> <label> <device e.g. GPU.0> <items_test.json> <crops dir> <out dir> [--all]

Mirrors the UGen300 run (<study>/lab/qwen3vl/code/run.py): look_fast.PROMPT with VerdictEnd early stop (6 tokens),
then look_fast.DESCRIBE_PROMPT with SentenceEnd (64 tokens) on the six crops described on the device; the frame is
hailo_backend.vlm_frame (pad to square with grey 114, LANCZOS to 336x336); Hailo's system message; greedy.
"seconds" is the generate() call only (frame prepared before), as read_reply measures on the device.
"""
import hashlib, json, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
from PIL import Image
import openvino as ov
import openvino_genai as ov_genai

sys.path.insert(0, r"tracebrief\repo\src")
from tracebrief import look, look_fast  # noqa: E402  (pure-Python prompt / parser modules)

VLM_SYSTEM = "You are a helpful assistant that can see images."  # hailo_backend.VLM_SYSTEM
DESCRIBE_IDS = ["te0529", "te0562", "te0624", "te0645", "te0659", "te0684"]


def pad_to_square(image, fill=(114, 114, 114)):  # hailo_backend.pad_to_square, verbatim logic
    side = max(image.size)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas


def vlm_frame(crop, size=336):  # hailo_backend.vlm_frame
    return np.array(pad_to_square(crop.convert("RGB")).resize((size, size), Image.LANCZOS), dtype=np.uint8, order="C")


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run(pipe, text, frame, max_tokens, scan):
    config = ov_genai.GenerationConfig()
    config.max_new_tokens = max_tokens
    config.do_sample = False
    pieces, times = [], []

    def streamer(piece):
        times.append(time.perf_counter())
        pieces.append(piece)
        return ov_genai.StreamingStatus.STOP if scan.feed(piece) is not None else ov_genai.StreamingStatus.RUNNING
    proc = psutil.Process()
    cpu0 = sum(proc.cpu_times()[:2])
    pipe.start_chat(VLM_SYSTEM)
    started = time.perf_counter()
    try:
        result = pipe.generate(text, images=[ov.Tensor(frame[None])], generation_config=config, streamer=streamer)
    finally:
        ended = time.perf_counter()
        pipe.finish_chat()
    cpu = sum(proc.cpu_times()[:2]) - cpu0
    pm = result.perf_metrics
    out = "".join(pieces)[:scan.end]
    first, last = (times[0], times[-1]) if times else (None, None)
    return {"text": out, "pieces": len(pieces), "tokens": int(pm.get_num_generated_tokens()), "seconds": round(ended - started, 3),
            "ttft_s": round(first - started, 3) if first else None,
            "tokens_per_s": round((len(pieces) - 1) / (last - first), 3) if len(pieces) > 1 and last > first else None,
            "pm_ttft_ms": round(pm.get_ttft().mean, 1), "pm_tpot_ms": round(pm.get_tpot().mean, 1),
            "pm_throughput_tok_s": round(pm.get_throughput().mean, 3), "pm_prompt_tokens": int(pm.get_num_input_tokens()),
            "host_cpu_s": round(cpu, 3), "stopped_at_end": scan.end is not None}


def main():
    model, label, device, items_path, crops, out = sys.argv[1:7]
    every = "--all" in sys.argv
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    items = json.loads(Path(items_path).read_text(encoding="utf-8"))["items"]
    if not every:
        items = [it for it in items if it["group"] in ("natural_true", "natural_false") or it["item_id"] in DESCRIBE_IDS]
    for it in items:
        if hashlib.sha256((Path(crops) / it["crop"]).read_bytes()).hexdigest() != it["crop_sha256"]:
            raise SystemExit(f"hash mismatch {it['item_id']}")
    proc = psutil.Process()
    meta = {"started_utc": now(), "label": label, "model": model, "device": device, "openvino": ov.get_version(),
            "openvino_genai": getattr(ov_genai, "__version__", None),
            "device_name": ov.Core().get_property(device.split(":")[0], "FULL_DEVICE_NAME") if device.startswith(("GPU", "CPU")) else None,
            "prompts": {"verdict": {"version": look_fast.PROMPT_VERSION, "sha256": hashlib.sha256(look_fast.PROMPT.encode()).hexdigest()},
                        "describe": {"version": look_fast.DESCRIBE_VERSION, "sha256": hashlib.sha256(look_fast.DESCRIBE_PROMPT.encode()).hexdigest()},
                        "system": VLM_SYSTEM, "decoding": "greedy"}, "items": len(items)}
    cpu0, tick = sum(proc.cpu_times()[:2]), time.perf_counter()
    pipe = ov_genai.VLMPipeline(model, device)
    meta["load_s"] = round(time.perf_counter() - tick, 3)
    meta["load_host_cpu_s"] = round(sum(proc.cpu_times()[:2]) - cpu0, 3)
    meta["rss_after_load_gb"] = round(proc.memory_info().rss / 1e9, 2)
    print("loaded", meta["load_s"], flush=True)
    # one warm-up verdict (not scored; the device run had its VLM resident and warmed by a smoke run)
    with Image.open(Path(crops) / items[0]["crop"]) as c:
        c.load(); warm = run(pipe, look_fast.PROMPT, vlm_frame(c), look_fast.VERDICT_TOKENS, look_fast.VerdictEnd())
    meta["warmup"] = warm
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    jobs = [("verdict", it) for it in items] + [("describe", it) for it in items if it["item_id"] in DESCRIBE_IDS]
    run_cpu0, run_tick = sum(proc.cpu_times()[:2]), time.perf_counter()
    with open(out / "answers.jsonl", "w", encoding="utf-8") as handle:
        for n, (mode, it) in enumerate(jobs):
            with Image.open(Path(crops) / it["crop"]) as crop:
                crop.load()
            frame = vlm_frame(crop)
            if mode == "verdict":
                r = run(pipe, look_fast.PROMPT, frame, look_fast.VERDICT_TOKENS, look_fast.VerdictEnd())
                try:
                    r["answer"] = look_fast.parse(r["text"]); r["verdict"] = look.verdict(r["answer"])
                except ValueError as exc:
                    r["error"], r["verdict"] = str(exc), "unavailable"
            else:
                r = run(pipe, look_fast.DESCRIBE_PROMPT, frame, look_fast.DESCRIBE_TOKENS, look_fast.SentenceEnd())
                try:
                    r["description"] = look_fast.describe_text(r["text"])
                except ValueError as exc:
                    r["error"] = str(exc)
            r.update(id=it["item_id"], mode=mode, model=label)
            handle.write(json.dumps(r, ensure_ascii=False) + "\n"); handle.flush()
            print(n + 1, len(jobs), mode, it["item_id"], r.get("verdict", ""), r["seconds"], repr(r["text"]), flush=True)
    meta["run_wall_s"] = round(time.perf_counter() - run_tick, 3)
    meta["run_host_cpu_s"] = round(sum(proc.cpu_times()[:2]) - run_cpu0, 3)
    meta["peak_rss_gb"] = round(proc.memory_info().peak_wset / 1e9, 2) if hasattr(proc.memory_info(), "peak_wset") else None
    meta["ended_utc"] = now()
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    main()
