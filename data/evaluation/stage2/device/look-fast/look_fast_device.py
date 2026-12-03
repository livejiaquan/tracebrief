"""look-v2-fast on the UGen300: verdict-only answers, look-v2 reference answers and lazy descriptions, one resident VLM.

Run on the device host (Windows, HailoRT 5.3.2) from a Windows working folder:

    python look_fast_device.py --manifest hailo-manifest.local.json --split dev --crops <look-bench crops> \
        --look-v2 --variants dev/variants.json --describe --out dev-run1
    python look_fast_device.py --manifest hailo-manifest.local.json --split test --crops <Stage I test crops> \
        --freeze <tracebrief>/data/evaluation/look/FREEZE.json --describe --out test

Every crop's SHA-256 is checked (DEV.json or look/FREEZE.json) before the device is opened. Modes run in this order,
each over all crops: look-v2 (HailoVLM.check, dev reference only), every fast variant (HailoVLM.quick_check; on test
only look_fast.PROMPT), then the description (HailoVLM.describe). One JSON line per crop and mode goes to
<out>/answers.jsonl as soon as it is answered; a rerun skips lines already written.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time


def source_folder():
    """--src DIR: the TraceBrief src/ folder to import (default: this checkout's src/); taken out of the arguments.

    On the device host the runs imported TraceBrief from the WSL checkout over a network path; that fixed path is
    now this option, the scripts' only change since the recorded runs.
    """
    if "--src" in sys.argv:
        at = sys.argv.index("--src")
        folder = sys.argv[at + 1]
        del sys.argv[at:at + 2]
        return folder
    return str(Path(__file__).resolve().parents[5] / "src")


SRC = source_folder()
sys.path.insert(0, SRC)
import numpy as np  # noqa: E402
import PIL  # noqa: E402
from PIL import Image  # noqa: E402
from tracebrief import hailo_backend as hb, look, look_fast, look_prompt  # noqa: E402

HERE = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--crops", required=True)
    parser.add_argument("--freeze")
    parser.add_argument("--variants", help="dev only: JSON list of {version, prompt}")
    parser.add_argument("--look-v2", action="store_true", help="dev only: device look-v2 reference answers")
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.split == "dev":
        dev = json.loads((HERE / "DEV.json").read_text(encoding="utf-8"))
        expected = {i["id"]: (Path(args.crops) / Path(i["crop"]).name, i["crop_sha256"]) for i in dev["items"]}
        variants = json.loads(Path(args.variants).read_text(encoding="utf-8")) if args.variants else []
    else:
        if args.look_v2 or args.variants:
            raise SystemExit("The test run uses look_fast.PROMPT only (PREREG.json).")
        freeze = json.loads(Path(args.freeze).read_text(encoding="utf-8"))
        expected = {i: (Path(args.crops) / f"{i}.jpg", freeze["test_items"]["crop_sha256"][i]) for i in freeze["test_items"]["ids"]}
        variants = [{"version": look_fast.PROMPT_VERSION, "prompt": look_fast.PROMPT}]
    for item, (path, digest) in expected.items():
        if file_sha256(path) != digest:
            raise SystemExit(f"{path}: SHA-256 differs from the recorded {digest}")
    modes = (["look-v2"] if args.look_v2 else []) + [v["version"] for v in variants] + (["describe"] if args.describe else [])
    prompts = {v["version"]: v["prompt"] for v in variants}
    answers = out / "answers.jsonl"
    done = set()
    if answers.is_file():
        done = {(r["id"], r["mode"]) for r in map(json.loads, filter(str.strip, answers.read_text(encoding="utf-8").splitlines()))}
    meta = {"started_utc": now(), "conditions": "UGen300 over USB at 0.9 A (reduced-performance mode)", "split": args.split,
            "host": {"platform": platform.platform(), "python": sys.version.split()[0], "numpy": np.__version__, "pillow": PIL.__version__},
            "items": len(expected), "modes": modes,
            "prompts": {"look-v2": {"sha256": sha(look_prompt.PROMPT), "max_generated_tokens": hb.LOOK_TOKENS},
                        **{k: {"text": v, "sha256": sha(v), "max_generated_tokens": look_fast.VERDICT_TOKENS} for k, v in prompts.items()},
                        "describe": {"text": look_fast.DESCRIBE_PROMPT, "sha256": sha(look_fast.DESCRIBE_PROMPT),
                                     "max_generated_tokens": look_fast.DESCRIBE_TOKENS}},
            "system_prompt": hb.VLM_SYSTEM, "seed": hb.SEED, "decoding": "greedy (do_sample=False)",
            "context": "cleared before and after every generation"}
    hailo = hb.hailort()
    meta["hailort_version"] = getattr(hailo, "__version__", None)
    meta["identity"] = hb.identify(hailo)
    models = hb.verify_manifest(Path(args.manifest), Path.cwd(), meta["hailort_version"])
    meta["hefs"] = {name: {k: m[k] for k in ("file", "sha256", "source", "hash_s")} for name, m in models.items()}
    vdevice = hb.shared_vdevice(hailo)
    vlm = None
    try:
        tick = time.perf_counter()
        vlm = hb.HailoVLM(vdevice, models["vlm"]["path"])
        meta["vlm_load_s"] = round(time.perf_counter() - tick, 3)
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        with open(answers, "a", encoding="utf-8") as handle:
            for mode in modes:
                for index, (item, (path, digest)) in enumerate(expected.items()):
                    if (item, mode) in done:
                        continue
                    with Image.open(path) as image:
                        tick = time.perf_counter()
                        if mode == "look-v2":
                            entry = vlm.check(image)
                        elif mode == "describe":
                            entry = vlm.describe(image)
                        else:
                            entry = vlm.quick_check(image, prompts[mode])
                        wall = time.perf_counter() - tick
                    record = {"id": item, "mode": mode, "crop_sha256": digest, **entry, "wall_s": round(wall, 3), "finished_utc": now()}
                    if mode != "describe":
                        record["verdict"] = look.verdict(entry["answer"]) if "answer" in entry else "unavailable"
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                    print(f"{mode} {index + 1}/{len(expected)} {item} {record.get('verdict', '')} {entry['seconds']:.2f}s "
                          f"{entry['tokens']} tok {entry['raw_text']!r}", flush=True)
    finally:
        if vlm is not None:
            vlm.close()
        vdevice.release()
    meta["ended_utc"] = now()
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
