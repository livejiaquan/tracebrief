"""Stage frozen crops on WSL, and run the E5 and E10 VLM comparisons on Windows."""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import math
from pathlib import Path
import re
import shutil
from statistics import median
import sys
import time

from run2 import KIT, MANIFEST, REPO, append_row, device_backend, digest, identity, now, read_json, read_rows, write_json

RECORDS = {
    "benchmark.json": ("stage2/device/look-fast-bench-3a/items_test.json",
                       "43fc51f03784103a5712a0e6eb038e63255829c35819fa482206ca3fb7735a56"),
    "freeze.json": ("look/FREEZE.json", "b2f0b67c35af50b068ad930ebbe5ca1e5fc9f7543cf9794b5ec0d1f7ae0478c5"),
    "reference.jsonl": ("stage2/device/zenbook-3a/look_fast_answers.jsonl",
                        "bad2a11ef75e3982a091689a4799068f54b1fe0a61310454d630e3f5f066d182"),
    "development.json": ("stage2/device/look-fast/DEV.json",
                         "385586df5e71e814f1aeafa685a8e1b40541622eeadcc34c15149472072bba37"),
}
FAST_HASH = "e572f20325bd3eefe5a191d9380630b0bff6e6c6283ea777a0a31b86f3dc7e1c"
STRICT_HASH = "c66630a1fd5c2b30c4d186351ef3c3cc7234e10cc3860f0d10efb807078dc935"
STRICT = (
    'This image is cropped from a warehouse CCTV frame. Answer in JSON with exactly these three keys, always including all three, even when an answer is "no":\n'
    '"forklift": "yes" only if a forklift or similar powered industrial truck (a vehicle with wheels, a mast and lifting forks) is visible, otherwise "no". Shelves, storage racks, rack uprights, pallets, boxes and carts are not forklifts.\n'
    '"person": "yes" if a person is visible, otherwise "no".\n'
    '"description": one short sentence, at most 20 words, saying where the person is relative to the forklift and what each is doing. Describe only what is visible; if there is no forklift, do not mention one.'
)
SHORT = "Is a forklift or similar powered industrial truck visible? Is a person visible? Reply with two yes/no words in that order."
FAST, STRICT_ID, SHORT_ID = "look-v2-fast", "look-v3", "short"
SIZES = (448, 336, 224)


def text_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def checked(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"Missing or different staged input {path} (expected SHA-256 {expected})")
    return path


def crop(record_id, filename, checksum, folder, **metadata):
    if not re.fullmatch(r"[a-z0-9-]+", record_id) or filename != f"{record_id}.jpg":
        raise ValueError(f"Unexpected crop identity {record_id!r}, {filename!r}")
    return {"id": record_id, "path": checked(folder / filename, checksum), "crop_sha256": checksum, **metadata}


def pair(answer):
    if isinstance(answer, dict) and all(answer.get(k) in {"yes", "no"} for k in ("forklift", "person")):
        return answer["forklift"], answer["person"]
    return None


def load_e5(record, folder):
    entries = [crop(r["item_id"], r["crop"], r["crop_sha256"], folder, group=r["group"], label=r["label"])
               for r in read_json(record("benchmark.json"))["items"] if r["group"] in {"natural_true", "natural_false"}]
    if (len({r["id"] for r in entries}) != 216
            or Counter((r["group"], r["label"]) for r in entries) != {("natural_true", 1): 104, ("natural_false", 0): 112}):
        raise ValueError("E5 expected 104 real pairs and 112 natural false candidates")
    return sorted(entries, key=lambda row: row["id"])


def load_e10(record, test_folder, dev_folder):
    freeze = read_json(record("freeze.json"))["test_items"]
    references = [r for r in read_rows(record("reference.jsonl")) if r.get("mode") == FAST]
    by_id = {r["id"]: r for r in references}
    if len(by_id) != len(references) or len(by_id) != freeze["count"] or len(by_id) != 148 or set(by_id) != set(freeze["ids"]):
        raise ValueError("E10 expected 148 one-to-one reference verdicts")
    tests = []
    for item in freeze["ids"]:
        row = by_id[item]
        sha = freeze["crop_sha256"][item]
        expected = pair(row.get("answer"))
        if not expected or row["crop_sha256"] != sha:
            raise ValueError(f"Reference is unparseable or does not reference the frozen crop: {item}")
        tests.append(crop(item, f"{item}.jpg", sha, test_folder, expected=expected))
    dev = [crop(r["id"], Path(r["crop"]).name, r["crop_sha256"], dev_folder)
           for r in read_json(record("development.json"))["items"]]
    if len(dev) != len({r["id"] for r in dev}) or len(dev) != 30:
        raise ValueError("E10 expected 30 distinct development crops")
    return tests, sorted(dev, key=lambda row: row["id"])


def stage(args):
    evaluation = args.release / "data" / "evaluation"

    def record(name):
        relative, sha = RECORDS[name]
        return checked(evaluation / relative, sha)

    e5 = load_e5(record, args.benchmark_crops)
    e10, dev = load_e10(record, args.stage1_crops, args.benchmark_crops)
    if args.out:
        args.out.mkdir(exist_ok=False)
        for name in RECORDS:
            shutil.copyfile(record(name), args.out / name)
        for folder, rows in (("e5", e5), ("e10", e10), ("dev", dev)):
            target = args.out / folder
            target.mkdir()
            for row in rows:
                destination = target / row["path"].name
                shutil.copyfile(row["path"], destination)
                checked(destination, row["crop_sha256"])
    print(f"Verified {len(e5)} E5 crops, {len(e10)} E10 crops and {len(dev)} E10 development crops.")


def timing(rows):
    first_tokens = [r["ttft_s"] for r in rows
                    if r.get("ttft_s") is not None and math.isfinite(r["ttft_s"]) and r["ttft_s"] >= 0]
    return {
        "crops": len(rows), "ttft_samples": len(first_tokens),
        "ttft_median_s": median(first_tokens) if first_tokens else None,
        "ttft_mean_s": sum(first_tokens) / len(first_tokens) if first_tokens else None,
        "seconds_per_crop_median": median(r["seconds"] for r in rows),
        "seconds_per_crop_mean": sum(r["seconds"] for r in rows) / len(rows),
        "call_wall_median_s": median(r["call_wall_s"] for r in rows),
    }


def measure(mode, output, hb):
    from PIL import Image
    from tracebrief import look, look_fast, look_prompt

    def record(name):
        return checked(KIT / "look-inputs" / name, RECORDS[name][1])

    if (look_fast.PROMPT_VERSION != FAST or text_hash(look_fast.PROMPT) != FAST_HASH
            or hb.SEED != 19 or look_fast.VERDICT_TOKENS != 6 or hb.LOOK_TOKENS != 160
            or hb.VLM_SYSTEM != "You are a helpful assistant that can see images."):
        raise RuntimeError("The Windows TraceBrief VLM prompt and decoding do not match the reference")
    prompts = {FAST: look_fast.PROMPT, STRICT_ID: STRICT, SHORT_ID: SHORT}
    inputs = KIT / "look-inputs"
    if mode == "E5":
        if text_hash(STRICT) != STRICT_HASH:
            raise RuntimeError("Exact strict prompt failed its development-record SHA-256. E5 stopped.")
        tests = load_e5(record, inputs / "e5")
        needed = (FAST, STRICT_ID)
    else:
        tests, dev = load_e10(record, inputs / "e10", inputs / "dev")
        needed = (FAST, SHORT_ID)
    hailo, device, manifest = identity(hb)
    model = hb.verify_entry(MANIFEST, manifest, "vlm", REPO)
    if not model["sha256"].startswith("7b2a8ee15269"):
        raise RuntimeError("VLM HEF is different from the reference")
    info = {"identity": device, "model": model, "system_prompt": hb.VLM_SYSTEM, "seed": hb.SEED,
            "prompts": {p: {"text": prompts[p], "sha256": text_hash(prompts[p]),
                            "max_tokens": hb.LOOK_TOKENS if p == STRICT_ID else look_fast.VERDICT_TOKENS} for p in needed},
            "record_hashes": {name: values[1] for name, values in RECORDS.items()},
            "repo_files": {name: digest(REPO / "src" / "tracebrief" / name)
                           for name in ("look.py", "look_fast.py", "look_prompt.py", "hailo_backend.py")}}
    write_json(output / "settings.json", info)
    clock = time.perf_counter
    start = clock()
    vdevice = hb.shared_vdevice(hailo)
    vlm = hb.HailoVLM(vdevice, model["path"])
    info.update(load_s=round(clock() - start, 3), input_frame_shape=vlm.frame_shape)
    write_json(output / "settings.json", info)
    if tuple(vlm.frame_shape) != (336, 336, 3):
        raise RuntimeError(f"Unexpected compiled input shape {vlm.frame_shape}")

    def one(item, image, prompt_id, size, cohort):
        tick = clock()
        view = image.copy()
        if size is not None:
            view.thumbnail((size, size), Image.Resampling.LANCZOS)
        if prompt_id == STRICT_ID:
            result = vlm.generate(vlm.image_prompt(STRICT), [hb.vlm_frame(view, vlm.frame_shape)], hb.LOOK_TOKENS)
            result["raw_text"] = result.pop("text")
            try:
                result["answer"] = look_prompt.parse(result["raw_text"])
            except (ValueError, TypeError, AttributeError) as exc:
                result["error"] = str(exc)
        else:
            result = vlm.quick_check(view, prompt=prompts[prompt_id])
        answer = pair(result.get("answer"))
        return {"id": item["id"], "crop_sha256": item["crop_sha256"], "cohort": cohort,
                "prompt": prompt_id, "crop_long_side_cap": size, "prepared_size": view.size,
                "label": item.get("label"), "reference": item.get("expected"),
                **result, "verdict": look.verdict(result["answer"]) if answer else "unavailable",
                "reference_match": answer == item["expected"] if "expected" in item else None,
                "call_wall_s": round(clock() - tick, 3), "finished_utc": now()}

    with (output / "answers.jsonl").open("x", encoding="utf-8") as log:
        rows = []
        if mode == "E5":
            arms = [(FAST, None), (STRICT_ID, None)]
            for i, item in enumerate(tests):
                with Image.open(item["path"]) as image:
                    image.load()
                    for prompt, size in (reversed(arms) if i % 2 else arms):
                        row = one(item, image, prompt, size, "natural-test")
                        append_row(log, row)
                        rows.append(row)
            cells = {}
            for arm, _ in arms:
                group = [r for r in rows if r["prompt"] == arm]
                cells[arm] = {**timing(group), "real_total": 104, "false_total": 112,
                              "real_kept": sum(r["label"] == 1 and r["verdict"] == "confirmed" for r in group),
                              "false_rejected": sum(r["label"] == 0 and r["verdict"] == "check-suggested" for r in group),
                              "unparseable_real": sum(r["label"] == 1 and r["verdict"] == "unavailable" for r in group),
                              "unparseable_false": sum(r["label"] == 0 and r["verdict"] == "unavailable" for r in group)}
            control, strict = cells[FAST], cells[STRICT_ID]
            target = (control["unparseable_real"] == control["unparseable_false"] == 0
                      and strict["false_rejected"] - control["false_rejected"] >= 12
                      and control["real_kept"] - strict["real_kept"] <= 5)
            report = {"arms": cells, "target_met": target}
        else:
            controls = [(FAST, size) for size in SIZES]
            short_arms = [(SHORT_ID, size) for size in SIZES]
            qualification = {}
            for prompt, size in short_arms:
                scored = 0
                for item in dev:
                    with Image.open(item["path"]) as image:
                        row = one(item, image, prompt, size, "development")
                    append_row(log, row)
                    scored += row["verdict"] != "unavailable"
                qualification[str(size)] = scored
            short_eligible = all(count == 30 for count in qualification.values())
            arms = controls + (short_arms if short_eligible else [])
            for i, item in enumerate(tests):
                with Image.open(item["path"]) as image:
                    image.load()
                    if max(image.size) > 448:
                        raise ValueError(f"Frozen crop exceeds 448 pixels: {item['id']}")
                    offset = i % len(arms)
                    for prompt, size in arms[offset:] + arms[:offset]:
                        row = one(item, image, prompt, size, "stage1-test")
                        append_row(log, row)
                        rows.append(row)
            cells = []
            for prompt, size in arms:
                group = [r for r in rows if r["prompt"] == prompt and r["crop_long_side_cap"] == size]
                matched = sum(r["reference_match"] for r in group)
                cells.append({"prompt": prompt, "crop_long_side_cap": size, **timing(group),
                              "verdicts_identical": matched,
                              "unparseable": sum(r["verdict"] == "unavailable" for r in group),
                              "reference_gate_pass": matched == 148,
                              "different_ids": [r["id"] for r in group if not r["reference_match"]]})
            control = cells[0]
            baseline = control["ttft_median_s"]
            for cell in cells:
                reduction = None
                if (baseline and control["reference_gate_pass"] and cell["reference_gate_pass"]
                        and control["ttft_samples"] == cell["ttft_samples"] == 148):
                    # The recorded timings are decimal seconds. Compare the 10% boundary in decimal.
                    base = Decimal(str(baseline))
                    reduction = float((base - Decimal(str(cell["ttft_median_s"]))) / base)
                cell["ttft_reduction_fraction"] = reduction
            report = {"arms": cells, "short_dev_parseable_of_30": qualification, "short_test_eligible": short_eligible,
                      "published_hailo_ttft_s": 1.02,
                      "target_met": any(cell["ttft_reduction_fraction"] is not None and
                                        cell["ttft_reduction_fraction"] >= 0.10 for cell in cells[1:])}
    write_json(output / "measurement.json", report)


def main():
    if sys.argv[1:2] == ["stage"]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--release", required=True, type=Path)
        parser.add_argument("--benchmark-crops", required=True, type=Path)
        parser.add_argument("--stage1-crops", required=True, type=Path)
        parser.add_argument("--out", type=Path)
        stage(parser.parse_args(sys.argv[2:]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("E5", "E10"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    guard, hb = device_backend()
    return guard.run(measure, args.mode, args.output, hb)


if __name__ == "__main__":
    raise SystemExit(main())
