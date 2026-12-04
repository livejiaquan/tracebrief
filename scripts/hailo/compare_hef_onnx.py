#!/usr/bin/env python3
"""Compare a detector HEF on the UGen300 with its ONNX model on the CPU: pair precision and recall on the Stage I test runs.

Both detectors run through the app's own video paths (compact_vision for the ONNX model, device_pipeline for the HEF)
with the settings of the search the loaded HEF was compiled for, on the nine scorable Stage I test runs
(data/evaluation/compact/v1/evaluation_fps1.json). scripts/vision_evaluate.py scores both against the same simulator
boxes (data/evaluation/phase2/gold.json). The HEF passes when its pair precision and its pair recall are each no more
than --tolerance (default 0.02, two percentage points) below the ONNX model's.

Run on the Windows device host from the checkout, in the UGen300 environment of README.md with onnxruntime added
(TRACEBRIEF_BACKEND=hailo and TRACEBRIEF_HAILO_MANIFEST set; stop the app first, since one process holds the device):

    python scripts/hailo/compare_hef_onnx.py --videos data/phase2-primary --output build/parity

--videos holds the original test videos (data/evaluation/phase2/README.md shows how to fetch them). The output folder
must not exist yet; it receives both sets of predictions and both score files.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
COHORT = ROOT / "data/evaluation/compact/v1/evaluation_fps1.json"
GOLD = ROOT / "data/evaluation/phase2/gold.json"


def load(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def predict_and_score(label: str, analyze, videos: list, settings: dict, output: Path) -> dict:
    """Run one detector over the videos, save each analysis as vision_evaluate.py reads it, and score them."""
    predictions = output / "predictions" / label
    for video in videos:
        folder = predictions / video.stem
        result = analyze(video, {**settings, "output_dir": str(folder)})
        (folder / "analysis.json").write_text(json.dumps(result), encoding="utf-8")
    scores = output / f"{label}_scores.json"
    subprocess.run([sys.executable, str(ROOT / "scripts/vision_evaluate.py"), "--predictions", str(predictions),
                    "--compact-gold", str(GOLD), "--output", str(scores)], check=True, capture_output=True, text=True)
    return load(scores)["pair_evidence"]


def verdict(onnx: dict, hef: dict, tolerance: float) -> list:
    """The pair measures on which the HEF falls more than tolerance below the ONNX model (empty: passed)."""
    return [metric for metric in ("precision", "recall")
            if onnx[metric] is None or hef[metric] is None or onnx[metric] - hef[metric] > tolerance]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", type=Path, required=True, help="folder with the original Stage I test videos")
    parser.add_argument("--output", type=Path, default=ROOT / "build/parity")
    parser.add_argument("--tolerance", type=float, default=0.02, help="largest allowed drop in pair precision or recall")
    args = parser.parse_args(argv)

    from tracebrief import compact_vision, device_pipeline, server

    videos = [args.videos / run["video"] for run in load(COHORT)["runs"]]
    if missing := [video.name for video in videos if not video.is_file()]:
        raise SystemExit(f"Missing Stage I test videos in {args.videos}: {', '.join(missing)}")
    profiles = server.search_profiles()
    if server.backend() != "hailo" or profiles.get("reason"):
        raise SystemExit(profiles.get("reason") or "Set TRACEBRIEF_BACKEND=hailo and TRACEBRIEF_HAILO_MANIFEST to the local manifest.")
    settings = load(ROOT / "config" / profiles["profiles"][0]["settings_file"])
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = server.device_runtime()
    print(f"HEF {runtime.models['detector']['file']} sha256={runtime.models['detector']['sha256']}; "
          f"ONNX {settings['model_path']}; confidence {settings['confidence']}")
    scores = {
        "onnx": predict_and_score("onnx", compact_vision.analyze_video, videos, settings, args.output),
        "hef": predict_and_score("hef", lambda video, cfg: device_pipeline.analyze_video(runtime, video, cfg), videos, settings, args.output),
    }
    for label, pair in scores.items():
        shown = {metric: "none" if pair[metric] is None else f"{pair[metric]:.3f}" for metric in ("precision", "recall")}
        print(f"{label}: pair precision {shown['precision']}, recall {shown['recall']} (TP {pair['tp']}, FP {pair['fp']}, FN {pair['fn']})")
    failed = verdict(scores["onnx"], scores["hef"], args.tolerance)
    print(f"FAIL: HEF pair {' and '.join(failed)} more than {args.tolerance:.2f} below ONNX" if failed
          else f"PASS: HEF pair precision and recall within {args.tolerance:.2f} of ONNX")
    return 1 if failed else 0


if __name__ == "__main__":
    from tracebrief import device_guard
    sys.exit(device_guard.run(main))
