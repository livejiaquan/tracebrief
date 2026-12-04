# Detector v5 HEF (build o2s_max) on the UGen300 at 3 A: accuracy on real-image test sets against ONNX (2026-12-03)

**Conditions:** ASUS UGen300 (Hailo-10H) on the Thunderbolt 4 USB-C port of an ASUS Zenbook 14X (i7-1260P), AC power, HailoRT 5.3.2, firmware 5.3.2 (`device_run.json`). HEF `yolox_s_warehouse_v5_o2s_max.hef`, SHA-256 `14296717d80dd5da06660a9726eba7975e0e02bcfdc6cbfcac531b20f6706013`: the detector v5 build the app loads by default (the same recipe as the v4 o2s_max build, from `weights/yolox-s-warehouse-v5.onnx`). `build-inputs.json` records how it was built: Dataflow Compiler 5.3.0, optimization level 2, `compiler_optimization_level=max`, the 1,024 calibration and 80 acceptance frames with their dataset selectors and order digests, and the per-head SNR of the acceptance check (lowest 21.09 dB).

**What ran:** `../o2s-max/detect/device_detect.py` (byte-identical) on the pre-letterboxed frames of five sets: the 64 acceptance frames, 100 Stage I frames, keremberke test (42 images), LOCO held-out site (873 images) and the 285 Mendeley test frames (letterboxed with the app's own preprocessing by `make_mendeley_npz.py`). TraceBrief's `HailoDetector`, confidence 0.05 cached, NMS IoU 0.45, batch 1 and batch 8.

**How it was scored:** the same scorers and the same frozen confidence (0.40) as v5's ONNX results in `../../detector-v5/`: the image-set scorer for LOCO and keremberke with v5's ONNX detections as the paired reference (2,000 image resamples), and the pre-registered Mendeley scorer on the 29 clean test clips with the final labels of `../../detector-v5/mendeley-test/`.

| Test set | v5 on the UGen300 | v5 ONNX on the CPU | Paired difference, 95% CI |
|---|---|---|---|
| LOCO forklift AP50 / recall / precision | 0.353 / 0.298 / 0.767 | 0.362 / 0.314 / 0.776 | AP50 −0.025 to +0.009 |
| keremberke forklift AP50 / person AP50 | 0.845 / 0.459 | 0.860 / 0.483 | forklift AP50 −0.048 to +0.005 |
| Mendeley (29 clean clips) forklift AP50 / person AP50 | 0.688 / 0.916 | 0.682 / 0.919 | (not bootstrapped) |

Batch 8 returned exactly the batch-1 detections on every frame of all five sets, and TraceBrief's raw NMS-buffer parser agreed with HailoRT's own conversion on every frame (`device_detect.out`).

All five sets were written before the process ended. When the process then closed its device session, HailoRT reported a USB control-transfer failure, and the next process (the v4 HEF on the Mendeley frames, not used) found no UGen300; ten minutes later Windows still listed the UGen300 as not present (`device_close_error.txt`, kept unedited apart from the install path). This is the failure mode the app's replug message describes. The app keeps one device session open for the life of the process (`src/tracebrief/device_guard.py`), so a demo does not open and close sessions between clips.

## Stage I pair check on the device (2026-12-04)

`scripts/hailo/compare_hef_onnx.py`, the check a rebuilt HEF is held to ([HARDWARE_PLAN](../../../../../docs/HARDWARE_PLAN.md#check-the-hef-against-the-onnx-model)), run on the same laptop and UGen300 with this HEF: the nine scorable Stage I test runs (90 sampled frames) through the app's own detector paths, the HEF on the UGen300 and the same model's ONNX on the CPU, both scored by `scripts/vision_evaluate.py` against the same simulator boxes at confidence 0.40.

| | Pair precision | Pair recall | Matched / false / missed pairs |
|---|---|---|---|
| v5 HEF on the UGen300 | 0.946 | 0.898 | 53 / 3 / 6 |
| v5 ONNX on the CPU | 0.930 | 0.898 | 53 / 4 / 6 |

The script printed `PASS` and exited 0 (`pair-check/compare_stdout.txt`). The ONNX half repeats the pair counts recorded for gate N1a. `pair-check/run.json` has the command, the commit, the device and the HEF hash; `hef_scores.json` and `onnx_scores.json` have the per-run scores. The test videos were fetched with `scripts/vision_fetch_eval.py` as the documented steps say. The run used the host's existing Python 3.10 environment and manifest, not a fresh `.venv-hailo`.
