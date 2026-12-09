# The Zenbook's own Intel CPU and Iris Xe iGPU against the UGen300 (Stage II, 2026-11-14)

**Conditions: ASUS Zenbook 14X (Intel Core i7-1260P, Iris Xe, 16 logical CPUs, 15.7 GB), AC power, Windows 11; OpenVINO 2026.4.1; nothing else heavy running, the UGen300 not used.** The UGen300 numbers these are compared with come from other sessions on the same laptop (`device/o2s-max`, `device/look-fast-bench-3a`). The i7-1260P has no NPU (OpenVINO lists CPU, the Iris Xe as GPU.0 and the discrete graphics adapter as GPU.1, which was not used).

## Detector (`detector/`)

Detector v4-S, the ONNX model the app runs, on 256 pre-letterboxed frames of `warehouse-1`, host NMS included (`i3bench.py`): ONNX Runtime on the CPU (4 threads, as the app runs it), OpenVINO FP32 and INT8 on the CPU, OpenVINO FP16 and INT8 on the iGPU, at batch 1, batch 8 and in throughput mode. INT8 is NNCF post-training quantization calibrated on frames of warehouse-2/3 (`quant.log`). `runs/*.json` holds each run with its detections; `summary.json` adds box agreement with the ONNX Runtime run (IoU ≥ 0.5). `contention.jsonl` (`contention.py`) decodes four synthetic ten-minute recordings with ffmpeg d3d11va on the same iGPU, alone and beside iGPU inference, unpaced and paced to 25 frames/s.

## Visual check (`vlm/`)

Qwen2-VL-2B-Instruct exported with optimum-cli (`--weight-format int8` and `int4`), run with OpenVINO GenAI on the iGPU (INT8, INT4) and on the CPU (INT4), with TraceBrief's look-v2-fast prompt (same SHA-256 as the device run), greedy, the frame padded and resized to 336 as on the device, a fresh chat per crop, on the 216 natural detector v4 candidates of the look benchmark's test split (104 true pairs, 112 false; mostly rendered scenes). `answers.jsonl` has one line per crop and mode (text, seconds, time to first token, host CPU-seconds, verdict); `meta.json` the device, versions, prompts and load time. `bench_vlm.py`, `analyze_vlm.py` and the `.cmd` files are the scripts; `pip-freeze.txt` the environment.

## What it shows

`docs/FACTS.md` (`intel.*`) recomputes the numbers.

- Detector: 6.31 FPS on the CPU as the app runs it, 20.6 FPS with OpenVINO INT8 on the CPU, 69.5 FPS with INT8 on the iGPU in batches of eight; the INT8 model found 483 of 486 reference boxes. The UGen300 on the same laptop: `device3a.max_path_fps`.
- The iGPU is also the video decoder: decoding beside unpaced iGPU inference took 9.3–14.2 times longer.
- Visual check: 3.32 s per crop on the iGPU (INT8) against 1.99 s on the UGen300 (`device3a.fast_bench`), with a CPU core busy for each check; the same verdict as the device on 188 of 216 crops; INT4 on the iGPU left 88 answers unreadable.

One run per arm; the GPU clock was not pinned; no OpenVINO model cache, so load times include kernel compilation. The device answers come from a different session (2026-11-10).
