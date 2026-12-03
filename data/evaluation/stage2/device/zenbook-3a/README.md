# UGen300 at 3 A: the device records again on a Zenbook 14X (2026-11-10)

**Conditions: UGen300 on the Thunderbolt 4 USB-C port of an ASUS Zenbook 14X, on AC power; HailoRT gave no reduced-performance warning (3 A).** Every other record in [`../`](../README.md) was made at 0.9 A (USB-A, reduced-performance mode); this folder repeats the main ones under full power so the two can be compared.

| | |
|---|---|
| Device | ASUS UGen300 (Hailo-10H), USB, device `usb/001:005`, firmware 5.3.2 (release,app) |
| Host | ASUS Zenbook 14X UX5400ZF: Intel Core i7-1260P, Windows 11, AC power; the UGen300 directly on a Thunderbolt 4 USB-C port with its own cable (no hub) |
| Software | HailoRT 5.3.2 (driver, CLI, `hailo_platform`), Python 3.10.22 from conda-forge, numpy 2.2.6, opencv-python-headless 5.0.0.93, Pillow 12.3.0, ffmpeg 9.0.2; TraceBrief deployed natively with the Windows kit (`tracebrief`) |
| HEFs | detector build o2s, SHA-256 `87597f869386…`; Qwen2-VL-2B-Instruct.hef, SHA-256 `7b2a8ee15269…` (the same files as at 0.9 A) |

The host changed with the power supply (i7-10700 desktop at 0.9 A, i7-1260P laptop here), so host-side times (decoding, NMS, prompt preparation) are not a pure power comparison; token rates are computed on the device.

## Results

| | 0.9 A | **3 A** |
|---|---|---|
| Detector through `HailoDetector`, batch 1 / 8 (256 frames, host NMS) | 73.0 / 203.1 FPS | **99.7 / 321.5 FPS**, the same 486 detections |
| Qwen2-VL-2B load | 11.7 s | 10.3 s |
| Visual check (look-v2): time to first token, tokens/s, total | 2.56 s, 4.0, 13.8 s | **1.38 s, 6.81, 8.0 s** |
| Draft (VLM text-only): time to first token, tokens/s, total | 2.56 s, 4.0, 30.5 s | **1.39 s, 6.81, 17.9 s** |
| Detector while the VLM generates, same process | 0.43 FPS | 1.35 FPS (the GIL, not the device, limits it) |
| Second process opening the device | refused | refused (the same `HAILO_LIBUSB_FAILURE`) |
| look-v2-fast on the 148 Stage I test crops: same verdict as device look-v2; labels, both fields | 148 / 148; 141 | **148 / 148; 141**, and all 148 answers byte-identical to the 0.9 A run |
| look-v2-fast seconds per crop, median / p95; time to first token | 3.51 / 3.52 s; 2.53 s | **1.92 / 1.93 s; 1.36 s** |
| Description afterwards, median / p95 | 7.4 / 8.9 s | **4.16 / 4.99 s**; all 148 byte-identical to the 0.9 A run |
| Demo night with look-v2-fast (9 recordings, drafts overnight, four CPUs) | 18.2 s detection, 33.7 s checks, 458.0 s drafts; 512.9 s | **12.2 s, 19.6 s, 259.3 s; 294.7 s**; 9 confirmed, 1 model switch, phases never interleaved |
| Smoke test, one Fast search job on `warehouse-1` in device mode (model load included); translation; PDF | — | 56.6 s; 12.2 s; 3.3 s, PASSED (CPU mode also PASSED: 85.8 s) |

Greedy decoding with seed 19 gave the same text at both power levels, so full power changes the time only.

## Files

| File | Contents |
|---|---|
| `bench.json` | `scripts/hailo/bench_ugen300.py` (kit `bench.ps1`): device identity, load times, detector at batch 1 and 8, VLM visual check and draft, the same-process and second-process runs |
| `look_fast_answers.jsonl`, `look_fast_meta.json` | `../look-fast/look_fast_device.py --split test --describe` on the 148 Stage I test crops (SHA-256 checked against `look/FREEZE.json`). The driver writes a fixed `conditions` string naming 0.9 A into `meta.json`; for this run the conditions are the ones above |
| `look_fast_results.json` | Scored with `../look-fast/analyze.py`'s `score()` against device look-v2 (`../look-agreement/device_answers_fixed.jsonl`), the 0.9 A look-v2-fast answers (`../look-fast/test/answers.jsonl`) and the visual labels |
| `night/night-summary.json`, `night-status.json`, `night-files.json`, `night/jobs/` | `../run_phases.py night` (with the conditions string set for this host) on `scripts/make_demo_site.py --drafts overnight`; the nine-candidate job records |
| `smoke/cpu-summary.json`, `smoke/hailo-summary.json` | The Windows kit's smoke test in each mode |
| `check_setup-hailo.json` | `scripts/check_setup.py` with `TRACEBRIEF_BACKEND=hailo` |
| `COPY_MANIFEST.json` | SHA-256 of every file here |
