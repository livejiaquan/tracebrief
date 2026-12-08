# Why TraceBrief missed the Stage I device targets

Background written on 2026-12-08 before the runs, as the reason for [PREREG.md](PREREG.md). This copy keeps the measured records and the published HailoRT interface; the original also contained hypotheses about causes, which were removed. Paths are relative to the repository root. The system was one ASUS UGen300 (Hailo-10H) over USB, HailoRT and device firmware 5.3.2, on a Windows 11 Zenbook 14X (i7-1260P).

## A. Detector throughput during visual checks

### What was measured

- On the 3 A Zenbook, the unpaced detector ran at 210.6 FPS alone, 181.6 FPS with Qwen2-VL-2B and Whisper-Small resident and idle, and 164.9 FPS with Whisper-Base resident too. Paced at 17 frames/s it kept about 17 FPS in each idle-resident case. While another thread drove the VLM or Whisper, the detector fell to 0.1–0.3 FPS; beside the VLM a detector batch waited 30.9 s (median), with the process at no more than 1.1% of one CPU core. VLM verdict time rose from 2.01 s to 9.42 s while Whisper-Small transcribed. That lab used separate threads without TraceBrief's shared turn lock and reported rates over worker wall time, a different denominator from E1's in-call rate. See `docs/FACTS.md` at `conc.*` and `data/evaluation/stage2/concurrency/`.
- The earlier 0.9 A runs showed 0.37–0.43 detector FPS while the VLM generated in the same process, against 72–74 FPS single-frame detector-only. A second process could not open the USB device (`LIBUSB_ERROR_ACCESS` / `HAILO_LIBUSB_FAILURE`). See `docs/FACTS.md` at `device.same_process_fps`, `scripts/hailo/bench_ugen300.py` and `data/evaluation/stage2/device/bench/bench-o2s-phases.json`.
- The product runs in phases on purpose. `shared_vdevice` creates one ROUND_ROBIN VDevice with group `SHARED`. `HailoRuntime` passes one `Turns` lock to the detector, the VLM and the lazily loaded Whisper. `detect_batch` submits async bindings, waits for completion and checks callback errors before giving up its turn. `HailoVLM` holds its turn through generation, token reads and stream cleanup. `Scanner.next_step` drains detection work before visual checks and drafts. See `src/tracebrief/hailo_backend.py` and `src/tracebrief/scan.py`.

### What the records do and do not show

Resident models cost some detector throughput; an active GenAI call costs far more. The concurrency lab had no turn lock, so the turn lock is not what stopped the detector there. FACTS records that the GenAI binding holds the GIL while it reads tokens (`device.same_process_fps`). The records do not separate a host-side wait from device-side contention.

### HailoRT controls on this path

E1 records which of these methods the installed 5.3.2 Python build exposes (`collected/quick01/scheduler/capabilities.json`). The links point to the public 5.3.0 source, the 5.3-series release on Hailo's release list. [HailoRT releases](https://github.com/hailo-ai/hailort/releases)

| Control | What it offers on this path |
|---|---|
| ROUND_ROBIN | Runnable configured networks share device time; ordering can depend on readiness and priority. TraceBrief already requests it. [VDevice source](https://github.com/hailo-ai/hailort/blob/v5.3.0/hailort/libhailort/src/vdevice/vdevice.cpp) |
| Priority, threshold, scheduler timeout | `set_scheduler_priority`, `set_scheduler_threshold` and `set_scheduler_timeout` on a configured network group or on the `ConfiguredInferModel` returned by `InferModel.configure()`. Documented priority range 0–31, 16 normal. [C API](https://github.com/hailo-ai/hailort/blob/v5.3.0/hailort/libhailort/include/hailo/hailort.h), [Python API](https://github.com/hailo-ai/hailort/blob/v5.3.0/hailort/libhailort/bindings/python/platform/hailo_platform/pyhailort/pyhailort.py#L2749) |
| GenAI models | VLM and LLM constructors take an existing VDevice. The VLM interface exposes generation and context operations, with no scheduler priority, threshold or timeout. Whisper's `timeout_ms` is a transcription wait limit. The Model Zoo specifies one LLM/VLM per device. [VLM API](https://github.com/hailo-ai/hailort/blob/v5.3.0/hailort/libhailort/include/hailo/genai/vlm/vlm.hpp), [Model Zoo note](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/v5.3.0/docs/USAGE.rst#L145-L189) |
| Multi-process service | The 5.3-series source rejects the legacy multi-process flag for discrete devices and uses the device RPC path for Hailo-10H. The Windows USB open failure above applies to the tested pair of processes. [VDevice validation](https://github.com/hailo-ai/hailort/blob/v5.3.0/hailort/libhailort/src/vdevice/vdevice.cpp#L296-L311), [Hailo-10H multi-process example](https://github.com/hailo-ai/hailort/blob/v5.3.0/hailort/libhailort/examples/cpp/multi_process_example/multi_process_example.cpp) |

## B. Reliability and the cost of the failed nights

| Run | Outcome | Failure |
|---|---|---|
| Detector-only `soak-3a` | 72 of 72 rounds, 10.8 h; highest chip temperature 78.9 °C | None. CLI loop with the v4 detector HEF, no video or GenAI. `docs/FACTS.md` at `soak.*` |
| 11-28 phased workflow | 85 of 86 nights, 7.95 h | Night 21 failed while creating the VLM with HailoRT status 62 (`HAILO_COMMUNICATION_CLOSED`); the USB address changed from `usb/001:003` to `usb/001:004` and the next night passed. `data/evaluation/stage2/workflow-soak/nights.ndjson` |
| 12-02 phased workflow | 106 of 107 nights, 9.9 h | Night 78 failed while creating the VLM with HailoRT status 8 (`HAILO_INTERNAL_FAILURE`); the address changed from `usb/001:008` to `usb/001:009` and the next night passed. `data/evaluation/stage2/workflow-soak-1202/nights.ndjson` |

Together 191 of 193 nights passed (98.96%) across two builds; neither run reached 12 h. Each passing night completed the same scan and checks, with 7 accepted device drafts and 2 template fallbacks. Between-night chip temperatures were at most 53.8 °C and 57.7 °C. See `docs/FACTS.md` at `workflow.*` and `workflow2.*`.

Each failed night ended after about 20.3 s with no jobs, no checked list and no verified records: eight in-window recordings (99.9 s of footage), nine candidate checks and eight event records were not produced for that night. The next night started 8 s and 29 s after the failed one ended, on the new USB address, and passed in 325.6 s and 315.2 s with no replug request logged. Neither harness retried a failed night; E4's retry policy measures that.

## Does 14 cameras require 40 FPS during a check?

The finals sizing assumes 12 footage-hours per camera and a 10 h processing window. Fourteen cameras need `14 × 12 = 168` camera-hours. At the configured 1 sample/s that is 604,800 sampled frames, or 16.8 effective frames/s averaged over the window, including start-up, decoding, evidence and checks. Detector FPS inside a VLM call is a separate target.

`meva.device_rate` scanned 3,600.5 s of footage and checked its three candidates in 206.3 s: 17.45 camera-hours per hour, which projects 9.63 h for 168 camera-hours and 14.54 cameras in 10 h. That test used one camera-hour from 12 cameras, few candidates and on-open drafts. Detection spent 15.2 s in inference and 112.5 s waiting for decoded frames within 140.4 s of detection wall time. Hiding all 15.2 s of detector compute would give 191.1 s, 18.84 camera-hours per hour and 8.92 h for 14 cameras. See `docs/FACTS.md` at `meva.device_rate`, `meva.device_split` and `config.sample_fps`.

Other footage gives other rates: FACTS records 13.5 camera-hours per hour with one decode worker and 17.7 with eight on longer-keyframe synthetic footage, detection only (`capacity.after_fix`). The passing nights of the 12-02 workflow soak averaged 6.73 s of detection, 19.33 s of checks and 267.31 s of drafting in a mean analysis wall time of 296.88 s, on a short, candidate-dense demo site; perfect overlap of detection with the rest would remove at most 6.73 s from that (`workflow2.wall_s`, `data/evaluation/stage2/workflow-soak-1202/nights.ndjson`).
