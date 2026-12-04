# Detector build o2s_max against o2s on the UGen300 at 3 A (2026-11-10)

**Conditions: UGen300 on the Thunderbolt 4 USB-C port of an ASUS Zenbook 14X, on AC power; HailoRT gave no reduced-performance warning (3 A).** Same device, host and software as [`../zenbook-3a/`](../zenbook-3a/README.md).

| | |
|---|---|
| Device | ASUS UGen300 (Hailo-10H), USB, device `usb/001:005`, firmware 5.3.2 (release,app) |
| Host | ASUS Zenbook 14X UX5400ZF: Intel Core i7-1260P, Windows 11, AC power; the UGen300 directly on a Thunderbolt 4 USB-C port with its own cable (no hub) |
| Software | HailoRT 5.3.2; TraceBrief deployed natively with the Windows kit (`tracebrief`, Python 3.10) |
| HEF o2s | the detector build in use (detector v4, Dataflow Compiler 5.3.0, optimization level 2); 5 contexts, 13.4 MB; SHA-256 `87597f869386091b5bcdeddf0b2cb43e32ae3914be07969b3b8e96c72128053e` |
| HEF o2s_max | the same optimized (quantized) HAR as o2s, compiled again with `performance_param(compiler_optimization_level=max)`; 3 contexts, 14.2 MB (14,196,736 bytes); SHA-256 `7d2b22325a0aee2f12c5bd03958bf208177fd0f38fa67375fc068c840a4832e3` |
| VLM HEF | `Qwen2-VL-2B-Instruct.hef`, SHA-256 `7b2a8ee15269…` (unchanged; only the detector differs) |

The two detector HEFs carry the same quantized weights: level max raises the compiler's per-context resource ceiling from 60% to 100% (85% for weight memory), so the network is cut into fewer contexts. The compile is not byte-reproducible (the allocator searches partitions), so o2s_max is identified by its hash only.

## Why o2s needs 5 contexts and o2s_max 3

From the compile logs and the profiler digests in `compile/`:

- After the compiler's fusions the network has 109 layers, each needing a layer control unit (LCU); the Hailo-10H has 80. A single context therefore never fits (`Resources presolve failed: lcus=(109/80)` in every compile log), whatever the weights or input size.
- At the default level every resource is capped at 60% per context. o2s lands on 5 contexts, each using 45–60% of its LCUs (`o2s_recompile_profile_summary.json`: the profile of a recompile of the same HAR, same 5 contexts and size, other bytes).
- At level max the compiled HEF has 3 contexts using 85–91% of their LCUs (`o2s_max_profile_summary.json`). Two contexts were possible: the partitioner found valid 2-context partitions early in its search, then moved to 3 contexts because its performance estimate rated them faster, and selected 3. (Among the attempts it discarded, the most common message was `Too many subclusters (241 > 240)`, 15 of 26; that is a search statistic, not the reason 2 contexts were dropped.)
- The compression-1 build (26% of weights at 4 bits) and the 320-input build, both compiled at level max, also found valid 2-context partitions and also came out with 3 contexts (`o2s_c1_max_profile_summary.json`, `s320_o2_max_profile_summary.json`). With Dataflow Compiler 5.3.0 and its own performance estimate, 3 contexts is what level max chooses for YOLOX-s on this chip; a 2-context build would have to be forced and measured.

Fewer contexts means fewer reconfigurations and less DDR traffic per frame, which is where the device time goes: the profiler's per-context compute alone would allow far higher rates than either build reaches.

## Results

| | o2s | **o2s_max** |
|---|---|---|
| Detector v4 through `HailoDetector` (256 pre-letterboxed frames of `warehouse-1`, host NMS and box mapping), batch 1 / 8 | 97.75 / 321.29 FPS | **115.4 / 392.73 FPS** |
| Detections on those frames (batch 1 = batch 8) | 486 | 486 |
| Detections on 1,079 letterboxed test frames (`detect/`) | 1,045 boxes | the same 1,045 boxes on every frame, byte-identical files |
| VLM load; visual check time to first token, tokens/s | 10.4 s; 1.37 s, 7.13 | 9.97 s; 1.39 s, 6.84 (the detector HEF plays no part here) |
| Device alone, `hailortcli run2` (`run2/`), batch 1 / 8, mean of two rounds | 216.32 / 345.28 FPS | **283.49 / 479.50 FPS** |
| Demo night of `../zenbook-3a/` (`night/`): detection; visual checks; drafts; start to finish | 12.2 s; 19.6 s; 259.3 s; 294.7 s | **8.4 s**; 18.8 s; 247.3 s; **277.8 s** |

The benchmark ran o2s_max first, then o2s, in one session. The gain through TraceBrief's detector path (+18% at batch 1, +22% at batch 8) is smaller than the device-only gain (+31% at batch 1, +39% at batch 8 in `run2`). The frames are letterboxed before the TraceBrief timer starts; the timer includes HailoRT's host-side NMS and the box mapping in Python, which cost the same per frame with either HEF, while `run2` times the device alone.

Accuracy needs no new scoring: o2s_max returned exactly o2s's detections on every frame of the 64 acceptance, 100 Stage I, 42 keremberke and 873 LOCO test frames, so every score of o2s in `../hef-o2s/` ([device records](../README.md)) holds for it. `detect/scores/summary.json` is the scoring script's output for o2s_max all the same (Stage I pair evidence 52 / 2 / 7; keremberke forklift / person AP50 0.891 / 0.481). `detect/device_agreement_o2s_max.json` compares the o2s_max boxes with Hailo's emulators and ONNX on the same frames.

**Device alone.** `hailortcli run2` ran each HEF for 20 s at batch 1 and 8 (full_async, no host processing) in two rounds, alternating o2s, o2s_max and the Stage I YOLOX-tiny build (also 3 contexts: 325.29 / 474.08 FPS), so drift would show between rounds; the rounds agree within 0.2%, and within 0.9% for YOLOX-tiny at batch 8. The figures are the summary FPS each run wrote to its JSON. The run files name the HEF by path, not by hash.

**Demo night.** The night of `../zenbook-3a/` again with o2s_max on 2026-11-10 at 20:34 (same script, inputs and settings, its own runtime and log folders): 8 files detected, 9 candidates, all 9 confirmed as before, one model switch, phases never interleaved; every job record names detector HEF `7d2b22325a0a…`. The drafts are 89% of the night, so the faster detector shows mostly in the detection phase (−31%) and only −5.7% in the whole night.

## How it was made

`run2/`: `hailortcli run2 -t 20 set-net <hef> --batch-size N` per HEF, batch size and round, each writing its JSON. `night/`: `../run_phases.py night` as in `../zenbook-3a/`, on the same kit and inputs with detector HEF o2s_max and its own runtime and log folders.

The rest on the Zenbook, from `tracebrief\abcheck\` (the kit's repository, manifest and setup script untouched):

```bat
rem detect/ab_detect.cmd: TraceBrief's HailoDetector on the pre-letterboxed test frames, o2s_max then o2s
%PY% %D%\device_detect.py --hef tracebrief\hef\yolox_s_warehouse_v4_o2s_max.hef --out %D%\o2s_max --confidence 0.05 --sets accept stage1 kb_test loco_test
%PY% %D%\device_detect.py --hef tracebrief\hef\yolox_s_warehouse_v4_o2s.hef --out %D%\o2s --confidence 0.05 --sets accept stage1 kb_test loco_test
rem bench/ab_bench.cmd: the benchmark with a manifest copy naming o2s_max, then with the kit manifest (o2s)
%PY% %R%\scripts\hailo\bench_ugen300.py --manifest %D%\hailo-manifest.o2s_max.json --video %R%\data\samples\warehouse-1.mp4 --frames 256 --output %D%\bench_o2s_max.json --skip-process
%PY% %R%\scripts\hailo\bench_ugen300.py --manifest tracebrief\hef\hailo-manifest.json --video %R%\data\samples\warehouse-1.mp4 --frames 256 --output %D%\bench_o2s.json --skip-process
```

The test frames are the uint8 arrays the ONNX and emulator runs of `../hef-o2s/` used; their four `.npz` files were checked by SHA-256 on the Zenbook before the runs.

## Files

| File | Contents |
|---|---|
| `bench/bench_o2s.json`, `bench/bench_o2s_max.json` | `scripts/hailo/bench_ugen300.py --skip-process`: device identity, HEF hashes, load times, detector at batch 1 and 8, VLM visual check and draft, the detector while the VLM generates |
| `bench/ab_bench.cmd`, `bench/ab_bench.out` | The commands and their console output (with `hailortcli fw-control identify`) |
| `bench/hailo-manifest.o2s_max.json` | The manifest copy used for o2s_max |
| `detect/device_detect.py`, `detect/ab_detect.cmd`, `detect/ab_detect.out` | The driver, its commands and its console output |
| `detect/o2s/`, `detect/o2s_max/` | Per HEF: `device_run.json` (identity, HEF hash, throughput, the raw-buffer parser and batch-8 checks), and per frame set the source-pixel detections (`*_device_detections.json`) and HailoRT's own NMS conversion (`*_device.npz`) |
| `detect/device_agreement_o2s_max.json` | o2s_max boxes against Hailo's INT8 and full-precision emulators and ONNX |
| `detect/scores/summary.json`, `detect/scores/device_hailo/kb_test_dets.jsonl` | The scoring script's summary for o2s_max and its keremberke detections (paths inside point at the measuring machine's working folders) |
| `run2/*.json` | `hailortcli run2` per HEF, batch size and round |
| `night/night-summary.json`, `night-status.json`, `night-files.json`, `night/jobs/` | `../run_phases.py night` with o2s_max; the eight job records (`job.json` of each job, renamed by job ID as in `../zenbook-3a/night/jobs/`) |
| `compile/o2s_max_compile_record.json` | The compile of o2s_max: source HAR, extra script line, HEF hash and size, compile time |
| `compile/*_profile_summary.json` | Per-context digests of the Dataflow Compiler profiler (contexts, layers, LCU use, estimated rates) for o2s (recompile), o2s_max, compression 1 at max and 320 input at max; the profiler's own reports stay outside the repository |
| `COPY_MANIFEST.json` | SHA-256 of every file here |

`docs/FACTS.md` recomputes the figures `docs/` quotes from these files (`device3a.max_*`).
