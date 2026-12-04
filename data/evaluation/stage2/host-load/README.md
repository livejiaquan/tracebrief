# Host load of an overnight scan: CPU only against the UGen300 (Stage II)

**Conditions: UGen300 over USB at 0.9 A (reduced-performance mode); synthetic footage.** These records answer one question with measurements: how much of the site PC does a night of TraceBrief's overnight scan take, with every model on the host CPU and with the detector and the VLM on the UGen300? They were made on 2026-11-06 on the same PC as the other device records. The device speeds are 0.9 A speeds; re-measure on a 3 A USB-C port before quoting them as the device's.

| | |
|---|---|
| Host | Intel Core i7-10700 (8 cores, 16 logical CPUs), 32 GB, Windows 11; WSL 2 with 16 virtual CPUs and 20 GB |
| CPU only | `TRACEBRIEF_BACKEND=cpu` in WSL (Python 3.13 vision environment): detector v4-S ONNX on 4 threads in `scripts/scan_worker.py`, Qwen2-VL-2B Q4_K_M + mmproj Q8_0 in the resident llama.cpp look worker (8 threads, the default), Qwen2.5-1.5B Q4_K_M in the resident draft worker (4 threads); ffmpeg 6.1.1 in software (WSL has no hardware decoder) |
| UGen300 | `TRACEBRIEF_BACKEND=hailo` on Windows (HailoRT 5.3.2, Python 3.10): detector HEF o2s and Qwen2-VL-2B HEF on one VDevice, the VLM also drafting; ffmpeg 6.1.2 on the host with d3d11va (Intel UHD 630) as the site file's `"hwaccel": "auto"` chose, and software decoding in two extra runs |
| Footage | `make_long_site.py`: each camera one 1 h recording, `CAM01_20261104_220000.mp4` …, the three bundled 10 s clips (1080p H.264, 30 fps) looped in a camera-specific order and joined without re-encoding, so 13.1 Mbit/s with keyframes 1 s apart (`g1`). `g2`: the clips re-encoded once with libx264 at a 13 Mbit/s target and a keyframe every 2 s (11.7 Mbit/s as encoded), then looped |
| Scan | the defaults of `config/site.example.json`: Fast search, 1 frame/s, `decode: auto` (keyframes only when they are at most 1 s apart, else every frame), 2 decoder threads, drafts overnight |

## How a run works

`host_load.py` runs the scan the way `python -m tracebrief.scan --until-idle` does (`scan.Scanner`), in phases, and `sampler.py` (psutil, a separate process) records every second the busy fraction of each logical CPU and the CPU-seconds and memory of the run's process tree by kind of process:

1. **baseline** (30–60 s): nothing loaded; shows what the rest of the host does.
2. **load**: UGen300: loading both HEFs. CPU: one warm-up candidate that starts the two llama.cpp workers (not counted below).
3. **detection**: every recording through the scan's sampler and detector, with candidates and evidence frames saved. The visual checks and drafts are left out of this phase (`server.review_candidates` replaced by a no-op) so they can be measured on their own; decoding (ffmpeg, which the scan starts) runs beside the detector, and the sampler tells their CPU apart.
4. **visual_check**, then **draft**: `server.review_candidates` on 24 of the night's candidates, one from each recording in turn: the same calls the scan makes, on the CPU workers or on the device.

`analyze.py` joins the phases with the samples (`analysis.json` in each run); `summarize.py` turns the runs into per-camera-hour and per-candidate rates and night totals (`summary.json`). On the CPU runs a second sampler ran on Windows (`host-samples.ndjson`), because the WSL work shows there as `vmmemWSL`; "free logical CPUs" below are always the Windows host's, every process counted.

| Run | Backend | Footage | Decoding | Review |
|---|---|---|---|---|
| `runs/cpu-g1-16` | CPU | 16 × 1 h, keyframes 1 s | software | 24 candidates |
| `runs/hailo-g1-16` | UGen300 | 16 × 1 h, keyframes 1 s | d3d11va | 24 candidates |
| `runs/cpu-g2-2` | CPU | 2 × 1 h, keyframes 2 s | software | none |
| `runs/hailo-g2-2` | UGen300 | 2 × 1 h, keyframes 2 s | d3d11va | none |
| `runs/hailo-g2-2-sw` | UGen300 | 2 × 1 h, keyframes 2 s | software | none |
| `runs/hailo-g1-2-sw` | UGen300 | the first 2 of the 16 recordings | software | none |

## Results: 16 cameras × 1 h, keyframes 1 s apart

Measured per phase. Host CPU-seconds are the run's own processes; "free" is the Windows host's idle logical CPUs (of 16), the average and the busiest second. In the baselines 14.4 (CPU run) and 14.7 (UGen300 run) were free: about 1.5 logical CPUs go to the rest of the PC (other applications and the WSL VM's idle load).

| Phase | CPU only: wall | host CPU-s | avg / peak busy | free avg / min | peak RSS | UGen300: wall | host CPU-s | avg / peak busy | free avg / min | peak RSS |
|---|---|---|---|---|---|---|---|---|---|---|
| Detection, 16 recordings (decode + detector + evidence) | 4,388 s | 13,033 (decode 1,650, detector side 11,383) | 2.97 / 4.78 | 11.3 / 6.8 | 0.5 GB | 2,387 s | 1,805 (decode 1,111, detector side 694) | 0.76 / 3.21 | 12.9 / 8.6 | 0.5 GB |
| Visual check, 24 candidates | 279 s | 2,046 | 7.34 / 8.15 | 7.2 / 2.4 | 4.8 GB | 368 s | 22.7 | 0.06 / 0.66 | 14.7 / 12.1 | 0.3 GB |
| Draft, 24 candidates | 282 s | 912 | 3.23 / 6.20 | 11.6 / 8.9 | 4.9 GB | 938 s | 46.5 | 0.05 / 0.68 | 14.7 / 8.2 | 0.3 GB |

Per candidate: visual check 11.6 s and 85.3 host CPU-seconds on the CPU, 15.3 s and 0.95 on the UGen300; draft 11.8 s and 38.0 against 39.1 s and 1.94. Every one of the 48 visual checks confirmed its pair; all 24 CPU drafts were the model's own, as were all 24 device drafts (none fell back to the template). The first 8 recordings alone (the scan takes them one at a time): detection 2,224 s and 6,519 CPU-seconds on the CPU, 1,188 s and 911 on the UGen300.

**Candidates: 3,845 in the 16 camera-hours (about 240 per camera-hour), the same on both backends.** The looped synthetic clips show a forklift and a person close together most of the time. A real site has far fewer, so the night totals below are an upper bound for the review phases; scale them with `per_100_candidates` by the site's own count.

### A night, measured and extrapolated

Review totals are **extrapolated from the 24 measured candidates** at the synthetic density; the 12 h rows are **extrapolated from measured per-hour rates**.

| Night | CPU only: detection wall / CPU-s | review (check + draft) wall / CPU-s | UGen300: detection wall / CPU-s | review wall / CPU-s |
|---|---|---|---|---|
| 8 cameras × 1 h (1,922 candidates) | 2,224 s / 6,519 (measured) | 44,917 s / 236,963 | 1,188 s / 911 (measured) | 104,595 s / 5,555 |
| 16 cameras × 1 h (3,845 candidates) | 4,388 s / 13,033 (measured) | 89,857 s / 474,050 | 2,387 s / 1,805 (measured) | 209,245 s / 11,112 |
| 16 cameras × 12 h | 52,646 s / 156,403 | at this density: 1,078,236 s | 28,646 s / 21,658 | at this density: 2,510,808 s |
| Per 100 candidates | | 2,337 s / 12,329 | | 5,442 s / 289 |

### Keyframes 2 s apart (2 cameras × 1 h each, per camera-hour)

With keyframes further apart than the 1 s sampling interval the scan decodes every frame, and decoding becomes most of the host's work:

| Run | Detection wall per camera-hour | Host CPU-s per camera-hour (decode / rest) |
|---|---|---|
| CPU only, software decode | 535 s | 1,653 (874 / 778) |
| UGen300, d3d11va | 638 s | 183 (138 / 46) |
| UGen300, software decode | 447 s | 784 (741 / 44) |
| (keyframes 1 s: CPU only, software) | 274 s | 815 (103 / 712) |
| (keyframes 1 s: UGen300, d3d11va / software) | 149 s / 127 s | 113 / 124 |

The iGPU decoder saves host CPU but limits throughput when every frame is decoded (638 s per camera-hour, slower than the CPU-only scan); software decoding on the UGen300 path is faster and uses about half the CPU-only path's host CPU.

## What this shows, and what it does not

- **Host load.** With the UGen300 the detection phase used 7.2 times fewer host CPU-seconds (1,805 against 13,033) and finished in 54% of the time; a visual check used about 1/90 and a draft about 1/20 of the host CPU-seconds. During the device's review phases about 14.7 of 16 logical CPUs stayed free on average, against 7.2 (2.4 in the busiest second) during the CPU visual checks. The UGen300 frees the host for the NVR and other work.
- **Not faster per candidate at 0.9 A.** The device took 15.3 s per visual check and 39.1 s per draft against 11.6 s and 11.8 s on the CPU workers, so at the synthetic density a device night takes longer in wall time than the CPU-only one (about 59 h against 26 h for 16 camera-hours, both extrapolated). At real-site densities detection dominates, and there the device is faster.
- **Decoding stays on the host.** With 2 s keyframes it is most of the remaining host work (741–874 CPU-seconds per camera-hour in software).
- **Not like for like in every respect.** The CPU-only runs ran in WSL (no hardware decoder there) and the UGen300 runs natively on Windows; the device drafts with the VLM (24 of 24 passed the source checks here, but device drafts were weaker in `../device/look-agreement`), the CPU with Qwen2.5-1.5B. The CPU path uses at most 8 threads at a time because the scan takes one recording and one model step at a time; running several recordings in parallel would shorten its wall time and raise its load.
- **Synthetic footage.** 30 s of footage repeated: candidate density, scene content and bitrate are those of the samples, not a real site. Processes that start and exit within a second are not counted; the sampler costs about 0.01–0.02 logical CPUs and is left out.
- **One correction.** The first sampler keyed a process by its start time, which psutil derives from a boot time that moved inside WSL during `cpu-g2-2`; two running processes were counted twice at two instants. `analyze.py` removes these steps (listed in that run's `analysis.json` as `cpu_double_counts_removed`); the corrected decode CPU (1,748 s) matches the scan's own `decode_cpu_s` (1,746 s). The sampler now keys by process ID. The other runs needed no correction.
- **Outside process names.** The samples record processes outside the run only as `other-process`. The per-phase lists of the busiest outside processes (`top_outside_avg_cores`) named other applications on the PC and were removed from `analysis.json` and `summary.json`; every other field is as computed by `analyze.py` and `summarize.py`.

## Reproduce

```bash
python make_long_site.py --out FOOTAGE/g1 --cameras 16 --gop 1      # about 94 GB, 11 min
python make_long_site.py --out FOOTAGE/g2 --cameras 2 --gop 2
# CPU only (WSL): the clean-install environments and models, as scripts/run_tracebrief.py sets them
$VISION_PY host_load.py --backend cpu --site FOOTAGE/g1/site.json --runtime RUNTIME --out runs/cpu-g1-16 --review 24 --baseline 60
# UGen300 (Windows, from the device folder; a copy of the footage on a Windows disk, site.json rewritten with --watch)
venv\Scripts\python.exe host_load.py --backend hailo --manifest hailo-manifest.local.json --site g1\site.json --runtime RUNTIME --out OUT --review 24 --baseline 60
python analyze.py runs/NAME [--host-samples runs/NAME/host-samples.ndjson]
python summarize.py
```

For the CPU runs a Windows `sampler.py --out host-samples.ndjson --stop-file STOP` ran alongside. `--cameras K` scans the first K recordings (hard links in a separate watch folder); `--hwaccel off` sets software decoding.
