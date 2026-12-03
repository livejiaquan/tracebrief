# Host load of an overnight scan at 3 A: CPU only against the UGen300 on one laptop (Stage II)

**Conditions: UGen300 on the Thunderbolt 4 USB-C port of an ASUS Zenbook 14X, AC power, no reduced-performance warning (3 A); both backends on the same laptop; synthetic footage.** This repeats [`../host-load`](../host-load/README.md) (desktop, 0.9 A) with the same footage, scan settings, thread settings and scripts, on 2026-11-12. The CPU-only baseline was run again on the laptop so that both backends share one machine: the laptop's CPU is several times slower than the desktop's on this workload, so its CPU-only numbers must not be set against the desktop's.

| | |
|---|---|
| Host | ASUS Zenbook 14X UX5400ZF: Intel Core i7-1260P (4 performance + 8 efficiency cores, 16 logical CPUs), 15.7 GB, Windows 11; AC power, the default power plan |
| CPU only | `TRACEBRIEF_BACKEND=cpu`, natively on Windows (Python 3.10.22): detector v4-S ONNX on 4 threads in `scripts/scan_worker.py`, Qwen2-VL-2B Q4_K_M + mmproj Q8_0 in the resident look worker (8 threads, the default), Qwen2.5-1.5B Q4_K_M in the resident draft worker (4 threads); ffmpeg 9.0.2 in software (`--hwaccel off`, as the 0.9 A CPU run decoded) |
| UGen300 | `TRACEBRIEF_BACKEND=hailo`, HailoRT 5.3.2, firmware 5.3.2: detector build o2s_max (SHA-256 `7d2b22325a0a…`, 3 contexts) and Qwen2-VL-2B HEF (`7b2a8ee15269…`) on one VDevice, the VLM also drafting; ffmpeg 9.0.2 with d3d11va (Intel Iris Xe), as the site file's `"hwaccel": "auto"` chose |
| Footage | `../host-load/make_long_site.py --gop 1`: 16 one-hour recordings, 13.1 Mbit/s, keyframes 1 s apart. The script loops the three clips in the order (camera + k) mod 3, so cameras 1, 4, 7, … are byte-identical; CAM01–03 were built and CAM04–16 are hard links to them (the scan opens, hashes, decodes and detects every file on its own). [`site.json`](site.json) is the site file used |
| Scan | the defaults of `config/site.example.json`: Fast search, 1 frame/s, `decode: auto` (keyframes only), 2 decoder threads, drafts overnight |
| Software | the Windows kit's TraceBrief tree of 2026-11-10 (development build); `host_load.py`, `sampler.py`, `analyze.py`, `summarize.py` from [`../host-load`](../host-load/), unchanged |

## Results: 16 cameras × 1 h, keyframes 1 s apart

Host CPU-seconds are the run's own processes; "free" is idle logical CPUs (of 16), average / busiest second, every process on the laptop counted. Baselines: 15.7 (CPU run) and 15.5 (UGen300 run) free.

| Phase | CPU only: wall | host CPU-s | free avg / min | peak RSS | UGen300: wall | host CPU-s | free avg / min | peak RSS |
|---|---|---|---|---|---|---|---|---|
| Detection, 16 recordings | 11,812 s | 45,915 (decode 2,284, detector side 43,249) | 11.5 / 7.8 | 0.4 GB | 3,412 s | 4,477 (decode 2,790, scan process 1,684) | 13.0 / 6.1 | 0.5 GB |
| Visual check, 24 candidates | 937 s | 7,567 | 7.2 / 3.9 | 4.7 GB | 75 s | 27.1 | 15.2 / 14.2 | 0.3 GB |
| Draft, 24 candidates | 645 s | 2,676 | 11.0 / 6.5 | 4.7 GB | 687 s | 65.2 | 15.6 / 13.4 | 0.3 GB |

**Candidates: 3,845 on both backends**, as on the desktop. Every one of the 48 visual checks confirmed its pair; all 24 CPU drafts were Qwen2.5-1.5B's own and all 24 device drafts the device VLM's own (none fell back to the template).

Per candidate:

| | CPU only | UGen300 |
|---|---|---|
| Visual check | 39.0 s, 315 host CPU-s | 3.1 s, 1.1 host CPU-s |
| Draft step | 26.9 s (median 27.2), 112 host CPU-s | 28.6 s (median 27.2), 2.7 host CPU-s |
| Draft generation alone (`generation_stats.json`) | 26.0 s, 107 tokens, 4.1 tokens/s | 23.7 s, 154 tokens, 6.97 tokens/s |
| Visual check + draft | **65.9 s, 427 host CPU-s** | **31.8 s, 3.8 host CPU-s** |

The two backends split a candidate's work differently: the device's visual check asks look-v2-fast (a two-word verdict) and writes the description at the start of the draft step, because the draft prompt quotes it (about 5 s: draft step minus generation); the CPU's visual check asks look-v2, description included. Compare them on check + draft.

A night at this density (detection measured, review extrapolated from the 24 candidates, `summary.json`): 73.7 h CPU only against 34.9 h with the UGen300 for the 16 camera-hours.

## What this shows, and what it does not

- **On the same laptop at 3 A the UGen300 used 10.3 times fewer host CPU-seconds to detect** (4,477 against 45,915) and finished in 29% of the time; per candidate it took half the time (31.8 s against 65.9 s) with about 1/110 of the host CPU-seconds, and 15 of 16 logical CPUs stayed free during its review phases.
- **Not a pure power comparison with `../host-load`.** The machine, the detector build (o2s_max), and the code changed with the power supply: since 2026-11-06 the device visual check is look-v2-fast, the device scan runs in phases, and each recording is hashed again before its job completes. That re-hash (5.9 GB per file) sits inside the detection phase on both backends: about 38 s per recording on the CPU path, and on the UGen300 path 11 s per recording plus 485 s at the end, when the (here empty) review phases complete each file. Inside the per-recording detection windows only (`file_windows.json`, `file_windows.py`): 11,198 s and 45,635 CPU-seconds against 2,759 s and 4,155.
- **The desktop CPU was faster than this laptop's.** The desktop's CPU-only path took 23.4 s per candidate (check + draft) at 0.9 A, faster than the UGen300's 31.8 s here; the laptop's CPU detector used 3.8 times the desktop's CPU-seconds. Not diagnosed (efficiency cores, Windows against Linux onnxruntime, thread spin-waiting).
- **Decoding.** With keyframes 1 s apart d3d11va on the laptop used more host CPU (2,790 s) than software decoding (2,284 s); on the desktop it was the other way round.
- **Synthetic footage.** About 240 candidates per camera-hour; a real site has far fewer, so the review totals are an upper bound.

## Files

| File | What |
|---|---|
| `runs/cpu-g1-16/`, `runs/hailo-g1-16/` | `run.json` (host_load.py), `samples.ndjson` (sampler.py, one line per second), `analysis.json` (analyze.py) |
| `summary.json` | summarize.py over the two runs |
| `generation_stats.json` | every draft generation record of the two runtimes (CPU: the 24 measured plus the warm-up candidate) |
| `file_windows.py`, `file_windows.json` | detection CPU-seconds inside the per-recording `detect()` windows |
| `site.json` | the site file of the runs |

**One change to the raw records.** The sampler also lists, each second, the five processes outside the run that used the most CPU (`top_cores`); those lists name the laptop's other applications and are removed from every `samples.ndjson` here. Nothing else changed: the host-wide idle CPUs (`percpu`, `busy`) and the run's own process tree are as recorded. `analysis.json` and `summary.json` were then recomputed from these files; they equal the originals except for the dropped `top_outside_avg_cores`. `COPY_MANIFEST.json` gives SHA-256 of every file and of the originals.

## Reproduce

```
python ../host-load/make_long_site.py --out FOOTAGE/g1 --cameras 16 --gop 1
python ../host-load/host_load.py --backend cpu --site FOOTAGE/g1/site.json --runtime RUNTIME --out OUT --review 24 --baseline 60 --hwaccel off
python ../host-load/host_load.py --backend hailo --manifest hailo-manifest.json --site FOOTAGE/g1/site.json --runtime RUNTIME --out OUT --review 24 --baseline 60
python ../host-load/analyze.py runs/NAME        # summarize.py: with copies of analyze.py and summarize.py next to runs/
python file_windows.py ../host-load runs/cpu-g1-16 runs/hailo-g1-16 > file_windows.json
```
