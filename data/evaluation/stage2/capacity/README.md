# Scan throughput: parallel decode workers and the throughput fix (Stage II, 2026-11-16/17)

**Conditions: UGen300 on the Thunderbolt 4 USB-C port of an ASUS Zenbook 14X (i7-1260P, 16 logical CPUs, Iris Xe), AC power (3 A); detector o2s_max, HailoRT 5.3.2; the detection phase only (no visual checks or drafts), Fast search at 1 frame/s; synthetic footage.** Harness: a copy of `../host-load/host_load.py` (`m1/zenbook-helpers/host_load_m1.py`: points at the kit tree, passes the scan's `ignore=` keyword, records `decode_workers`), one device process at a time.

Footage (1080p H.264, built by `../host-load/make_long_site.py` and the I1 decode test):

| Name | Recordings | Keyframes | Decode | Candidates |
|---|---|---|---|---|
| g1 | 16 × 1 h | 1 s apart | software, keyframes only | about 240 per camera-hour (3,845) |
| g1z | the same | | | 0: one whole-frame forklift ignore zone per camera, so no pair forms (stands in for a sparse site) |
| g2 | 8 × 1 h | 2 s apart | d3d11va on the Iris Xe | about 240 per camera-hour (1,920) |
| g2z | the same | | | 0 |

Only 3 (g1) and 2 (g2) distinct files exist; the others are hard links, so concurrent readers can share the page cache.

| Folder | What |
|---|---|
| `m1/<footage>-k<K>/` | M1 (2026-11-16/17): K decode workers feeding one UGen300 (`decode_workers`), before the throughput fix. `run.json` (harness record: phases, settings, device, per-file timing) and `extract.json` (per file: candidates, SHA-256 of the candidate list and of the decompressed observations, timing, decoder) |
| `tp/<footage>-k<K>/` | The same runs after the throughput fix (2026-11-17): the hash in the first read, evidence images off the scan path, the decoder chosen per file (g2: d3d11va with select before download) |
| `m1/m1_summary.json`, `m1_analyze.py`, `m1_capacity.py`; `tp/tp_summary.json`, `tp_compare.json`, `tp_compare.py`, `tp_chain.*` | The analysis written at the time (it also used the per-second samples, which are not copied) |
| `m1/zenbook-helpers/` | Harness copy, extract script, chains, site preparation |

The per-second host samples (`samples.ndjson`, about 40 MB) and GPU counters stayed in the work folder; `docs/FACTS.md` uses only `run.json` and `extract.json`.

## What it shows

`docs/FACTS.md` (`capacity.*`) recomputes the numbers: camera-hours of footage per hour of detection = sampled frames ÷ 3,600 ÷ detection-phase wall hours.

- Before the fix, at the synthetic density, a recording's 168.9 s (mean, one worker) held 11.1 s of re-hashing (6.6%) and 90.4 s of waiting for evidence images (53.5%), each image its own ffmpeg run. The re-hash was not the bottleneck.
- More decode workers help up to about four; the chip never received more than about 60 frames/s.
- After the fix: about 21 and 27 camera-hours per hour with one and eight workers on g1, 13.5 and 17.7 on g2 (was 5.3 and 9.7), 37 and 59 on g1z.
- Every run with several workers, and every run after the fix, gave every file the same candidates and observations.

One run per cell; synthetic footage only; no H.265 or real NVR footage; no full night.
