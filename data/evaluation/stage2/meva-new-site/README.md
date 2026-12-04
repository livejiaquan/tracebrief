# New sites without forklifts: false detections per camera-hour on public CCTV (MEVA, 2026-12-03)

**Question.** At sites the detector has never seen and that have no forklifts, how many false forklift boxes and false close-call candidates does TraceBrief produce per camera-hour?

**Data.** 12 fixed cameras of the *Multiview Extended Video with Activities* (MEVA) dataset by Kitware Inc. and the Intelligence Advanced Research Projects Activity (IARPA), licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). One five-minute daytime clip per camera: seven school cameras, two bus-station, two hospital and one admin building, indoor and outdoor, 1080p H.264 at 30 fps; 60 camera-minutes in all. The videos are not redistributed; `clips.json` lists each clip with its file name and SHA-256. No changes were made to the footage.

**Protocol.** `PREREG.md` was written before any detector ran on these clips and was not changed. TraceBrief's own sampling (1 frame per second), detector wrappers and candidate grouping of the overnight scan's detection stage, on the host CPU; detector v5 at its frozen confidence 0.40 and detector v4-S at 0.25 for comparison; no ignore zones or objects. MEVA has no forklift class and these sites have no forklifts, so every forklift box and every candidate counts as false. Every forklift box at the frozen confidence was looked at on contact sheets (kept locally, not published); none showed a forklift or similar industrial truck.

## Results (60 camera-minutes, so counts equal rates per camera-hour)

| | Detector v5 | Detector v4-S |
|---|---|---|
| False forklift boxes | 87 | 476 |
| Sampled frames with a false forklift box | 87 | 470 |
| False close-call candidates | 9 | 13 |

The v5 boxes came from five cameras: a parked dark SUV on one school camera (51 boxes, no candidate), entrance doors and a stair landing with people on another (22 boxes, 6 candidates), a stairwell wall and bench at the bus station (9 boxes, 2 candidates), people by a hallway table (3 boxes, 1 candidate) and a cluster of people on a stair landing (1 box). Seven of the twelve cameras gave no forklift box at all. Per-camera counts for both models: `results.json`.

**Visual check.** Because the two models' candidates together stayed under the protocol's limit of 200, the visual check ran on every v5 candidate crop with the shipped look-v2-fast prompt (Qwen2-VL-2B on the CPU): it marked **9 of 9** as showing no forklift, so each would reach the morning list marked as doubted for the reviewer (candidates are flagged, never removed).

## The same clips on the UGen300, end to end (2026-12-04)

The released overnight scan (`python -m tracebrief.scan --until-idle`, shipped site defaults: detector v5 HEF at 0.40, 1 frame/s, one decode worker, visual check with Qwen2-VL-2B on the chip, drafts on open) ran on a UGen300 on the Thunderbolt 4 USB-C port of an ASUS Zenbook 14X (i7-1260P, AC power), once. The 12 clips were laid out as an NVR export (`CAMERA/CAMERA_YYYYMMDD_HHMMSS.avi`, recording times from the file names); `site-meva.json` is the site file.

| | |
|---|---|
| Launch to finished morning list (start-up, the 30 s settle wait, detection, visual checks) | 206 s for one camera-hour: 17.5 camera-hours per hour |
| Per-file detection | 15.2 s of detector inference and 112.5 s waiting for decoded frames in 140.4 s: decoding set the pace, not the chip |
| False close-call candidates (detector v5 HEF) | 3 (two at the school entrance camera, one at the bus-station underpass), against 9 for the same model as ONNX on the CPU |
| Marked as doubted by the visual check on the chip | 0 of 3: it answered yes to a forklift on each |

The three check crops show a school entrance with people and an underpass with a bench and one person; none shows a forklift. With the same look-v2-fast prompt the CPU check marked all nine ONNX candidates as showing no forklift, so on the chip this check does not yet catch these false forklifts; the reviewer does, from the evidence frames. One run, one hour of footage.

Files in `device/`: `device_result.json` (wall time, per-file results, the morning list), `device_jobs.json` (detector and visual-check records per file, with model hashes and the check's raw answer), `device_scan.log`, `site-meva.json`, `run_meva_device.cmd` and `analyze_meva_device.py` (`TB_HOME` is the local install folder).

**What this does not show.** Both runs are negative tests at non-warehouse sites: it says nothing about forklift recall at a new warehouse, and one hour of daytime footage from 12 cameras is a small sample. Person recall was not measured because MEVA boxes only the people taking part in annotated activities.

Files: `PREREG.md` (protocol), `clips.json` (footage), `results.json` (settings, model hashes, per-camera counts, box-by-box review, visual-check result), `candidates_v5.json`, `per_frame_v5.jsonl` (every v5 detection), `run_meva.py` (the script; local install paths come from environment variables).
