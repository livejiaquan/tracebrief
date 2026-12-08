# Stage I device targets revisited on the UGen300 (2026-12-08)

Earlier records missed two Stage I device targets: at least 40 FPS for the detector while the visual check runs, and a 12-hour full-workflow soak (`conc.*`, `workflow.*`, `workflow2.*` in [FACTS.md](../../../../docs/FACTS.md)). These runs measure both targets again, plus the 14-camera sizing question behind the first one. [device/WHY.md](device/WHY.md) gives the background.

**Pre-registration.** [device/PREREG.md](device/PREREG.md) was written and frozen on 2026-12-08 at 02:05 +08:00, before any run, with the protocol, the pass rules and the scripts. Every trial is kept, including stopped ones.

**Conditions.** ASUS Zenbook 14X (i7-1260P), Windows 11, on AC power. One UGen300 on the laptop's Thunderbolt 4 USB-C port at 3 A; the night summaries record no reduced-performance warning. HailoRT 5.3.2 and device firmware 5.3.2. Detector v5 HEF `14296717d80d…` and Qwen2-VL-2B HEF `7b2a8ee15269…`, the pins of [config/hailo-manifest.json](../../../../config/hailo-manifest.json). Times are local (+08:00).

| Run | When | What it measured | Pre-registered result | Fact |
|---|---|---|---|---|
| E1 `collected/quick01/scheduler` | 13:41–13:43 | Detector frames completed inside Qwen2-VL-2B verdict calls, both models in one process on one VDevice, in four arms with scheduler priority 16, 31, 31 and 16 | Missed (40 FPS) | `remedy.overlap_fps` |
| E2 `collected/quick01/short-calls` | 13:43–13:49 | Effective detector rate and the longest stall when the visual check is one long call, split around the detector batches, or only the fast verdict | Passed (split and short only) | `remedy.short_calls` |
| E3 `collected/quick01/capacity` | 13:48 | Stopped before any replay: the controller read an older device record without its `per_file` field (`KeyError('per_file')`). The record path was changed and E3 rerun as cap02 | Incomplete | none |
| E3 `collected/cap02` | 13:55–14:06 | Three fresh replays of the 12 MEVA clips of `meva.device_rate` as a phased night, against an ideal-overlap bound | Passed (16.8 camera-hours per hour) | `remedy.capacity` |
| E4 smoke `collected/smoke01` | 13:48–13:54 | One demo night through the new soak controller, retries off | Night passed; flag false, see below | `remedy.smoke` |
| E4 soak `collected/soak01-partial` | 14:06–16:55 | Back-to-back full-workflow nights toward 12 hours, first attempt and at most one retry recorded separately | Stopped by the controller's own error | `remedy.soak01_partial` |
| Offline check `collected/netwatch-soak01` | 14:06–17:14 | Network connections held by Python and FFmpeg processes during soak01 | (not a gate) | `remedy.offline_soak01` |
| E4 soak `soak02` | 17:14–05:20 (to 12-09) | The 12-hour rerun with the fixed controller: 133 logical nights back to back, first attempt and at most one retry recorded separately | Raw missed (one first-attempt failure); policy passed | `remedy.soak02` |
| Offline check `soak02/netwatch` | 17:14–05:41 (to 12-09) | Network connections held by Python and FFmpeg processes during soak02 | (not a gate) | `remedy.offline_soak02` |

The 12-hour rerun (soak02) ran from 17:14 on 12-08 to 05:20 on 12-09 with the fixed controller and ended on its schedule. Of 133 logical nights, 132 passed on the first attempt. In night 51 (21:45) the first attempt failed while loading Qwen2-VL-2B: a USB control transfer failed (`LIBUSB_ERROR_IO`, then `HAILO_COMMUNICATION_CLOSED(62)`) before any job started, and the UGen300 enumerated again at a new USB address (`usb/001:011` to `usb/001:012`). That matched the pre-registered retry rule; the one retry in a fresh process passed (8 of 8 records verified). Under PREREG.md the raw gate is therefore missed, because a first-attempt failure counts even when its retry succeeds, and the policy gate (every logical night served after at most one retry) passed. The tracked inputs kept their hashes. `soak02/` holds the controller's `events.ndjson` and `result.json` (workspace path replaced by `<TB_HOME>`) and the offline check's samples in `soak02/netwatch/samples.ndjson`.

## What each experiment does

- **E1** ([device/device_calls.py](device/device_calls.py) `scheduler`). Eight fixed central crops of bundled `warehouse-1.mp4` frames 30 to 240 are the verdict inputs. A second thread drives detector batches of eight back to back while the main thread runs the eight verdicts. The rate counts batches that completed inside a verdict call, over the summed call time. Controls: the eight verdicts with the VLM alone, and five seconds of detector traffic with the VLM idle (`controls.json`). `capabilities.json` records which scheduler setters the installed HailoRT exposes.
- **E2** (`short-calls`). Six serial arms on the same crops: `long` (verdict and description in one call, then 32 detector batches per crop), `split` (fast verdict, 16 batches, the description as a follow-up on the kept context, 16 batches) and `short` (fast verdict, then 32 batches; descriptions deferred to when a reviewer opens the candidate). One call at a time, so no detector frame runs during a VLM call; the gain is shorter stalls, not overlap.
- **E3** ([device/workflow.py](device/workflow.py) `capacity`). Each replay is a fresh process and runtime through the phase-order timing helper of the workflow soaks, timed from launch to exit. The ideal-overlap bound keeps the rest of the wall time and removes the shorter of the detection and visual-check phases. The 12 input hashes in `meva-inputs.json` equal those of [meva-new-site/clips.json](../meva-new-site/clips.json) and were checked unchanged after the runs.
- **E4** (`workflow.py soak-smoke` and `soak`). The inner night harness of the 11-28 and 12-02 soaks (demo site, fresh analysis process, event verification, fingerprints) under a new controller that records the first attempt and an optional retry of each logical night separately. A passing night has 9 candidates, 8 of 8 verified event records and the fingerprints of the earlier soaks.

## The smoke's flag and the controller versions

`smoke01/result.json` has `smoke_pass: false` although its night passed. The flag also requires every tracked input to keep its hash, and those inputs include `workflow.py` itself, which was edited during the smoke to change the path of the device record that the capacity replay reads, after the stopped E3 attempt. The `provenance.json` files show the three versions by their SHA-256 (of the original files, before the workspace path was replaced here):

| `workflow.py` | Used by |
|---|---|
| `2bbd78f9eccc…` | smoke01 (as recorded at its start) |
| `96fb6747dd04…` | cap02 and soak01 |
| `4dcb4f8ba901…` | soak02; the copy in `device/` |

The copy in `device/` differs from the soak01 version only in `latest_write`: in the original file, restoring the earlier function below reproduces `96fb6747dd04…` byte for byte.

## The soak01 stop: folder-walk bug and fix

The controller walks each night folder every 2 s, looking for new files, to detect a hang. At the end of night 31 the night harness's cleanup stage deleted the night's runtime and demo-site folders (16:55:52.909 to 16:55:53.144); the walk at 16:55:53.186 reached a folder that no longer existed. In the soak01 version, `rglob` itself raised `FileNotFoundError` outside the per-file `try`, which ended the controller (`experiment-error` in `events.ndjson`, `result.json`). Night 31 had already finished: its `stages.txt` ends with `end 0` and its `console.log` shows 8 of 8 records verified. The first 30 nights are counted in `remedy.soak01_partial`; a stopped run cannot pass the 12-hour gate.

```python
# soak01 (96fb6747dd04…)
def latest_write(folder):
    latest = 0
    for path in folder.rglob("*"):
        try:
            latest = max(latest, path.stat().st_mtime_ns)
        except FileNotFoundError:
            continue
    return latest
```

The fix (in `device/workflow.py`) also catches `FileNotFoundError` and `NotADirectoryError` around the whole walk, so a folder that vanishes mid-walk is skipped. The 12-hour run restarted as soak02.

## Offline check

[device/netwatch.ps1](device/netwatch.ps1) ran as a separate PowerShell process without admin rights. About every 5 s it listed every TCP connection (`Get-NetTCPConnection`, listening sockets included) and UDP endpoint (`Get-NetUDPEndpoint`) whose owning process was `python`, `pythonw`, `ffmpeg` or `ffprobe`, which includes the soak controller itself, and classified the remote addresses (loopback, LAN, the remote-access range, other). Wi-Fi stayed on during the soak for remote access to the laptop, so this shows that no such process held a connection while a network was available; it is not an air-gapped run. A connection opened and closed between two samples would not be seen.

## Files

`soak02/` holds the 12-hour rerun's controller record, result and offline-check samples. `device/` holds PREREG.md, WHY.md (trimmed to the measured records), the scripts (`device_calls.py`, `workflow.py`, `run_remedy.ps1`, `netwatch.ps1`; the local workspace is the `TB_HOME` environment variable) and `collected/`, the run records. Native HailoRT logs, stdout and stderr captures, per-night file lists and retained runtimes were not copied. [COPY_MANIFEST.json](COPY_MANIFEST.json) lists every copied file with its hash and what was changed.
