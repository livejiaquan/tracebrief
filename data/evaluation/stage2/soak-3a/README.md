# Detector soak on the UGen300 at 3 A (Stage II, 2026-11-11/12)

**Conditions: UGen300 on the Thunderbolt 4 USB-C port of an ASUS Zenbook 14X (i7-1260P), AC power, no reduced-performance warning (3 A); HailoRT 5.3.2, firmware 5.3.2; the device alone.** The run settings in `settings.json` record `hailortcli run2 -t 540 set-net yolox_s_warehouse_v4_o2s_max.hef --batch-size 8` 72 times back to back. The driver read the chip temperature (`temp_read.py`) once before the first round and after each round. No video, no host pre- or post-processing and no VLM: this is the detector build under continuous load, not a TraceBrief night.

| File | What |
|---|---|
| `rounds/round-N.json` | The summary `hailortcli run2` wrote for round N: HEF path, inference mode, 540 s, FPS |
| `temps.txt` | One line per round: exit code, start time, the two chip temperature sensors (ts0, ts1) read after the round; an idle reading first and `DONE` with the end time last (UTF-16, as PowerShell wrote it) |
| `settings.json`, `temp_read.py` | The command settings from the original driver and the temperature reader |
| `COPY_MANIFEST.json` | SHA-256 of every file and where it was copied from |

The per-round console logs (`round-N.log`, progress-bar output only) were not copied; the run files name the HEF by path, not by hash.

## What it shows

`docs/FACTS.md` (`soak.*`) recomputes the numbers.

- All 72 rounds finished, 10.8 h from the first start to the end.
- The rate held at about 477 FPS for 49 rounds, stepped down once during round 50 to about 452 FPS (about 5% lower) and stayed there for the remaining 22 rounds, with no further drift.
- The chip reached at most 78.9 °C (from 35.4 °C idle). It was at 75.9 °C before the step and rose to 78.9 °C after it without another step, so the step is not explained by temperature alone; HailoRT 5.3.2 on this host exposes no clock reading. Temperatures are read between rounds, not during them.

One soak, one device, one laptop.
