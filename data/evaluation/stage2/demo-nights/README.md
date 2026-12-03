# Demo nights back to back on the UGen300 at 3 A (Stage II, 2026-11-13 to 11-17)

**Conditions: UGen300 on the Thunderbolt 4 USB-C port of an ASUS Zenbook 14X (i7-1260P), AC power (3 A); detector o2s_max and the Qwen2-VL-2B HEF on HailoRT 5.3.2; the demo site of `scripts/make_demo_site.py` (nine synthetic recordings, one outside the scan window), drafts overnight, the device scan in phases.** Each batch was one script that ran the whole demo night (detection, visual check, drafts) again and again, a new night after the previous one ended, checking `hailortcli scan` before each. The code was the TraceBrief build of that day.

| Folder | Batch | Nights | Records verified |
|---|---|---|---|
| `20261113-demo-rel/` | 2026-11-13 00:05–02:39 | 30 | no: this build wrote no event records yet |
| `20261113-rel-events/` | 2026-11-13 22:00–22:51 (event layer) | 10 | `verify.json` per night |
| `20261115-rel/` | 2026-11-15 21:43–23:25 | 20 | `verify.json` per night |
| `20261117-rel/` | 2026-11-17 21:49–22:40 (streamed hash, per-file decoder, background evidence, `decode_workers`) | 10 | `verify.json` per night; `compare.txt` compares each night with two 11-15 nights |

Per batch: `summary.txt` (the driver's line per night: exit code, start, seconds; later batches also the counts), `runN/night-summary.json` (the night record) and, where present, `runN/verify.json` (every event record checked by the verifier). `scripts/` holds the drivers. The 11-15 driver read the counts from the wrong folder, so its `summary.txt` lines have empty count fields; the counts are in each night's own `verify.json` and run log. Large per-night files (job folders, `night-files.json`, `night-status.json`, HailoRT logs) stayed on the Zenbook (`tracebrief\logs\`).

## What it shows

`docs/FACTS.md` (`demo.*`) recomputes the numbers.

- All 70 nights the four drivers recorded ended with exit 0, 8 recordings scanned and the same 9 candidates.
- The 40 nights with event records each gave 8 events and 8 of 8 records verified, with no event-layer problem.
- 273.7–296 s per night; most of it is drafts.

This is repeatability of one demo on one laptop, not accuracy on new footage, and not a count of every run ever made on the device: only nights inside these four batches are counted.
