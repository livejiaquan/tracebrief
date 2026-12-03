# Real factory CCTV through the overnight scan, with ignore zones and ignore objects (Stage II, 2026-11-14/15)

**Conditions: UGen300 on the Thunderbolt 4 USB-C port of an ASUS Zenbook 14X (i7-1260P), AC power (3 A); the overnight scan end to end (Fast search at 1 frame/s, look-v2-fast visual checks, drafts on open); real footage, no labels.**

**Data.** Önal, O., Dandıl, E. (2024). *Video Dataset for Safe and Unsafe Behaviours*, v1. Mendeley Data. https://doi.org/10.17632/xjmtb22pff.1. Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Changes: clips renamed and laid out as an NVR export of one night from 20:00. No endorsement is implied. No video or frame is copied here; the records hold counts, times and boxes only. Only clips with role `train` or `val` were used (566 clips, three cameras: two walkway views and a forklift area); no test-role clip.

| Folder | Run |
|---|---|
| `v4-no-zones/` | Detector v4 (o2s_max HEF, confidence 0.25), all 566 clips, no ignore rules: `summary.json`, `events.json`, `site.json` |
| `v4-zones/` | The same with three forklift-only ignore zones (`site-ignore.json`): the scan's one suggestion on the first camera, accepted as offered, and two zones drawn by hand from stills on the second camera |
| `v5-val-no-zones/`, `v5-val-zones/` | Detector v5 (o2s_max HEF, its frozen 0.40) on the 78 clean val-role clips (85 minus 7 that duplicate another clip), without and with zones |
| `objects/replay.json` | The saved detections of the v4 night and of the v5 val run replayed through no rules, the zones and ignore objects (`replay_objects.py`, `replay_objects_lib.py`); objects at min IoU 0.7; the replay reproduces the end-to-end row counts |
| `objects/synthetic_crossing.json` | A synthetic forklift driven across a remembered object: frames it would lose |

## What it shows

`docs/FACTS.md` (`real.*`) recomputes the numbers.

- Without ignore rules: 38 rows from 39 candidates in 1.294 camera-hours (29.4 per camera-hour), all confirmed by the visual check. Judged from the images, every row's "forklift" is fixed machinery (no real close call), and three clips with a real forklift in the aisle gave no forklift box at all (a v4 miss).
- With the zones: 1 row (a control cabinet), 943 forklift detections dropped, no person detection dropped.
- v5 on the clean val clips: 3 rows without rules, 2 with the zones (floor die plates in the aisle, which a zone cannot cover without hiding real forklifts there), 0 with ignore objects; on the forklift-area camera every frame with a forklift box kept it.

**In-sample.** The zones and objects were chosen on the same footage they are scored on (one from the scan's suggestion, the rest picked by the operator), and v5 was selected on val-role clips. These are short curated clips (0.18 camera-hours for v5), one run each, with no labels: row judgements are from looking at the images. They show the mechanism works on real footage, not how a new site would turn out.
