# Device look-v2-fast on the look benchmark's test candidates at 3 A (2026-11-10)

**Conditions: UGen300 on the Thunderbolt 4 USB-C port of an ASUS Zenbook 14X, on AC power; HailoRT gave no reduced-performance warning (3 A).** Same device and host as [`../zenbook-3a/`](../zenbook-3a/README.md); HailoRT 5.3.2, firmware 5.3.2, `Qwen2-VL-2B-Instruct.hef` (3,255,444,179 bytes, the HailoRT 5.3.0 release; `meta.json` records its path and size, not its hash).

The Stage I crops (`../look-fast/`, `../zenbook-3a/`) are mostly easy true pairs. This run puts TraceBrief's device visual check on the harder set: the 216 natural detector v4 candidates of the look benchmark's test split, from held-out scenes, 104 true pairs and 112 false candidates (label from annotation IoU). It is the first device look-v2-fast measurement on these hard negatives.

## Result

| | |
|---|---|
| False candidates rejected (verdict check-suggested) | 18 of 112 (16.1%) |
| Real pairs kept (verdict confirmed) | 103 of 104 (99.0%) |
| Unreadable answers among the 216 | 0 |
| Seconds per crop (median), VLM resident | 1.99 s |

So at the crop level the visual check passes almost every real pair and turns away about one false candidate in six; it is a check on candidates, not a filter that removes most false ones.

## How it was made

TraceBrief's own code on the device: `look_fast.PROMPT` (look-v2-fast, SHA-256 `e572f20325bd…`, 6 tokens) with `look_fast.VerdictEnd`, `look_fast.parse` and `look.verdict`; frames from `hailo_backend.vlm_frame` (pad to square, 336×336); Hailo's system message; greedy decoding, seed 19. Every crop's SHA-256 (`items_test.json`) was checked before the device was opened. The run also answered the benchmark's 114 constructed look-alike negatives and 13 LOCO crops with the person unknown, and wrote six descriptions (`mode: describe`); they are in `answers.jsonl` but not in the figures above.

## Files

| File | Contents |
|---|---|
| `answers.jsonl` | One line per crop and mode: raw text, tokens, seconds, time to first token, parsed answer, verdict |
| `meta.json` | Device identity, HEF path and size, prompt versions and SHA-256, system message, seed, VLM API values |
| `items_test.json` | The 343 test crops of the look benchmark: group, label, ground-truth fields, crop file and SHA-256 (SHA-256 of this file `00f6dc6b9189…440e9`) |
| `COPY_MANIFEST.json` | SHA-256 of every file here |

The crops themselves are not copied (they come from the third-party and synthetic footage of the benchmark). `docs/FACTS.md` recomputes the figures from these files (`device3a.fast_bench`).
