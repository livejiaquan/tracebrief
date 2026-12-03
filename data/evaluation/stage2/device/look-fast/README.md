# UGen300 visual check: the verdict first, the description when needed (look-v2-fast, 2026-11-09)

**Conditions: UGen300 over USB at 0.9 A (reduced-performance mode)**, as every record in [`../`](../README.md): Qwen2-VL-2B-Instruct.hef (SHA-256 `7b2a8ee1…`), HailoRT 5.3.2, greedy decoding, seed 19, Hailo's system message, the VLM resident and its context cleared before and after every generation. Re-measure on a 3 A USB-C port before quoting any time.

## Why

A device look-v2 answer is about 50 tokens and took 14.4 s per crop (median), 2.5 s of it to the first token and the rest the description, at about 4 tokens/s. The verdict needs two words. look-v2-fast (`src/tracebrief/look_fast.py`) asks look-v2's two questions (forklift or similar powered industrial truck visible; person visible) for a two-word yes/no answer and stops reading after the second answer (`look_fast.VerdictEnd`, at most 6 tokens). The description is asked for afterwards, from the same crop, with look-v2's description request alone (`look_fast.DESCRIBE_PROMPT`, reading stopped at the end of the first sentence), only for a candidate that is drafted or opened. look-v2 itself (`look_prompt.py`, `scripts/look_local.py`) is unchanged and stays the CPU path's check.

## Rule (`PREREG.json`, written before any fast answer existed)

- **Dev:** 30 natural candidate crops from the dev split of the look benchmark (`DEV.json`, rule in `select_dev.py`: 15 true pairs, 15 false candidates, labels from ground truth; no Stage I test crop and no crop from a Stage I dev or test run). Device look-v2 was run on them first as the reference. At most five prompt variants, tried on dev only; selection: ≥ 29/30 readable and median ≤ 4 s, then the highest verdict agreement with device look-v2.
- **Test:** the 148 Stage I test crops, once, with the selected prompt. Adopt for device mode only if verdict agreement with device look-v2 ≥ 95% (≥ 141/148), agreement with the visual labels on both fields not worse than look-v2's 141 by more than 2 crops (≥ 139), and median ≤ 4 s per crop.

## Dev iterations (`dev/ITERATIONS.json`)

| Variant | Readable | Same verdict as look-v2 | Labels, both fields (look-v2 17) | Median s | What happened |
|---|---|---|---|---|---|
| v1 | 30 | 1 | 1 | 3.57 | The example answer in the prompt ("yes no") was copied on every crop |
| v2 | 27 | 25 | 17 | 3.51 | No example; 3 answers turned into prose ("Yes, a forklift …") |
| v3 | 7 | 0 | 0 | 2.82 | look-v2-style per-word definitions; a single "Yes" on 23 crops |
| v4 | 30 | 11 | 9 | 3.51 | "Yes or No … separated by a comma"; the second answer copied the prompt's "No" on 19 crops |
| **v5** | **30** | **28** | **19** | **3.58** | v2 with "each with one word" and "no explanation"; selected |

v5's two disagreements with look-v2 (de0427, de0452) are crops where v5 matches the ground-truth label and look-v2 does not. Device look-v2 itself confirmed 29 of the 30 dev crops, so dev, like the Stage I test, hardly measures false-candidate rejection.

## Test (`test/answers.jsonl`, `test_results.json`)

| | look-v2-fast (v5) | Device look-v2 (`../look-agreement/device_answers_fixed.jsonl`) |
|---|---|---|
| Same verdict as device look-v2 | **148 / 148** (rule ≥ 141) | |
| Same `forklift` / `person` answer | 148 / 148, 148 / 148 | |
| Answers that could not be read | 0 | 0 |
| Agreement with the visual labels, both fields | **141 / 148** (rule ≥ 139) | 141 / 148 |
| Seconds per crop, median / p95 (generation, VLM resident) | **3.51 / 3.52** (rule ≤ 4.0) | 14.39 / 20.3 |
| Time to first token, median | 2.53 s | 2.55 s |
| Tokens per answer, median | 4 ("Yes. Yes" 144, "Yes. No" 4, each with the end token) | 47 |

All three conditions hold, so **device mode adopts look-v2-fast**. The time is now almost all prefill (image and prompt); the rest is three answer tokens.

**The description, generated later** (same 148 crops, after the verdicts): 7.4 s median, 8.9 s at the 95th percentile, 21 tokens; all 148 readable and all stopped at the end of the first sentence; median 16 words, 7 over the requested 20; none repeats "powered industrial truck" (70 of 147 look-v2 descriptions did). A first stop rule that only cut at a line break let the model write more sentences to the 64-token limit (18.4 s at p95 on dev, `dev/run1`); the first-sentence stop was fixed on dev before the test run. The descriptions were not audited for factual errors.

So a candidate costs 3.5 s at the visual check and, when it is drafted or opened, 7.4 s for its description: 10.9 s against 14.4 s if every candidate is described, 3.5 s if none is.

## In the app (device mode)

- Visual-check phase: `device_pipeline.visual_check` asks look-v2-fast; the check records `prompt_version: look-v2-fast` and `description_pending: true`.
- Draft phase (overnight, or when a review is first opened): `device_pipeline.generate` first writes the description (`describe`) and then drafts, so the draft prompt quotes it as before; still inside the draft phase, one model, no switch.
- Review UI: opening a candidate whose description is pending calls `POST /api/jobs/<job>/events/<event>/description`, which runs in the server's single device worker (behind any running job or draft, so a job's phases are never split) and adds a `description-written` entry to the record's hash chain.
- `runtime.look_mode = "full"` keeps the look-v2 check on the device.

## Demo night again (`night/`)

`../run_phases.py night` on the same demo site (`scripts/make_demo_site.py`, 9 recordings, drafts overnight) with the app in device mode, so each candidate got the look-v2-fast verdict in the visual-check phase and its description just before its draft:

| | 2026-11-05 (look-v2) | 2026-11-06 (look-v2) | **2026-11-09 (look-v2-fast)** |
|---|---|---|---|
| Detection | 16.4 s | 13.0 s | 18.2 s |
| Visual checks (9 candidates) | 128.4 s | 130.9 s | **33.7 s** (3.6 s per check, median) |
| Drafts | 368.2 s | 377.0 s | 458.0 s, of which 62.7 s the 9 descriptions (6.8 s median) and 393.2 s the drafts (375.4 s on 2026-11-06) |
| Start to finish | 516.3 s | 524.1 s | **512.9 s** |
| Verdicts | 9 confirmed | 9 confirmed | 9 confirmed |
| Drafts that passed the source checks | 8 / 9 | 8 / 9 | 9 / 9 |
| Model switches; phases interleaved | 1; no | 1; no | 1; no |

With drafts overnight every candidate is drafted, so every candidate is also described and the night saves only what look-v2-fast saves minus the descriptions: 95 s fewer in the visual checks, 63 s more for the descriptions, and the drafts, which now quote the shorter descriptions (none repeats "powered industrial truck"), came out 18 s longer in all. The night is about as long as before. The saving is real where a candidate is not drafted at once: a site that drafts on first open, or a candidate dismissed from its verdict and crop, costs 3.5 s instead of 14.4 s. Files: `night/night-summary.json`, `night-status.json`, `night-files.json`, and the nine-candidate job records in `night/jobs/` (copied from the run's runtime folder). The run used ffmpeg 6.1.2 from another conda environment on the host, because the package-cache copy named in `../README.md` could not start outside its environment.

## Files

| File | Contents |
|---|---|
| `PREREG.json` | The rule, written before any look-v2-fast answer |
| `select_dev.py`, `DEV.json` | Dev crop rule and the 30 crops with their SHA-256 and labels |
| `look_fast_device.py` | Device driver (Windows host): look-v2 reference, fast variants, descriptions |
| `dev/variants_v*.json`, `dev/run*/` | Each dev variant's text, answers and run metadata |
| `dev/ITERATIONS.json`, `dev/dev_results.json` | The dev scores and the selection |
| `test/answers.jsonl`, `test/meta.json` | The test run: 148 verdicts, then 148 descriptions |
| `analyze.py`, `test_results.json` | The scoring and the decision |
| `night/` | The demo night with look-v2-fast |
