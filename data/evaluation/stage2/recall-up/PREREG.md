# Recall-up: forklift recall at an unseen real site, pre-registered plan

Status: written before any model was run for this study. The only thing run before this file was `code/split.py`, which reads the LOCO annotation file and the time stamps in the file names (no detector output) and writes `meta/split.json`. Registration time and the SHA-256 of this file are recorded in `logs/PREREG.sha256.txt`, written right after this file and before anything else.

Everything is in `<TB_HOME>/stage2/recall-up/`. The shipped detector (v5, `detector-v5/freeze/v5/`), its settings, its checkpoints and all frozen results under `detector-v4/`, `detector-v5/`, `tracebrief/` and `release-1204c/` are only read, never written. Nothing here is adopted into the app; this is a measurement for a pilot plan.

## 1. Question

v5 (YOLOX-s 416, two classes, frozen confidence 0.40) finds 0.314 of the forklifts at the held-out real site (LOCO subset 3), at precision 0.776 (`v5.loco`). The pilot target is 0.80 recall. Two cheap levers are measured:

- **Arm A**: lower the confidence threshold, no training.
- **Arm B**: label N frames from the site's own earlier footage and fine-tune v5 on them (few-shot site adaptation), then score on the site's later footage.

## 2. Model and fixed inputs

| Item | Value |
|---|---|
| v5 ONNX | `detector-v5/freeze/v5/yolox-s-warehouse-v5.onnx`, sha256 `35981c6de5815c824c328b397d368b0d84633fa34599ba271ef4b945d56b2f07` |
| v5 checkpoint (init for Arm B) | `detector-v5/runs/v5/best.pth` (epoch 6), sha256 `7c74e3c3e1f8a5e97f9c4fede822bafdcf0dd9e8ce476e09206cb6b067c52f1f` |
| Runner | `detector-v5/code/run_images.py`, sha256 `58b5d76ce9f137d9887097c1db10004c96c6b112865998e1ecb976cc04616bd4`: app `compact_vision` preprocess/decode, cache ≥ 0.05, NMS IoU 0.45 |
| LOCO / keremberke scorer | `detector-v5/code/score_images.py`, sha256 `7058ed395c5586e780d08113f66ef8863e1e3807c6c0554942f67900a68990cb` (the code behind `v5.loco`) |
| Mendeley runner / scorer | `detector-v5/code/run_frames.py` (`32db5ecea5121cf0bae000f4672453f9e65684488f081b3f3eb63171ff9f3e43`), `detector-v5/code/score_mendeley_test.py` (`a67cfa92d246c600e033423c576fe83757485d0a113c9b7c2415cecddad1cf3b`) |
| App decode | `tracebrief/src/tracebrief/compact_vision.py`, sha256 `8c7a540237082d0f7bd42c9ca0d85b59a9ca8fc8c5590c3f6af1bc7205fc1a4e` (same as at v5's registration) |
| Mendeley labels | `detector-v5/label-test/returned/mendeley_test_labels_dev3_clean29.json` (`9e81c48b15c7d57153cfdf470b3c331585e09719409432a69817eeba57fc8eba`), manifest `label-test/manifest.js` (`096dc00eb0581f0edc745ced352d6ae3c754068ea1df66657cedf86e7fc77953`) |
| Split | `meta/split.json`, sha256 `b6b07d9fb4aa14e869f6ba186a2ef0abf288e3c81a632150ed6bfd01f9cc923b`, from `code/split.py` (`3555ddfa93eea31da1578e15e0cbebaf61f284d7fbdb196c417a892053e96a66`) |

Python: `<TB_HOME>/stage1/clean-install/tracebrief/.venv-vision/bin/python` (torch 2.14.1 CPU, onnxruntime 1.31.0), always with `-I`. CPU only.

## 3. Split of LOCO subset 3 (fixed, `meta/split.json`)

LOCO subset 3 is one recording day: three fixed cameras (session 2019-12-17_10, Cam1–3, about 78 min) and handheld RealSense / Kinect walks (sessions _5 to _9), some of them at the same time as the fixed cameras. Frames are 5–35 s apart per camera.

- One clock for all cameras: Unix seconds (fixed cameras) and Unix milliseconds (RealSense) from the file names. T0 = the earliest clocked frame.
- **Adaptation side A**: t < T0 + 32 min. **Buffer** (dropped): 32–34 min. **Held-out side H**: t ≥ T0 + 34 min. All cameras are cut at the same moment, so no moment of the site is on both sides, and minutes 30–37 contain no GT forklift on any camera (the cut falls between forklift trips). In pilot terms: label frames from the first half hour, test on the following 44 minutes.
- **Kinect frames are excluded from both sides** (45 images, 13 forklifts): their device clock cannot be aligned with the others.
- The cut was chosen from GT counts and time stamps only (enough forklifts on both sides, a forklift-free gap at the cut), before any model was run.

| Side | Images | GT forklifts | Images with a forklift | Pallet trucks | Stillages |
|---|---|---|---|---|---|
| A (adaptation) | 355 | 89 | 77 | 130 | 29 |
| buffer (dropped) | 38 | 0 | 0 | 15 | 1 |
| **H (held-out)** | **435** | **86** | **77** | 150 | 347 |
| Kinect (dropped) | 45 | 13 | 12 | 13 | 25 |

**Labelled training frames.** For seed s ∈ {1, 2, 3}, the A keys (sorted) are shuffled with `random.Random(20261209 + s)`; the first N are the labelled frames, N ∈ {50, 100, 200}. Draws are nested (50 ⊂ 100 ⊂ 200 for a seed): a pilot labels more frames of the same footage. Uniform draws, so most labelled frames have no forklift (forklift images per draw, seeds 1/2/3: N=50: 15/12/12; N=100: 22/22/25; N=200: 44/45/50).

**Labels.** Only LOCO's own human GT boxes: GT `forklift` → forklift. Pallets, pallet trucks, stillages and small load carriers stay unlabelled (hard negatives, as in v4/v5). LOCO has no person class, and no model may produce labels here, so **persons in the labelled site frames are unlabelled** and act as background in the loss. This can lower person detection at this site; LOCO cannot measure it (no person GT), so the person count at 0.40 on H is reported, and person AP50 is checked on keremberke and Mendeley (§7). Frames are stored 640 px wide (JPEG q95), as v4 stored LOCO training frames, and nothing is grey-filled.

**Calibration pool** (threshold choice only, §5): for a fine-tuned arm, A minus its N training frames; for unchanged v5 and the N = 0 control, all of A. These frames are near in time to the training frames, so calibration numbers are optimistic; they are never reported as results.

H is never used for training, threshold choice, schedule choice or any decision before the scores below.

## 4. Arms

| Arm | What | Seeds |
|---|---|---|
| A | v5 unchanged. Thresholds 0.40, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05 on **all 873** subset-3 images (the `v5.loco` set) and on H | — |
| A-cal | v5 unchanged at the threshold the §5 rule picks on all of A; scored on H | — |
| B-N (N = 50, 100, 200) | v5 fine-tuned with N labelled A frames plus replay of v5's original training mix (§6) | 1, 2, 3 |
| B-0 (control) | the same schedule with replay only, no site frames: separates "site frames" from "more fine-tuning" | 1 |

The baseline for every Arm B number is unchanged v5 on the same H images (Arm A on H).

## 5. Metrics and threshold rule

- **Primary**: on H, forklift AP50 (VOC all-point over all cached detections ≥ 0.05), and forklift recall and precision at confidence 0.40 and at the threshold chosen on the adaptation side. Definitions are those of `score_images.py` (greedy matching at IoU ≥ 0.5 by descending confidence; P / R at the threshold), applied by importing that file unchanged and restricting the GT and detection sets to the H keys. FP count and TP count are reported with each P / R.
- **Threshold rule** (fixed now): grid {0.05, 0.10, …, 0.40}. Pick the **lowest** threshold at which forklift precision on the arm's calibration pool is ≥ 0.75 with ≥ 10 forklift detections behind it; if none qualifies, 0.40. (0.75 ≈ v5's own precision at this site, 0.776.)
- **Secondary**: full threshold sweep on H for every arm; false-forklift rate on pallet trucks and stillages on H (IoU ≥ 0.3, `score_images.py` definition); person detections ≥ 0.40 on H (count only); a paired block bootstrap on H (2-minute clock blocks, 2,000 resamples, seed 20261209) of arm − v5 for AP50 and recall at 0.40. Seeds give the training-and-draw spread; the per-seed numbers and their mean are both reported.

## 6. Fine-tuning recipe (Arm B), fixed now

- Init: the v5 checkpoint above (strict load, hash checked). Model code, SimOTA loss with L1 term, EMA 0.99 (YOLOX `ModelEMA`, new at the start), gradient clip 10, AdamW weight decay 5e-4, augmentation (scale jitter p 0.5, s ∈ [0.6, 1.5], then YOLOX `TrainTransform` flip 0.5, HSV 0.5; no mosaic or mixup) are v5's, imported from `detector-v5/code/train_v5.py` unchanged.
- **Batch 8 = 4 site frames + 4 replay frames** every iteration. Site frames: the N labelled frames, reshuffled on each pass. Replay: v5's training mix as `train_v5.epoch_records(sets, 9)` (the v4 per-epoch mix plus every Mendeley training frame, 7,333 images, v5's own labels and pseudo-labels unchanged), shuffled with the seed. B-0 uses 8 replay frames.
- **600 iterations** (fixed; no early stopping, no checkpoint selection; the EMA weights after iteration 600 are the result). For N = 50 / 100 / 200 that is 48 / 24 / 12 passes over each labelled frame.
- lr 2.5e-4 (v5's base lr), linear warm-up over the first 50 iterations, cosine to 0.1× at iteration 600.
- Seeds: torch / numpy / random seeded with 20261209 + s; the draw uses the same s.
- Export: ONNX opset 11, `images` 1×3×416×416 → `raw_predictions` 1×3549×7, exactly as `detector-v5/code/freeze_export.py`; PyTorch / ONNX Runtime parity at atol = rtol = 1e-3 on 2 H-free frames (A side). Scored through the same app runner as v5 at the same NMS.
- Threads: up to 3 runs in parallel, threads split so the total is ≤ 16. Thread counts do not change the protocol.

**Run order, if CPU time runs out** (budget: finish by 07:00 local): B-50/100/200 seed 1 and B-0 seed 1 first, then seed 2 of B-50/100/200, then seed 3. Whatever has not finished is reported as not run, with the measured seconds per iteration.

## 7. "Nothing else broke" checks

For every Arm B model that finishes (not only the best one), with the same runners and scorers as v5's frozen results:

- keremberke test (42 images): forklift AP50 and person AP50 at the scorer's definitions, confidence 0.40.
- Mendeley factory CCTV test, 29 clean clips (258 frames scored), `score_mendeley_test.py` with the clean29 labels: forklift and person AP50, P / R at 0.40.
- LOCO H: false-forklift rate on pallet trucks and stillages.

Unchanged v5 is re-run through the same commands as the reference; its numbers must reproduce the frozen ones (keremberke 0.860 / 0.483, Mendeley clean29 forklift 0.682 / person 0.919) or the difference is reported.

## 8. Pass / report rules

- **Stop rule (Arm A)**: the 0.40 row on all 873 images must reproduce recall 0.314 and precision 0.776 (three decimals; the frozen run had 59 TP / 17 FP of 188). If it does not, the study stops there and the mismatch is reported.
- **R1, recall raised** (per N): mean over finished seeds of recall_H(B-N, 0.40) − recall_H(v5, 0.40) ≥ 0.10, every finished seed > 0, and mean precision_H(B-N, 0.40) ≥ 0.70.
- **R2, AP50 raised** (per N): mean AP50_H gain ≥ 0.05.
- **R3, nothing else broke** (per model): keremberke forklift AP50 and person AP50 ≥ v5 − 0.05; Mendeley clean29 forklift AP50 and person AP50 ≥ v5 − 0.05; H false-forklift rate on pallet trucks and on stillages ≤ v5 + 0.03.
- **Headline arm, fixed now: N = 100.** The slide sentence is written about B-100 only if R1 and R3 hold for B-100 (all its finished seeds). It quotes the seed mean (and range) of held-out recall and precision at 0.40, and, separately labelled, at the adaptation-chosen threshold. If R1 or R3 fails, no slide sentence claims a gain; RESULTS.md says what the numbers do show. Other N are reported in the same table either way.
- **Every arm is reported**, including arms that lose recall, lose precision or break a check. Nothing is dropped after looking at H.
- Recall 0.80 is the pilot target, not a pass rule here. Whether any arm reaches it on H, and at what precision, is reported as is.

## 9. Known limitations, stated in advance

- One site, one day, one warehouse; LOCO frames are photos from fixed and handheld cameras, not continuous CCTV streams. A and H share cameras and layout (that is the pilot setting), so H measures adaptation to later footage of a known site, not to a new site.
- H has 86 forklift boxes in 435 images, strongly correlated in time; intervals are wide even with the block bootstrap.
- Persons in the labelled frames are unlabelled (§3).
- Short CPU schedule (600 iterations), one recipe, no tuning; a better recipe may do better.
- The calibration pool sits next to the training frames, so the chosen threshold may be too low for H; the H precision at that threshold shows the cost.
