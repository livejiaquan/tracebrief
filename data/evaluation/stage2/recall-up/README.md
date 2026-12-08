# Forklift recall at the held-out real site after labelling some of its frames (2026-12-09)

The shipped detector v5 finds about a third of the forklifts at the held-out real site, LOCO subset 3 (`v5.loco` in [FACTS.md](../../../../docs/FACTS.md)). The pilot plan asks a site for a short labelling round. This study measures what that buys, and compares it with only lowering the threshold. It is a measurement for the pilot plan: the shipped model, its settings and its frozen results are not changed.

**Pre-registration.** [PREREG.md](PREREG.md) was registered on 2026-12-09 at 00:39 +08:00 (2026-12-08T16:39:43Z), before any model was run for this study. [PREREG.sha256.txt](PREREG.sha256.txt) is the registration record. The copy here differs from the registered file only in the workspace path (`<TB_HOME>`); [COPY_MANIFEST.json](COPY_MANIFEST.json) gives both hashes, and the registered one is `542600c33f7e…`. Every arm is reported, including the control.

**Site and split.** LOCO subset 3 is one recording day at one warehouse: photos from three fixed cameras and handheld cameras, not continuous CCTV. [meta/split.json](meta/split.json) cuts all cameras on one clock: side A is the first 32 minutes (355 images, 89 forklifts), minutes 32 to 34 are dropped, and the held-out side H is everything after (435 images, 86 forklifts, the later 44 minutes). Kinect frames are left out because their clock cannot be aligned. H is never used for training, threshold choice or any other decision. H is later footage of the same cameras, so this measures adaptation to a known site, not to a new site.

## Arms

| Arm | What | Records | Fact |
|---|---|---|---|
| A | v5 unchanged, thresholds 0.40 down to 0.05, on all 873 images (the `v5.loco` set). Stop rule: the 0.40 row must reproduce `v5.loco`; it does | `out/armA/loco_all_conf<t>.json` | `recall_up.threshold_only` |
| v5 on H | v5 unchanged on the 435 held-out images: the baseline of every B arm | `out/v5/` | (in each B fact) |
| B-100 (headline, fixed in advance) | v5 fine-tuned on 100 labelled frames drawn at random from side A, seeds 1 to 3 | `out/B100_s<seed>/`, `runs/B100_s<seed>/` | `recall_up.n100` |
| B-50, B-200 | the same with 50 or 200 frames; draws are nested (50 within 100 within 200 for a seed) | `out/B50_s*/`, `out/B200_s*/` | `recall_up.n50_n200` |
| B-0 (control) | the same schedule with no site frames, one seed: separates "site frames" from "more training" | `out/B0_s1/` | `recall_up.control` |

Labels are LOCO's own human boxes for forklifts only; no model made any label. LOCO has no person class, so persons in the labelled frames count as background in training. The person boxes at 0.40 on H, the costs and the 0.80 pilot target are in `recall_up.costs`.

Fine-tuning (PREREG §6): v5 checkpoint, 600 iterations, batches of 4 labelled site frames and 4 frames of v5's own training mix, learning rate 2.5e-4 with warm-up and cosine decay, final EMA weights, ONNX opset 11. Every model was scored through the same app decoder and the same scorer as `v5.loco`, on the host CPU.

Pre-registered rules (PREREG §8): R1, mean recall gain on H at 0.40 of at least 0.10, every seed above v5 and mean precision of at least 0.70; R2, mean AP50 gain of at least 0.05; R3, per model, keremberke and Mendeley CCTV forklift and person AP50 within 0.05 of v5 and the false-forklift rate on pallet trucks and stillages within 0.03 of v5. R1, R2 and R3 passed for N = 50, 100 and 200; R3 passed for all 10 trained models; the control failed R1 and R2, as it should.

## Files

| Path | What |
|---|---|
| `out/tables.md` | The final tables: every model, the seed means per N, the full threshold sweep on H, block-bootstrap intervals and the other checks |
| `out/summary.json` | The same numbers as JSON; `scripts/build_facts.py` recomputes the means and the rules from the per-model records and checks them against it |
| `out/<model>/loco_split_results.json` | H and calibration sweeps, the chosen threshold, H at 0.40 and at the chosen threshold, the v5 reference and the paired 2-minute block bootstrap |
| `out/<model>/kb_test_results.json`, `mendeley_clean29_results.json` | The R3 checks on keremberke (42 images) and the 29 clean Mendeley CCTV test clips (258 frames) |
| `out/<model>/*_dets.jsonl` | Every detection at confidence 0.05 or more, keyed by image, for re-scoring |
| `out/armA/` | Arm A sweep on all 873 images |
| `runs/<model>/` | Training settings with the drawn frame keys (`training_config.json`), wall time and seconds per iteration (`training_finished.json`), ONNX export and parity check (`export.json`) |
| `meta/split.json` | The split rule, the keys of side A and H, the per-seed draws and each image's minute on the shared clock |
| `code/` | `split.py` (the split), `score_split.py` (H and calibration scoring, threshold rule, bootstrap), `tables.py` (the tables and `summary.json`), `prep_site.py`, `train_adapt.py`, `export_onnx.py` |

`score_split.py` imports the v5 scorer `score_images.py` unchanged; with the LOCO annotation file and the detector-v5 study code in place (the scripts read the `TB_HOME` environment variable), `python -I code/score_split.py --dets out/<model>/loco_test_dets.jsonl --name <model> --n <N> --seed <seed> --out <file>` re-scores a model and `python -I code/tables.py` rebuilds the tables from `out/`. Site images, the prepared training frames, checkpoints, ONNX models, training logs, the shell launchers and the LOCO, keremberke and Mendeley datasets were not copied. [COPY_MANIFEST.json](COPY_MANIFEST.json) lists every copied file with its hash and what was changed.

## Limitations (PREREG §9)

- One site and one day; the frames are photos, not CCTV.
- H is later footage of the same cameras: adaptation to a known site.
- H has 86 forklifts in 21 two-minute blocks, so the intervals are wide.
- Persons in the labelled frames are unlabelled; LOCO cannot measure the effect on persons at this site.
- One short CPU recipe, with no tuning.
- No arm's seed mean reaches 0.80 recall on H at any threshold.
