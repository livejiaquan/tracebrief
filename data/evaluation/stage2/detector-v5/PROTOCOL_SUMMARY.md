# Detector v5 evaluation protocol

[PREREG.json](PREREG.json) records the protocol, input and code hashes fixed before training and v5 test inference. The full `PROTOCOL.md` is kept privately. Its SHA-256 is recorded under `inputs_sha256` in the preregistration.

## Data splits

v5 fine-tuned v4-S on the original training pools plus factory CCTV from the Mendeley *Video Dataset for Safe and Unsafe Behaviours* (doi:10.17632/xjmtb22pff.1). The original pools kept their v4 split. SDG used 34 training and 8 validation runs, SmartSpaces used buildings A and B for training and D for selection, LOCO used subsets 1, 2, 4 and 5 with three validation sessions reserved, and keremberke used its published train and validation splits. The held-out sets were the SDG Stage I frames and 33 event runs, LOCO subset 3, and the keremberke test split.

The [clip-role map](meta/mendeley_roles.json) assigns 481 official training clips to training (1,203 sampled frames) and 85 to validation (209 sampled frames). Those frames used pseudo-labels. From the official test split, 32 clips (285 frames at 1 FPS) were selected before training. The remaining 93 test clips were unused. All three camera views appear in both splits. The CCTV result measures performance on new clips of known cameras at one factory.

Three test clips were byte-identical to training clips and were excluded from the primary score. `0_te11.mp4` matched `1_tr89.mp4`, `4_te7.mp4` matched `0_tr138.mp4`, and `4_te4.mp4` matched both `0_tr123.mp4` and `1_tr55.mp4`. The [primary result](mendeley-test/results_clean29.json) uses 29 clips and 258 frames. The [all-clips result](mendeley-test/results_all32.json) retains the duplicates. Some validation clips also duplicated training clips. The study checked byte-identical files and did not check for re-encodes or overlapping segments.

## Preregistered gates

| Gate | Pass condition |
|---|---|
| N1a | SDG Stage I pair precision ≥ 0.934 and recall ≥ 0.868. |
| N1b | At least 25 of 33 SDG events matched under the strict rule. |
| N2a | LOCO subset 3 forklift AP50 ≥ 0.287, recall ≥ 0.290 and precision ≥ 0.50 at the frozen confidence. |
| N2b | keremberke test forklift AP50 ≥ 0.844, person AP50 ≥ 0.461 and pair recall ≥ 0.60. |
| N3 | LOCO subset 3 false-forklift rate ≤ 0.03 on pallet trucks and ≤ 0.03 on stillages. |
| Export | ONNX opset 11, `1×3×416×416` input and `1×3549×7` output, numerical parity at 1e-3, and a passing Hailo end-node check. |

## CCTV criteria

Scores use greedy matching at IoU 0.5 and ignore boxes marked difficult for more than 50% occlusion. The frozen confidence thresholds are 0.25 for v4-S and 0.40 for v5.

| Criterion | v5 pass condition against v4-S |
|---|---|
| MT1 | Forklift AP50 improves by at least 0.10. |
| MT2 | Forklift recall improves by at least 0.10 and precision is at least 0.50. |
| MT3 | Person AP50 falls by no more than 0.02. |
| MT4 | Fixed false forklift detections per minute are at most half the v4-S rate (at most 0.5/min if v4-S has none). An unmatched box is fixed if it recurs at IoU ≥ 0.5 in at least half the other scored frames of a clip with three or more scored frames. |
| MT5 | v5 detects at least as many person-and-forklift clips as v4-S minus one. A detection requires a matched person and forklift in one scored frame within a marked interval, with a 0.5 s tolerance. The whole clip is used if no interval is specified. |

The decision rule requires N1a–N3 and export for provisional non-inferiority, then all five MT criteria on the primary score to recommend replacing v4-S. The rule keeps v4-S if any required gate fails or if CCTV scoring is incomplete. v5 passed all five CCTV criteria and failed N1a. The project selected v5 as the Fast search default outside the registered rule.

## Test labels

Vision-language model A, vision-language model O and an object detector labelled the test frames independently. An adjudicator model resolved disagreements before the tested detectors' outputs were scored. The project owner checked 35 frames, including 25 selected for difficulty and 10 drawn at random from the remaining eligible frames. The random audit found 0 scoring-relevant changes. The [label report](mendeley-test/label_report.json) records the review and audit counts.
