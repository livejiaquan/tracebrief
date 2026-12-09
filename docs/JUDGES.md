# For judges

TraceBrief scans a warehouse's overnight CCTV recordings on one ASUS UGen300 (Hailo-10H) plugged into a Windows PC and lists possible forklift–person close calls for a supervisor to review in the morning. Each candidate links to its source frames, a visual check and an editable draft brief, and an exported review carries a hash chain that anyone can verify.

## Check it without hardware (about 5 minutes)

You need the checkout (or the source ZIP) and Python 3.10 or newer. Run these from the repository root; on Windows use `py -3` in place of `python`.

**1. Verify an exported record.** The verifier uses only the standard library.

```bash
python scripts/verify_record.py tests/fixtures/record-scan-chain-v1.json
```

Expected: `Record abcdefabcdefabcd: verified. 1 chain entries, 1 candidates, head e0f7f1a9ce0f…` and exit code 0.

**2. Tamper with it on purpose.** A wrong head hash, as if the chain had been rebuilt after the form was signed:

```bash
python scripts/verify_record.py tests/fixtures/record-scan-chain-v1.json --head 0000000000000000000000000000000000000000000000000000000000000000
```

Expected: `NOT verified. First broken link at entry 0: The chain's head (e0f7f1a9ce0f...) is not the expected head (000000000000...)` and exit code 1. An edited copy fails too:

```bash
python -c "import json; r = json.load(open('tests/fixtures/record-scan-chain-v1.json', encoding='utf-8')); r['events'][0]['start'] += 1; json.dump(r, open('tampered.json', 'w', encoding='utf-8'))"
python scripts/verify_record.py tampered.json
```

Expected: `NOT verified. First broken link at entry 0: Candidate event-001 differs from its last recorded state, entry 0: it was edited outside the review workspace.` Delete `tampered.json` afterwards.

What the check covers: every candidate's content, the record's header, the chain entries and the review status are hashed or follow from hashed values. The evidence-link summaries and the Chinese-draft state that an export adds are not hashed; the verifier recomputes them from the hashed content and fails on a difference, and it fails on a top-level field TraceBrief does not write. Two things it cannot see without more: the `drafts_pending` flag (true or false) is not covered, and a whole record put back to an earlier state, or rebuilt with a new chain, verifies on its own and fails only against a head hash kept elsewhere (`--head`).

**3. Recompute the headline numbers from the raw records.** `scripts/build_facts.py` recomputes every number in [FACTS.md](FACTS.md) from the files in `data/evaluation/` and `config/`, cross-checks the records against each other, and checks every number marked `<!-- fact: … -->` in the README and in `docs/`, this page included. It needs pytest only to count the tests.

```bash
python -m pip install pytest
python scripts/build_facts.py --check
```

Expected: `Checked … marked numbers in README.md and docs/.` and exit code 0. A changed record, a stale FACTS.md or a mistyped number fails with the file and line. To print a few facts with the files they come from:

```bash
python -c "import sys; sys.path.insert(0, 'scripts'); import build_facts as b; f = b.collect(tests=0).facts(); [print(k, '|', f[k].text, '|', f[k].source, end='\n\n') for k in ('device5.real_ap', 'meva.device_rate', 'workflow2.combined', 'remedy.capacity')]"
```

Optional, about 3 minutes more: the full test suite runs without a UGen300 (`python -m pip install pytest numpy opencv-python-headless pillow onnx`, then `python -m pytest -q -p no:cacheprovider`); tests that need the device skip themselves.

## Where the headline numbers come from

All paths are under `data/evaluation/stage2/`. FACTS.md gives the full conditions of each fact.

| Claim | Value | Fact | Record |
|---|---|---|---|
| Detector v5 keeps its accuracy on the chip (forklift AP50, UGen300 vs CPU ONNX; LOCO, keremberke, factory CCTV) | <!-- fact: device5.real_ap -->0.353 vs 0.362, 0.845 vs 0.860, 0.688 vs 0.682 | `device5.real_ap` | `device/v5-o2s-max/loco_test_results.json`, `kb_test_results.json`, `mendeley_clean29_device_vs_onnx.json` |
| Detector speed on the chip, one frame and batches of eight | <!-- fact: device5.path_fps -->101.3 and 396.5 FPS | `device5.path_fps` | `device/v5-o2s-max/device_detect.out` |
| HEF against ONNX on the Stage I pair check (precision, recall on the chip) | <!-- fact: device5.pair_check -->0.946 and 0.898 | `device5.pair_check` | `device/v5-o2s-max/pair-check/hef_scores.json`, `onnx_scores.json` |
| Factory CCTV (CPU ONNX): criteria passed, forklift AP50 v5 vs v4-S | <!-- fact: v5.mendeley_test -->5 of 5, 0.682 vs 0.001 | `v5.mendeley_test` | `detector-v5/mendeley-test/results_clean29.json` |
| One camera-hour from 12 unseen cameras, launch to checked list | <!-- fact: meva.device_rate -->17.5 camera-hours per hour (206 s) | `meva.device_rate` | `meva-new-site/device/device_result.json`, `device_jobs.json` |
| The same clips, three fresh replays; 14 cameras × 12 h | <!-- fact: remedy.capacity -->17.62 camera-hours per hour on 12 cameras (replays of 195.7, 208.5 and 208.8 s), so 168 camera-hours (14 cameras × 12 h) take 9.53 h | `remedy.capacity` | `remedy-1208/device/collected/cap02/result.json`, `meva-*/night-summary.json` |
| Host CPU time on one laptop, CPU path vs UGen300 | <!-- fact: hostload3a.detection -->11812 s and 45915 CPU-seconds vs 3412 s and 4477 CPU-seconds (10.3× fewer CPU-seconds) | `hostload3a.detection` | `host-load-3a/runs/cpu-g1-16/analysis.json`, `hailo-g1-16/analysis.json` |
| Host CPU package energy per recording, CPU path vs UGen300 | <!-- fact: power.ratio -->5.8× | `power.ratio` | `power-rapl/cpu-jobs-jobs.json`, `hailo-jobs-jobs.json` |
| Full-workflow nights on one synthetic demo site | <!-- fact: workflow2.combined -->193 nights, 191 passed, 2 failed | `workflow2.combined` | `workflow-soak/nights.ndjson`, `workflow-soak-1202/nights.ndjson` |
| Detector-only soak | <!-- fact: soak.rounds -->72 of 72 rounds, 10.8 h; peak chip temperature <!-- fact: soak.temperature -->78.9 °C | `soak.rounds`, `soak.temperature` | `soak-3a/rounds/*.json`, `temps.txt` |
| Stage I target of 40 FPS for the detector during a visual check | <!-- fact: remedy.overlap_fps -->7.26–7.28 FPS (missed) | `remedy.overlap_fps` | `remedy-1208/device/collected/quick01/scheduler/arm-1.json` to `arm-4.json` |
| Short visual checks between detector batches | <!-- fact: remedy.short_calls -->78.0–78.1 FPS effective, longest pause 2.1 s | `remedy.short_calls` | `remedy-1208/device/collected/quick01/short-calls/arm-*.json` |
| First 12-hour soak attempt | <!-- fact: remedy.soak01_partial -->30 of 30 nights passed in 2.74 h, then the test harness stopped on its own error | `remedy.soak01_partial` | `remedy-1208/device/collected/soak01-partial/events.ndjson` |
| Network connections held by Python or FFmpeg during that soak | <!-- fact: remedy.offline_soak01 -->0 in 2115 samples | `remedy.offline_soak01` | `remedy-1208/device/collected/netwatch-soak01/samples.ndjson` |
| 12-hour full-workflow soak, rerun | <!-- fact: remedy.soak02 -->132 of 133 nights passed on the first attempt and 133 of 133 after at most one retry, over 12.09 h; the pre-registered raw gate was missed (one model-load failure on the USB link, no job started) and the retry-policy gate passed. The test controller made that retry, in a fresh process. TraceBrief's own launcher now does the same (one fresh server start 8 s after a failed start); that launcher path is unit-tested and has not yet met a failed load on the device | `remedy.soak02` | `remedy-1208/soak02/events.ndjson`, `result.json` |
| Network connections held by Python or FFmpeg during the rerun | <!-- fact: remedy.offline_soak02 -->0 in 8348 samples | `remedy.offline_soak02` | `remedy-1208/soak02/netwatch/samples.ndjson` |
| False candidates at new sites (detector on the chip; on-chip check flagged) | <!-- fact: meva.device_check -->3, 0 flagged | `meva.device_check` | `meva-new-site/device/device_jobs.json` |

The 12-08 runs follow a protocol written before them: [remedy-1208/README.md](../data/evaluation/stage2/remedy-1208/README.md). Every Stage II record folder is listed in the [evidence index](../data/evaluation/stage2/README.md).

## What needs the UGen300

- Running TraceBrief on the device: the HailoRT 5.3.2 driver and wheel, the Qwen2-VL-2B HEF, and a detector HEF built with Hailo's separately licensed Dataflow Compiler on Linux and pinned in a local copy of the manifest ([quick start](../README.md#windows--ugen300-quick-start)).
- The HEF-to-ONNX pair check (`scripts/hailo/compare_hef_onnx.py`), the tests marked `ugen300`, and the experiment scripts in `data/evaluation/stage2/*/` that drove the device.

Everything above, the CPU setup and the rest of the test suite run without it.

## Known limits

The detector finds about a third of forklifts at an unseen real warehouse, new sites raise false candidates that the on-chip check did not flag, the long soaks repeat one synthetic demo site, the 40 FPS concurrency target was missed, and there has been no customer pilot. Details: [README limits](../README.md#limits).
