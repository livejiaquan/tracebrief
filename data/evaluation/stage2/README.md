# Stage II evidence

The records below back the measurements in [FACTS.md](../../../docs/FACTS.md). A `*` denotes a group of fact IDs. The records use relative paths for the device workspace. Set the paths for your own checkout and inputs when reproducing a run.

| Record folder | What was measured | Hardware | FACTS IDs |
|---|---|---|---|
| [capacity](capacity/) | Overnight scan throughput with parallel decoding, different keyframe intervals and a before-and-after throughput fix | Zenbook 14X with UGen300 over 3 A USB-C | `capacity.*` |
| [concurrency](concurrency/) | Detector, visual check and voice models sharing one device under simultaneous load | Zenbook 14X with UGen300 over 3 A USB-C | `conc.*` |
| [demo-nights](demo-nights/) | Back-to-back synthetic overnight runs and verification of the exported records | Zenbook 14X with UGen300 over 3 A USB-C | `demo.*` |
| [detector-v4](detector-v4/) | Preregistered synthetic and real-image accuracy, plus ONNX latency | Host CPU | `v4.*` |
| [detector-v5](detector-v5/) | Preregistered detector gates against v4-S and the real-CCTV test on new clips of known cameras | Host CPU, ONNX | `v5.*` |
| [device](device/) | Detector performance and accuracy, visual check, drafting and overnight runs at two USB supply levels | UGen300 on Core i7-10700 at 0.9 A and Zenbook 14X at 3 A | `device.*`, `device3a.*` |
| [eval-events](eval-events/) | Strict and lenient matching of events on held-out synthetic recordings | Host CPU | `events.*` |
| [frame-timing](frame-timing/) | Frame-exact crop and evidence checks against the published Stage I records | Host CPU | `frame.*` |
| [ground-distance](ground-distance/) | Experimental floor-plane distance estimates on synthetic scenes | Host CPU | `ground.*` |
| [host-load](host-load/) | CPU utilization and wall time for synthetic overnight scans on both backends | Core i7-10700 and UGen300 at 0.9 A | `hostload.*` |
| [host-load-3a](host-load-3a/) | Repeat of the synthetic host-load benchmark on a single laptop | Zenbook 14X CPU and UGen300 at 3 A | `hostload3a.*` |
| [intel-igpu](intel-igpu/) | Detector and visual-check performance and agreement across backends | Zenbook 14X Core i7-1260P, Iris Xe and UGen300 | `intel.*` |
| [power-rapl](power-rapl/) | Host CPU package energy per sample recording with each backend | Zenbook UX5400ZF CPU package via Intel RAPL, excluding UGen300 draw | `power.*` |
| [meva-new-site](meva-new-site/) | False forklift boxes and close-call candidates at 12 unseen non-warehouse cameras with no forklifts; visual check on every v5 candidate; the same clips end to end through the overnight scan on the UGen300 | Host CPU; UGen300 on the Zenbook 14X; MEVA (CC BY 4.0) | `meva.false_rate`, `meva.visual_check`, `meva.device_rate`, `meva.device_split`, `meva.device_check` |
| [real-footage](real-footage/) | Factory CCTV scan counts with and without ignore zones and remembered objects | Zenbook 14X with UGen300 over 3 A USB-C | `real.*` |
| [recall-up](recall-up/) | Forklift recall at the held-out real site (LOCO) when only the threshold is lowered, and after fine-tuning v5 on 50, 100 or 200 labelled frames from the site's first 32 minutes, scored on its later footage, under a protocol written before any model was run; a control without site frames | Host CPU, ONNX | `recall_up.*` |
| [remedy-1208](remedy-1208/) | The two missed Stage I device targets measured again under a protocol written before the runs: detector frames during visual checks with scheduler priority, shorter visual-check calls between detector batches, the 14-camera sizing on the MEVA clips, a smoke night, the stopped first 12-hour soak attempt and the completed 12-hour rerun, each soak with an offline check | Zenbook 14X with UGen300 over 3 A USB-C | `remedy.*` |
| [soak-3a](soak-3a/) | Detector-only continuous load, throughput and chip temperature | Zenbook 14X with UGen300 over 3 A USB-C | `soak.*` |
| [voice-accuracy](voice-accuracy/) | English and Chinese transcription errors on clean and noisy synthetic speech | Zenbook 14X with Whisper-Small on UGen300 | `voice.*` |
| [workflow-soak](workflow-soak/) | First full-workflow soak on the synthetic demo site | Zenbook 14X with UGen300 over 3 A USB-C | `workflow.*`, `workflow2.combined`, `workflow2.fingerprints` |
| [workflow-soak-1202](workflow-soak-1202/) | Second full-workflow soak and aggregate result for both runs | Zenbook 14X with UGen300 over 3 A USB-C | `workflow2.*` |

## Device benchmark records

| Record folder | What was measured | Hardware | FACTS IDs |
|---|---|---|---|
| [device/bench](device/bench/) | Detector and visual-model speed, including simultaneous runs | UGen300 at 0.9 A | `device.detector_fps_b1`, `device.detector_fps_b8`, `device.vlm_load_s`, `device.vlm_speed`, `device.same_process_fps` |
| [device/clip](device/clip/) | Single-clip runtime and device phases | UGen300 at 0.9 A | `device.clip_phases`, `device.clip_switches`, `device.poll_wait_s` |
| [device/draft-llm](device/draft-llm/) | Separate draft model acceptance, timing and swap back to the visual model | UGen300 at 0.9 A | `device.llm_*`, `device.night_rerun_phases` |
| [device/hef-o2s](device/hef-o2s/) | Quantization acceptance and HEF-to-ONNX detection agreement | Host calibration and UGen300 at 0.9 A | `device.pair_*`, `device.snr_min` |
| [device/look-agreement](device/look-agreement/) | Visual verdict agreement, crop latency and draft acceptance | Host CPU and UGen300 at 0.9 A | `device.look_*`, `device.draft_accepted` |
| [device/look-fast](device/look-fast/) | Verdict-first visual check and deferred descriptions | UGen300 at 0.9 A | `device.fast_*`, `device.describe_seconds` |
| [device/look-fast-bench-3a](device/look-fast-bench-3a/) | Verdict-first benchmark at 3 A and comparison baseline for the iGPU run | Zenbook 14X with UGen300 | `device3a.fast_bench`, `intel.vlm_agreement` |
| [device/night](device/night/) | Baseline synthetic night, per-phase times and drafts | UGen300 at 0.9 A | `device.night`, `device.night_phases`, `device.night_drafts` |
| [device/o2s-max](device/o2s-max/) | Optimized detector throughput, overnight comparison and held-out real-image HEF accuracy | Zenbook 14X with UGen300 at 3 A and host ONNX | `device3a.max_*`, `device3a.loco_*`, `device3a.kb_ap50` |
| [device/v5-o2s-max](device/v5-o2s-max/) | Shipped detector v5 HEF against v5 ONNX on LOCO, keremberke and factory CCTV test frames; batch and parser agreement; the build settings and calibration and acceptance frame lists (`build-inputs.json`); a USB drop after the session closed | Zenbook 14X with UGen300 at 3 A | `device5.real_ap`, `device5.agreement` |
| [device/zenbook-3a](device/zenbook-3a/) | 3 A port retest of detector speed, visual checks and overnight timing | Zenbook 14X with UGen300 | `device3a.detector_fps`, `device3a.vlm_speed`, `device3a.fast_same_verdict`, `device3a.fast_seconds`, `device3a.night_phases` |
