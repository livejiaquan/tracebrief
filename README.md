# TraceBrief

TraceBrief scans a warehouse's CCTV recordings overnight on one ASUS UGen300 (Hailo-10H) plugged into a Windows PC, finds possible forklift–person close calls, and gives the supervisor a morning list to review, with a draft brief linked to the frames that support it.

**Start here:** [For judges: a 5-minute check without hardware](docs/JUDGES.md) · [Architecture](#what-runs-where) · [Models](#models) · [UGen300 measurements](docs/HARDWARE_PLAN.md) · [Facts and their source records](docs/FACTS.md) · [Stage II evidence](data/evaluation/stage2/README.md) · [Limits](#limits)

## Key results

UGen300 numbers were measured on one device plugged into a Windows 11 laptop over USB.

- The shipped detector (v5) keeps its accuracy on the chip: <!-- fact: device5.real_ap -->0.353 vs 0.362 forklift AP50 for the same model as ONNX on the CPU at a held-out real site (LOCO), 0.845 vs 0.860 on keremberke and 0.688 vs 0.682 on the factory CCTV test.
- On real factory CCTV, v5 as ONNX on the CPU passed <!-- fact: v5.mendeley_test -->5 of 5 registered criteria, with forklift AP50 of 0.682 vs 0.001 for v4-S, on <!-- fact: v5.cctv_scope -->29 deduplicated clips of cameras seen in training.
- One camera-hour of unseen public CCTV from 12 cameras with no forklifts (school, bus station, hospital) went from launch to a finished morning list at <!-- fact: meva.device_rate -->17.5 camera-hours per hour (206 s) on the UGen300. Decoding, not the chip, set the pace. [The false candidates on that list](#limits)
- The detector path runs at <!-- fact: device3a.max_path_fps -->115.4 FPS with single frames and 392.7 FPS in batches of eight (benchmarked on the v4 build with pre-letterboxed frames, host NMS included). The shipped v5 build ran at <!-- fact: device5.path_fps -->101.3 and 396.5 FPS during its accuracy runs.
- Analysing one short sample recording on the CPU alone used <!-- fact: power.ratio -->5.8× as much host CPU package energy as with the UGen300. The figure excludes the UGen300's own draw.
- Across <!-- fact: workflow2.combined -->193 synthetic nights of the full workflow on one repeated demo site, 191 passed and 2 failed at startup, when HailoRT could not create the visual-check model. [Details](#benchmark-details)

[Facts and measurement conditions](docs/FACTS.md) · [Stage II evidence index](data/evaluation/stage2/README.md)

## What you see in 30 seconds

- Open a bundled clip from a public synthetic warehouse dataset (S9), or open **Overnight** to see candidates from a batch of camera exports.
- Select a candidate. Jump from an observation to the source frame, see the detector boxes and read the visual check.
- Edit the draft, dictate a voice note, dismiss a false candidate or mark it reviewed. Export the review as HTML, JSON or a printable form and verify the record chain.

![Overnight list after a demo night on the UGen300: candidates from every camera, their visual checks, and a scan status naming the device](docs/images/overnight-ugen300.png)

*The morning list after a demo night of bundled synthetic recordings, scanned, checked and drafted on the UGen300 (2026-12-04). The header shows **UGEN300 DEVICE** and the scan status names the device, its firmware and the HailoRT release.* [A candidate from that night opened for review on the UGen300](docs/images/review-ugen300.png) · [A saved review on the CPU path](docs/images/review-workspace.png)

## What runs where

| ASUS UGen300 (Hailo-10H) | Windows host |
|---|---|
| YOLOX-s runs person and forklift inference. Qwen2-VL checks candidate crops and drafts the brief. Optional Whisper-Small transcribes voice notes. | FFmpeg decodes the video. The host prepares frames, runs non-maximum suppression, groups detections, checks draft claims, stores evidence and serves the review and export UI. |

```mermaid
flowchart LR
    rec["CCTV recordings<br/>NVR export folder"]
    subgraph host["Windows host: Intel CPU and integrated GPU"]
        dec["Decode and sample frames<br/>FFmpeg, software or d3d11va"]
        post["NMS, candidate close calls,<br/>evidence frames"]
        chk["Source checks on each draft<br/>labeled template as fallback"]
        ui["Overnight list and review workspace<br/>edit, dismiss, mark reviewed"]
        exp["Export: HTML, JSON, printable form<br/>verifiable record chain"]
    end
    subgraph dev["ASUS UGen300: Hailo-10H over USB, one model at a time"]
        det["Phase 1: detect<br/>YOLOX-s detector v5, batches of 8"]
        look["Phase 2: visual check<br/>Qwen2-VL-2B on candidate crops"]
        draft["Phase 3: draft<br/>Qwen2-VL-2B, text only"]
        asr["On demand: voice notes<br/>Whisper-Small"]
    end
    rec --> dec --> det --> post --> look --> draft --> chk --> ui --> exp
    ui -.-> asr -.-> ui
```

One process owns the USB device. TraceBrief schedules batched detection first, then visual checks, then drafts. An overnight site can defer drafts until a reviewer opens a candidate. Voice transcription takes a turn on the same device. Drafts that fail the source checks fall back to a labeled template. [Scheduling and device measurements](docs/HARDWARE_PLAN.md)

The host keeps decoding. H.264 with keyframes no more than one sampling interval apart is decoded keyframes-only in software; other recordings go to the system's hardware decoder (d3d11va on Windows, the Intel integrated GPU on the laptop we measured) when a test decode succeeds. On one laptop, detecting 16 camera-hours of synthetic recordings took <!-- fact: hostload3a.detection -->11812 s and 45915 host CPU-seconds on the CPU path (software decoding), against 3412 s and 4477 CPU-seconds with the UGen300 (detector v4, d3d11va decoding): 10.3 times fewer host CPU-seconds. [The laptop's CPU and Iris Xe measured against the UGen300](data/evaluation/stage2/intel-igpu/README.md)

## Models

| Model | Job | Runs on | Format and source | Input and output |
|---|---|---|---|---|
| Detector v5: YOLOX-s with two classes, person and forklift | Fast search on every sampled frame | UGen300 as a HEF; host CPU as ONNX on the CPU path | Fine-tuned by us, starting from the official YOLOX-s COCO checkpoint. ONNX in [`weights/`](weights/README.md). The HEF is quantized and compiled with Hailo Dataflow Compiler 5.3.0 by [`scripts/hailo/compile_yolox_hef.py`](scripts/hailo/compile_yolox_hef.py), which requires at least 10 dB on every output head against full precision before it compiles. [Build record](data/evaluation/stage2/device/v5-o2s-max/build-inputs.json) | ONNX: `images` 1×3×416×416 in, raw predictions (`raw_predictions` 1×3549×7) out; TraceBrief runs NMS and box mapping. HEF: 416×416×3 UINT8 in; HailoRT's NMS post-process, run on the host, returns boxes per class at the score and IoU thresholds TraceBrief sets, and TraceBrief maps them to the source frame |
| Qwen2-VL-2B-Instruct | Visual check of each candidate crop, then the draft in text-only mode | UGen300 | Hailo's precompiled HEF for HailoRT 5.3.0, downloaded separately | Candidate crop and a fixed prompt in; a short verdict out, and a description for candidates that are drafted or opened |
| Whisper-Small | Voice notes, on demand | UGen300 | Hailo's precompiled HEF for HailoRT 5.3.0, downloaded separately | 16 kHz mono audio in; a transcript the reviewer corrects before saving |
| Grounding DINO tiny | Broader search in the CPU setup | Host CPU | Separate download ([`scripts/vision_download.py`](scripts/vision_download.py)) | Frame and text prompt in, boxes out |

The device path runs HailoRT 5.3.2 on Windows 11 with Python 3.10. [`config/hailo-manifest.json`](config/hailo-manifest.json) pins the downloadable Qwen2-VL-2B and Whisper HEFs by SHA-256. Its detector entries have no pin until you add the hash of your own build ([quick start](#windows--ugen300-quick-start)). TraceBrief checks every pin before loading and refuses a HEF without one. The CPU setup runs GGUF builds of Qwen2-VL-2B and Qwen2.5-1.5B on the host instead. Detector training data, model licenses and attributions: [weights](weights/README.md) · [third-party notices](docs/THIRD_PARTY_NOTICES.md).

## Windows + UGen300 quick start

The repo ships ONNX weights. Obtain the UGen300 HEFs separately. Compile the detector HEF on Linux with Hailo's separately licensed Dataflow Compiler and pin the accepted build's SHA-256 in your local copy of [`config/hailo-manifest.json`](config/hailo-manifest.json). [Detector HEF recipe](docs/HARDWARE_PLAN.md#detector-onnx-to-hef) · [CPU setup without HEFs](#cpu-setup-on-linux-or-wsl)

Install Python 3.10 x64 and FFmpeg with FFprobe on PATH. From [ASUS UGen300 USB driver and tools](https://www.asus.com/motherboards-components/ai-accelerator/ugen/ugen300-usb-8g/helpdesk_download?model2Name=UGen300-USB-8G), install the USB driver and `HailoRT_5.3.2_windows_installer.msi`; the installer puts the HailoRT Python wheel used below in `C:\Program Files\HailoRT\python`. Use a direct USB-C port that can supply 3 A. Run the following from the checkout in PowerShell; the Qwen2-VL-2B HEF is a 3.26 GB download. [Windows installation checks](docs/INSTALLATION_CHECKS.md)

```powershell
git clone https://github.com/livejiaquan/tracebrief.git
cd tracebrief
py -3.10 -m venv .venv-hailo
$py = (Resolve-Path .venv-hailo\Scripts\python.exe).Path
$wheel = "$env:ProgramFiles\HailoRT\python\hailort-5.3.2-cp310-cp310-win_amd64.whl"
& $py -m pip install $wheel -r scripts\device_requirements.txt

New-Item -ItemType Directory -Force models\hailo | Out-Null
curl.exe -fL -o models\hailo\Qwen2-VL-2B-Instruct.hef https://dev-public.hailo.ai/v5.3.0/blob/Qwen2-VL-2B-Instruct.hef
# Optional, for voice notes
curl.exe -fL -o models\hailo\Whisper-Small.hef https://dev-public.hailo.ai/v5.3.0/blob/Whisper-Small.hef
```

**Build the detector HEF locally.** On an x86 Linux host with Hailo Dataflow Compiler 5.3.0, stage the 1,024 calibration and 80 acceptance frames listed in the [v5 build record](data/evaluation/stage2/device/v5-o2s-max/build-inputs.json) as the [HEF recipe](docs/HARDWARE_PLAN.md#rebuild-detector-v5) describes. The command uses the included v5 ONNX with the settings of the measured build and checks the quantized output before compiling. The source checkout carries the ONNX, the build script and the frame list. Obtain the source images through the dataset sources in the HEF recipe.

```bash
python scripts/hailo/compile_yolox_hef.py --calibration-dir /path/to/calibration --eval-dir /path/to/acceptance --eval-count 80 --compiler-optimization-level max
```

Copy `build/hailo/yolox_s_warehouse_v5.hef` from the build host to `models\hailo\yolox_s_warehouse_v5.hef` on Windows. The [manifest template](config/hailo-manifest.json) pins the downloadable HEFs and records the source ONNX hash. Pin your HEF in a local copy of the manifest as below. A local build can have a different hash and throughput from the benchmark build, so run the [HEF–ONNX pair check](docs/HARDWARE_PLAN.md#check-the-hef-against-the-onnx-model) once before relying on it. TraceBrief checks the pins before loading and reports device errors in the workspace.

```powershell
$manifest = Get-Content config\hailo-manifest.json -Raw | ConvertFrom-Json
$manifest.models.detector.sha256 = (Get-FileHash models\hailo\yolox_s_warehouse_v5.hef -Algorithm SHA256).Hash.ToLowerInvariant()
$manifest | ConvertTo-Json -Depth 8 | Set-Content hailo-manifest.local.json -Encoding ASCII
$env:TRACEBRIEF_BACKEND = "hailo"
$env:TRACEBRIEF_HAILO_MANIFEST = (Resolve-Path hailo-manifest.local.json).Path
powershell -ExecutionPolicy Bypass -File scripts\run-tracebrief.ps1 --python $py
```

The launcher first runs `scripts\check_setup.py` (HailoRT release, host packages, every HEF against its pin) and stops if a check fails. It prints `UGen300 backend ready` once the models are loaded, and the page header shows **UGEN300 DEVICE**. If the models fail to load, the launcher stops that server and starts a fresh one once, 8 s later (`--start-attempts`, default 2). Open [the workspace](http://127.0.0.1:8765), select **Warehouse interaction 01**, then choose **Review recording**. For the overnight example, stop the single-clip server, generate a sample site and restart with that site's config.

```powershell
& $py scripts\make_demo_site.py --drafts overnight
$env:TRACEBRIEF_SITE = (Resolve-Path .runtime\demo-site\site.json).Path
powershell -ExecutionPolicy Bypass -File scripts\run-tracebrief.ps1 --python $py
```

Open **Overnight**. The demo site uses the bundled clips. For your own recordings, copy the generated site config and set its watch folder, camera IDs, time zone and scan window. The server is intended for loopback use. [Site and scan options](docs/FAQ.md)

**Stop or recover.** Press Ctrl+C in the launcher console and wait for the server to exit before you restart it. Ctrl+C takes the guarded exit, which writes the records without releasing the device; ending the process from Task Manager or with `Stop-Process` skips it. If Windows no longer lists the UGen300, replug its USB-C cable, then restart. [Recovery details](docs/HARDWARE_PLAN.md#windows-recovery)

## Benchmark details

| Measure | Result | Conditions |
|---|---|---|
| On-device detector throughput | <!-- fact: device3a.max_path_fps -->115.4 FPS with single frames, 392.7 FPS with batches of eight | v4 o2s_max over USB on a three-amp port. Pre-letterboxed frames; HailoRT host NMS and box mapping included. Detector path only; [overnight sizing](docs/HARDWARE_PLAN.md#overnight-sizing). |
| LOCO forklift AP50 at the held-out real site | <!-- fact: device3a.loco_ap50 -->0.326 on UGen300 | v4 o2s_max HEF, public real-image test. |
| LOCO forklift AP50, ONNX comparison | <!-- fact: v4.loco_ap50 -->0.337 on the host | Same model and images, ONNX on CPU. |
| Default v5 HEF detector throughput | <!-- fact: device5.path_fps -->101.3 FPS with single frames, 396.5 FPS with batches of eight | Timed during the accuracy runs below: 1364 pre-letterboxed frames from five test sets, host NMS included, with a parser cross-check inside the single-frame loop. Different frames and settings from the v4 benchmark above. [Record](data/evaluation/stage2/device/v5-o2s-max/README.md) |
| Default v5 HEF against v5 CPU ONNX, forklift AP50 | <!-- fact: device5.real_ap -->0.353 vs 0.362 at LOCO, 0.845 vs 0.860 on keremberke, 0.688 vs 0.682 on factory CCTV | UGen300 on a three-amp port. Batches of eight matched single frames on <!-- fact: device5.agreement -->5 of 5 test sets. [Records and HEF hash](data/evaluation/stage2/device/v5-o2s-max/README.md) |
| Default v5 HEF against v5 CPU ONNX, Stage I pair check | <!-- fact: device5.pair_check -->0.946 pair precision and 0.898 pair recall (53 matched, 3 false and 6 missed pairs) against 0.930 and 0.898 (53, 4 and 6) | `scripts/hailo/compare_hef_onnx.py` on the UGen300: nine synthetic Stage I test runs through the app's own detector paths. [Record](data/evaluation/stage2/device/v5-o2s-max/README.md#stage-i-pair-check-on-the-device-2026-12-04) |
| Host CPU package energy per recording | CPU-only used <!-- fact: power.ratio -->5.8× as much host package energy | One sample recording repeated on the same laptop. Intel RAPL excludes UGen300 draw, so total system energy was unmeasured. |
| Full workflow soak | <!-- fact: workflow2.combined -->193 synthetic nights, 191 passed and 2 failed | One synthetic demo site, a fresh analysis process each night, two app builds. Each passing night had <!-- fact: workflow2.draft_methods -->7 accepted device drafts and 2 template fallbacks. Both failures were HailoRT errors while creating the visual-check model at startup, before any job. The next night passed in each case with no replug request logged. |
| English voice notes | <!-- fact: voice.en_wer -->6.4% (4.8–8.2%) clean WER, 7.4% (5.6–9.9%) with added noise | Whisper-Small on UGen300, synthetic English speech, language selected explicitly. |
| Automated tests | <!-- fact: tests.collected -->923 collected cases in this release | The development snapshot reported 873. Some public tests require hardware, local models or a browser and skip when unavailable. |

[Generated facts and underlying records](docs/FACTS.md)

## Limits

- **Real-site recall.** At the held-out LOCO site, v5 ONNX forklift AP50 and recall were <!-- fact: v5.loco -->0.362 and 0.314. A supervisor still needs to check the footage and decide what happened.
- **New sites.** On 12 unseen public cameras with no forklifts, detector v5 raised <!-- fact: meva.false_rate -->9 false close-call candidates and 87 false forklift boxes per camera-hour as ONNX on the CPU, against 13 and 476 for v4-S. The visual check caught them on the CPU (<!-- fact: meva.visual_check -->9 of 9 marked as showing no forklift) but not on the chip (<!-- fact: meva.device_check -->3 candidates, 0 marked as doubted). [Protocol and results](data/evaluation/stage2/meva-new-site/README.md)
- **Detector v5 adoption.** v5 is the demo default even though it missed one of its six pre-set acceptance gates, and the rule set beforehand required all six: on synthetic gate N1a, Stage I pair precision was <!-- fact: v5.gate_n1a -->0.930 against the 0.934 minimum. The real-CCTV test scored CPU ONNX forklift detection on <!-- fact: v5.cctv_scope -->29 held-out clips of cameras seen in training; models labelled the test frames and a person checked 35 of them. The [test protocol and results](data/evaluation/stage2/detector-v5/PROTOCOL_SUMMARY.md) document both outcomes.
- **Voice notes.** The tested Chinese decoder emitted replacement characters (`U+FFFD`) in <!-- fact: voice.zh_fffd -->79/120 clean clips (169 characters) and 74/120 noisy clips (165 characters). Clean character error rate was <!-- fact: voice.zh_cer -->35.3% when Traditional and Simplified forms count as the same character, and <!-- fact: voice.zh_cer_strict -->37.1% when a script difference counts as an error ([scoring rules](data/evaluation/stage2/voice-accuracy/PROTOCOL.md)). Review and correct the transcript before inserting it. Both language benchmarks used synthetic speech and added noise. Performance with workers speaking on a warehouse floor remains unmeasured.
- **Deployment.** There has been no customer pilot. The published soak measures repeatability on one synthetic demo site across fresh process launches. The detector HEF must be built with separately obtained calibration data and pinned locally as shown above.

## Verify an exported record

```bash
python scripts/verify_record.py review.json --video recording.mp4 --frames path/to/job/frames
```

The verifier reports the first inconsistency in the record chain and checks the video and evidence images when supplied. Keep the head hash on a signed form or in a separate record and pass it with `--head` to detect a rewritten chain. PDF export uses local Edge, Chrome or Chromium. HTML and JSON export work without a browser executable configured on the server.

## CPU setup on Linux or WSL

**Fast search only.** The bundled ONNX detector needs FFmpeg, the `venv` package and four Python packages. From the checkout, with Python 3.12 or newer:

```bash
sudo apt-get install -y python3-venv ffmpeg
python3 -m venv .venv-app
python3 -m venv .venv-vision
.venv-vision/bin/python -m pip install numpy==2.5.2 pillow==12.3.0 opencv-python-headless==5.0.0.93 onnxruntime==1.31.0
.venv-app/bin/python scripts/run_tracebrief.py
```

Open [the workspace](http://127.0.0.1:8765), select **Warehouse interaction 01**, choose **Fast search**, then **Review recording**. Without the local models the visual check shows as unavailable and the brief uses the labeled template.

**Full CPU setup.** The visual check, the drafts and **Broader search** add PyTorch, a separate generation environment and three model downloads. Install FFmpeg, CMake, a C/C++ toolchain and the `venv` package (`sudo apt-get install -y python3-venv ffmpeg cmake build-essential`), then from the checkout with Python 3.12 or newer:

```bash
python3 -m venv .venv-app
python3 -m venv .venv-vision
python3 -m venv .venv-llm
.venv-vision/bin/python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.venv-vision/bin/python -m pip install -r scripts/vision_requirements.txt
CMAKE_BUILD_PARALLEL_LEVEL=4 .venv-llm/bin/python -m pip install -r scripts/generation_requirements.txt
.venv-vision/bin/python scripts/vision_download.py --output models/grounding-dino-tiny
.venv-app/bin/python scripts/generation_download.py --output models/qwen
.venv-app/bin/python scripts/look_download.py --output models/qwen2-vl
.venv-app/bin/python scripts/run_tracebrief.py
```

The launcher detects the environments and local model files. CPU mode defaults to **Broader search** (Grounding DINO), also offering **Fast search** (YOLOX) and **Stricter search**. The app can run without local generation models and labels its template drafts and unavailable visual checks.

## Repository layout

| Path | Contents |
|---|---|
| `src/tracebrief/` | Local server, scan queue, detector and device backends, review and record verification |
| `web/` | Review workspace and Overnight UI |
| `config/`, `weights/` | Search profiles, HEF manifest template and detector checkpoints |
| `scripts/` | Launchers, model downloads, demo-site builder, verifier and release checks |
| `data/samples/`, `data/evaluation/` | Synthetic demo clips and the records used to regenerate the facts |
| `docs/`, `tests/` | Setup, evaluation notes and automated tests |

Run the checks in the vision environment of the full CPU setup after adding the test packages:

```bash
.venv-vision/bin/python -m pip install pytest==9.1.1 onnx==1.23.2
.venv-vision/bin/python -m pytest -q -p no:cacheprovider
.venv-vision/bin/python scripts/build_facts.py --check
.venv-vision/bin/python scripts/build_source_release.py --check
node --check web/app.js
```

GitHub Actions runs the suite on Ubuntu and Windows without HailoRT, HEFs or a UGen300; the pinned Windows job only imports the device host packages.

## Licenses

TraceBrief source is Apache-2.0. Third-party datasets, models and weights retain the conditions recorded in the notices. Data sources include a public synthetic warehouse dataset (S9) and a public synthetic multi-camera dataset (S21). [License](LICENSE) · [Notice](NOTICE) · [Third-party notices](docs/THIRD_PARTY_NOTICES.md) · [Sources](docs/SOURCES.md)
