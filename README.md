# TraceBrief

TraceBrief helps warehouse supervisors review possible forklift–person close calls in CCTV and prepare a brief linked to the frames that support it.

## Key results

- **Detector on UGen300** — <!-- fact: device3a.max_path_fps -->115.4 FPS with single frames, 392.7 FPS in batches of eight (v4 detector path, including host NMS).
- **Full workflow soak** — <!-- fact: workflow2.combined -->193 synthetic nights, 191 passed and 2 failed with device errors. Each failure completed zero jobs.
- **LOCO forklift AP50** — <!-- fact: device3a.loco_ap50 -->0.326 on UGen300 vs <!-- fact: v4.loco_ap50 -->0.337 on CPU ONNX, using the same v4 model and held-out real images.
- **v5 real-CCTV test** — <!-- fact: v5.mendeley_test -->5 of 5 criteria passed, with forklift AP50 of 0.682 vs 0.001 for v4-S. The test used new clips of known cameras from the same factory.
- **Host CPU package energy** — CPU-only used <!-- fact: power.ratio -->5.8× as much on one repeated sample recording. The measurement excludes the UGen300's own draw.

[Facts and measurement conditions](docs/FACTS.md) · [Stage II evidence index](data/evaluation/stage2/README.md)

## What you see in 30 seconds

- Open a bundled clip from a public synthetic warehouse dataset (S9), or open **Overnight** to see candidates from a batch of camera exports.
- Select a candidate. Jump from an observation to the source frame, see the detector boxes and read the visual check.
- Edit the draft, dictate a voice note, dismiss a false candidate or mark it reviewed. Export the review as HTML, JSON or a printable form and verify the record chain.

[Screenshot of a saved review of bundled footage on the CPU path](docs/images/review-workspace.png)

## What runs where

| ASUS UGen300 (Hailo-10H) | Windows host |
|---|---|
| YOLOX-s runs person and forklift inference. Qwen2-VL checks candidate crops and drafts the brief. Optional Whisper-Small transcribes voice notes. | FFmpeg decodes the video. The host prepares frames, runs non-maximum suppression, groups detections, checks draft claims, stores evidence and serves the review and export UI. |

One process owns the USB device. TraceBrief schedules batched detection first, then visual checks, then drafts. An overnight site can defer drafts until a reviewer opens a candidate. Voice transcription takes a turn on the same device. Drafts that fail the source checks fall back to a labeled template. [Scheduling and device measurements](docs/HARDWARE_PLAN.md)

## Windows + UGen300 quick start

The repo ships ONNX weights. Obtain the UGen300 HEFs separately. Compile the detector HEF on Linux with Hailo's separately licensed Dataflow Compiler and pin the accepted build's SHA-256 in your local copy of [`config/hailo-manifest.json`](config/hailo-manifest.json). [Detector HEF recipe](docs/HARDWARE_PLAN.md#detector-onnx-to-hef) · [CPU setup without HEFs](#cpu-setup-on-linux-or-wsl)

Install Python 3.10 x64, FFmpeg and FFprobe on PATH, and the ASUS UGen300 Windows driver and HailoRT 5.3.2 runtime. Use a direct USB-C port that can supply 3 A. Run the following from the checkout in PowerShell. [Windows installation checks](docs/INSTALLATION_CHECKS.md)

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

**Build the detector HEF locally.** On an x86 Linux host with Hailo Dataflow Compiler 5.3.0, prepare calibration frames from the training data and separate acceptance frames using the [HEF recipe](docs/HARDWARE_PLAN.md#detector-onnx-to-hef). The script defaults to the included v5 ONNX and checks the quantized output before compiling. The source checkout carries the ONNX and the build script. Obtain the calibration inputs separately through the dataset sources in the HEF recipe.

```bash
python scripts/hailo/compile_yolox_hef.py --calibration-dir /path/to/calibration --eval-dir /path/to/acceptance
```

Copy `build/hailo/yolox_s_warehouse_v5.hef` from the build host to `models\hailo\yolox_s_warehouse_v5.hef` on Windows. The [manifest template](config/hailo-manifest.json) pins the downloadable HEFs and records the source ONNX hash. Run the detector comparison in the recipe, then pin your accepted HEF in a local copy of the manifest. A local build can have a different hash and throughput from the benchmark build. TraceBrief checks the pins before loading and reports device errors in the workspace.

```powershell
$manifest = Get-Content config\hailo-manifest.json -Raw | ConvertFrom-Json
$manifest.models.detector.sha256 = (Get-FileHash models\hailo\yolox_s_warehouse_v5.hef -Algorithm SHA256).Hash.ToLowerInvariant()
$manifest | ConvertTo-Json -Depth 8 | Set-Content hailo-manifest.local.json -Encoding ASCII
$env:TRACEBRIEF_BACKEND = "hailo"
$env:TRACEBRIEF_HAILO_MANIFEST = (Resolve-Path hailo-manifest.local.json).Path
& $py scripts\check_setup.py
powershell -ExecutionPolicy Bypass -File scripts\run-tracebrief.ps1 --python $py
```

Open [the workspace](http://127.0.0.1:8765), select **Warehouse interaction 01**, then choose **Review recording**. For the overnight example, stop the single-clip server, generate a sample site and restart with that site's config.

```powershell
& $py scripts\make_demo_site.py --drafts overnight
$env:TRACEBRIEF_SITE = (Resolve-Path .runtime\demo-site\site.json).Path
powershell -ExecutionPolicy Bypass -File scripts\run-tracebrief.ps1 --python $py
```

Open **Overnight**. The demo site uses the bundled clips. For your own recordings, copy the generated site config and set its watch folder, camera IDs, time zone and scan window. The server is intended for loopback use. [Site and scan options](docs/FAQ.md)

## Benchmark details

| Measure | Result | Conditions |
|---|---|---|
| On-device detector throughput | <!-- fact: device3a.max_path_fps -->115.4 FPS with single frames, 392.7 FPS with batches of eight | v4 o2s_max over USB on a three-amp port, HailoRT host NMS included. Detector path only. |
| LOCO forklift AP50 at the held-out real site | <!-- fact: device3a.loco_ap50 -->0.326 on UGen300 | v4 o2s_max HEF, public real-image test. |
| LOCO forklift AP50, ONNX comparison | <!-- fact: v4.loco_ap50 -->0.337 on the host | Same model and images, ONNX on CPU. |
| Host CPU package energy per recording | CPU-only used <!-- fact: power.ratio -->5.8× as much host package energy | One sample recording repeated on the same laptop. Intel RAPL excludes UGen300 draw, so total system energy was unmeasured. |
| Full workflow soak | <!-- fact: workflow2.combined -->193 synthetic nights, 191 passed and 2 failed | Each night started a fresh analysis process. Both failures were device errors with zero completed jobs. The next run passed in each case with no replug request logged. |
| English voice notes | <!-- fact: voice.en_wer -->6.4% (4.8–8.2%) clean WER, 7.4% (5.6–9.9%) with added noise | Whisper-Small on UGen300, synthetic English speech, language selected explicitly. |
| Automated tests | <!-- fact: tests.collected -->885 collected cases in this release | The development snapshot reported 873. Some public tests require hardware, local models or a browser and skip when unavailable. |

[Generated facts and underlying records](docs/FACTS.md)

## Limits

- **Real-site recall.** At the held-out LOCO site, v5 ONNX forklift AP50 and recall were <!-- fact: v5.loco -->0.362 and 0.314. v5 passed the real-CCTV test on new clips from known cameras and missed the preregistered synthetic pair-precision gate. The project made v5 the Fast search default by a separate decision. The [test protocol and results](data/evaluation/stage2/detector-v5/PROTOCOL_SUMMARY.md) document both outcomes. A supervisor still needs to check the footage and decide what happened.
- **Voice notes.** The tested Chinese decoder emitted replacement characters (`U+FFFD`) in <!-- fact: voice.zh_fffd -->79/120 clean clips (169 characters) and 74/120 noisy clips (165 characters). Clean character error rate was <!-- fact: voice.zh_cer -->35.3%. Review and correct the transcript before inserting it. Both language benchmarks used synthetic speech and added noise. Performance with workers speaking on a warehouse floor remains unmeasured.
- **Deployment.** There has been no customer pilot. The published soak measures repeatability on one synthetic demo site across fresh process launches. The detector HEF must be built with separately obtained calibration data and pinned locally as shown above.

## Verify an exported record

```bash
python scripts/verify_record.py review.json --video recording.mp4 --frames path/to/job/frames
```

The verifier reports the first inconsistency in the record chain and checks the video and evidence images when supplied. Keep the head hash on a signed form or in a separate record and pass it with `--head` to detect a rewritten chain. PDF export uses local Edge, Chrome or Chromium. HTML and JSON export work without a browser executable configured on the server.

## CPU setup on Linux or WSL

The CPU path uses separate vision and generation environments. Install FFmpeg, CMake and a C/C++ toolchain, then from the checkout with Python 3.12 or newer:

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

```bash
python -m pytest -q -p no:cacheprovider
python scripts/build_facts.py --check
python scripts/build_source_release.py --check
node --check web/app.js
```

## Licenses

TraceBrief source is Apache-2.0. Third-party datasets, models and weights retain the conditions recorded in the notices. Data sources include a public synthetic warehouse dataset (S9) and a public synthetic multi-camera dataset (S21). [License](LICENSE) · [Notice](NOTICE) · [Third-party notices](docs/THIRD_PARTY_NOTICES.md) · [Sources](docs/SOURCES.md)
