@echo off
rem MEVA new-site footage through the overnight scan on the UGen300, release code at %TB_HOME%\rel1204, shipped site defaults.
rem usage: run_meva_device.cmd RUNTIME_DIR LOG_FILE   (TB_HOME = the folder holding envs, models, tools, hef, the release checkout and lab\meva)
set TRACEBRIEF_BACKEND=hailo
set TRACEBRIEF_VISION_PYTHON=%TB_HOME%/envs/tb/python.exe
set TRACEBRIEF_LLM_PYTHON=%TB_HOME%/envs/tb/python.exe
set TRACEBRIEF_LLM_MODEL=%TB_HOME%/models/qwen/qwen2.5-1.5b-instruct-q4_k_m.gguf
set TRACEBRIEF_VLM_MODEL=%TB_HOME%/models/qwen2-vl/Qwen2-VL-2B-Instruct-Q4_K_M.gguf
set TRACEBRIEF_VLM_PROJECTOR=%TB_HOME%/models/qwen2-vl/mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf
set TRACEBRIEF_FFMPEG=%TB_HOME%/tools/ffmpeg/bin/ffmpeg.exe
set TRACEBRIEF_FFPROBE=%TB_HOME%/tools/ffmpeg/bin/ffprobe.exe
set TRACEBRIEF_RUNTIME=%1
set TRACEBRIEF_HAILO_MANIFEST=%TB_HOME%/hef/hailo-manifest.json
set PYTHONPATH=%TB_HOME%\rel1204\src
set PYTHONUTF8=1
cd /d %TB_HOME%\lab\meva
(
hailortcli scan
%TB_HOME%\envs\tb\python.exe -c "import time;print('SCAN_START',time.time())"
%TB_HOME%\envs\tb\python.exe -m tracebrief.scan --site %TB_HOME%\lab\meva\site-meva.json --until-idle
call echo SCAN_RC %%ERRORLEVEL%%
%TB_HOME%\envs\tb\python.exe -c "import time;print('SCAN_END',time.time())"
) > %2 2>&1
