"""scripts/run_tracebrief.py: environment discovery on POSIX and Windows layouts, config files, overrides."""
import importlib.util
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from urllib.request import OpenerDirector

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def launcher():
    spec = importlib.util.spec_from_file_location("run_tracebrief", ROOT / "scripts" / "run_tracebrief.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install(tmp_path, windows):
    """An install folder with the three environments and the downloaded models."""
    folder = tmp_path / "install"
    for name in ("app", "vision", "llm"):
        python = folder / f".venv-{name}" / ("Scripts/python.exe" if windows else "bin/python")
        python.parent.mkdir(parents=True)
        python.write_bytes(b"")
    for relative in ("models/grounding-dino-tiny", "models/qwen/qwen2.5-1.5b-instruct-q4_k_m.gguf",
                     "models/qwen2-vl/Qwen2-VL-2B-Instruct-Q4_K_M.gguf", "models/qwen2-vl/mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf"):
        path = folder / relative
        if relative.endswith("tiny"):
            path.mkdir(parents=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
    return folder


@pytest.mark.parametrize("windows, python", [(False, Path("bin") / "python"), (True, Path("Scripts") / "python.exe")])
def test_finds_the_three_environments_and_the_models(launcher, tmp_path, windows, python):
    folder = install(tmp_path, windows)
    command, env, notes = launcher.plan(launcher.parse_args(["--install", str(folder), "--port", "8786"]), base={"PATH": ""}, windows=windows)
    assert command == [str(folder.resolve() / ".venv-app" / python), "-m", "tracebrief", "--host", "127.0.0.1", "--port", "8786"]
    assert env["TRACEBRIEF_VISION_PYTHON"] == str(folder.resolve() / ".venv-vision" / python)
    assert env["TRACEBRIEF_LLM_PYTHON"] == str(folder.resolve() / ".venv-llm" / python)
    assert env["TRACEBRIEF_VLM_PROJECTOR"].endswith("mmproj-Qwen2-VL-2B-Instruct-Q8_0.gguf")
    assert env["PYTHONUTF8"] == "1" and env["HF_HUB_OFFLINE"] == "1"
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(ROOT / "src")
    assert any("ffmpeg not found" in note for note in notes)  # PATH is empty here


def test_config_file_paths_are_read_from_its_folder_and_set_overrides(launcher, tmp_path):
    folder = install(tmp_path, windows=False)
    config = tmp_path / "configs" / "tracebrief.json"
    config.parent.mkdir()
    config.write_text(json.dumps({"install": "../install", "port": 9000, "host": "0.0.0.0", "env": {
        "TRACEBRIEF_VLM_MODEL": "../vlm/model.gguf", "TRACEBRIEF_FFMPEG": "ffmpeg", "TRACEBRIEF_FFPROBE": "../bin/ffprobe",
        "TRACEBRIEF_BACKEND": "cpu"}}), encoding="utf-8")
    args = launcher.parse_args(["--config", str(config), "--set", "TRACEBRIEF_BACKEND=hailo", "--set", "TRACEBRIEF_VLM_THREADS=6"])
    command, env, _ = launcher.plan(args, base={"TRACEBRIEF_VLM_MODEL": "/inherited.gguf"}, windows=False)
    assert command[-4:] == ["--host", "0.0.0.0", "--port", "9000"]
    assert env["TRACEBRIEF_VLM_MODEL"] == str((tmp_path / "vlm" / "model.gguf").resolve())  # the file beats the inherited value
    assert env["TRACEBRIEF_FFMPEG"] == "ffmpeg"  # a bare name stays a PATH lookup
    assert env["TRACEBRIEF_FFPROBE"] == str((tmp_path / "bin" / "ffprobe").resolve())
    assert env["TRACEBRIEF_BACKEND"] == "hailo" and env["TRACEBRIEF_VLM_THREADS"] == "6"
    assert env["TRACEBRIEF_LLM_PYTHON"] == str(folder.resolve() / ".venv-llm" / "bin" / "python")


def test_config_file_saved_with_a_byte_order_mark_is_read(launcher, tmp_path):
    config = tmp_path / "tracebrief.json"  # Windows editors can save UTF-8 with a BOM
    config.write_bytes(b"\xef\xbb\xbf" + json.dumps({"port": 9001}).encode("utf-8"))
    command, _, _ = launcher.plan(launcher.parse_args(["--config", str(config)]), base={}, windows=False)
    assert command[-1] == "9001"


def test_inherited_variables_are_kept_when_nothing_overrides_them(launcher, tmp_path):
    install(tmp_path, windows=False)
    args = launcher.parse_args(["--install", str(tmp_path / "install")])
    _, env, _ = launcher.plan(args, base={"TRACEBRIEF_LLM_MODEL": "/models/own.gguf", "TRACEBRIEF_PORT": "8800"}, windows=False)
    assert env["TRACEBRIEF_LLM_MODEL"] == "/models/own.gguf"


def test_missing_environments_fall_back_with_a_note(launcher, tmp_path):
    args = launcher.parse_args(["--install", str(tmp_path / "empty")])
    command, env, notes = launcher.plan(args, base={}, windows=False)
    assert "TRACEBRIEF_VISION_PYTHON" not in env and any(".venv-vision" in note for note in notes)
    assert command[0] == launcher.sys.executable and command[-1] == "8765"


def test_bad_set_is_refused(launcher):
    with pytest.raises(SystemExit):
        launcher.plan(launcher.parse_args(["--set", "NO_EQUALS_SIGN"]), base={})


def test_dry_run_prints_the_plan_and_starts_nothing(launcher, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("dry run started the server"))
    assert launcher.main(["--install", str(install(tmp_path, os.name == "nt")), "--dry-run"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["command"][1:3] == ["-m", "tracebrief"] and shown["env"]["PYTHONUTF8"] == "1"


def test_hailo_launch_stops_when_preflight_fails(launcher, monkeypatch, capsys):
    def preflight(command, **kwargs):
        assert command == [launcher.sys.executable, str(ROOT / "scripts" / "check_setup.py")]
        assert kwargs["env"]["TRACEBRIEF_BACKEND"] == "hailo"
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(launcher.subprocess, "run", preflight)
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("server started after failed preflight"))
    assert launcher.main(["--python", launcher.sys.executable, "--set", "TRACEBRIEF_BACKEND=hailo"]) == 1
    assert "preflight failed" in capsys.readouterr().err


@pytest.mark.parametrize("state", ["ready", "failed", "not-loaded"])
def test_hailo_launch_waits_for_device_health(launcher, monkeypatch, capsys, state):
    responses = iter([{"backend": "cpu", "ok": True}, {"backend": "hailo", "state": "not-loaded"}])
    final = {"backend": "hailo", "state": state, "error": "Detector could not load" if state == "failed" else None}
    steps = []
    elapsed = 0

    def sleep(seconds):
        nonlocal elapsed
        elapsed += 30

    def health(opener, url, **kwargs):
        assert "Open" not in capsys.readouterr().out
        assert url == "http://127.0.0.1:8786/api/health"
        steps.append("health")
        return io.BytesIO(json.dumps(next(responses, final)).encode())

    def preflight(*args, **kwargs):
        steps.append("preflight")
        return SimpleNamespace(returncode=0)

    def start(*args, **kwargs):
        steps.append("launch")
        return SimpleNamespace(poll=lambda: None, wait=lambda **kwargs: 0, terminate=lambda: steps.append("terminate"))

    monkeypatch.setattr(launcher.subprocess, "run", preflight)
    monkeypatch.setattr(launcher.subprocess, "Popen", start)
    monkeypatch.setattr(OpenerDirector, "open", health)
    monkeypatch.setattr(launcher, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep), raising=False)
    code = launcher.main(["--port", "8786", "--set", "TRACEBRIEF_BACKEND= HAILO "])
    output = capsys.readouterr()
    assert steps[:5] == ["preflight", "launch", "health", "health", "health"]
    if state == "ready":
        assert code == 0 and "Open http://127.0.0.1:8786" in output.out
        assert "terminate" not in steps
    elif state == "failed":
        assert code == 1 and "Open" not in output.out and steps[-1] == "terminate"
        assert "/api/health" in output.err and "Detector could not load" in output.err
    else:  # a slow load leaves the server running
        assert code == 0 and "terminate" not in steps and "Open" not in output.out
        assert "still loading" in output.err and "/api/health" in output.err


def test_cpu_launch_waits_for_the_server_without_preflight(launcher, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("CPU launch checked device readiness")

    monkeypatch.setattr(launcher.subprocess, "run", unexpected)
    monkeypatch.setattr(OpenerDirector, "open", unexpected)
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(wait=lambda: 7))
    assert launcher.main(["--set", "TRACEBRIEF_BACKEND=cpu"]) == 7


def failing_then_ready(launcher, monkeypatch, failures):
    """A device start that reports a failed model load `failures` times, then ready; returns the recorded steps."""
    steps = []
    elapsed = 0

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds
        if seconds == launcher.RETRY_PAUSE_S:
            steps.append("pause")

    def health(opener, url, **kwargs):
        failed = steps.count("launch") <= failures
        state = {"backend": "hailo", "state": "failed", "error": "VLM could not load"} if failed else {"backend": "hailo", "state": "ready"}
        return io.BytesIO(json.dumps(state).encode())

    def start(*args, **kwargs):
        steps.append("launch")
        return SimpleNamespace(poll=lambda: None, wait=lambda **kwargs: 0, terminate=lambda: steps.append("terminate"))

    monkeypatch.setattr(launcher.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0))
    monkeypatch.setattr(launcher.subprocess, "Popen", start)
    monkeypatch.setattr(OpenerDirector, "open", health)
    monkeypatch.setattr(launcher, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep), raising=False)
    return steps


def test_hailo_launch_starts_a_fresh_server_once_after_a_failed_start(launcher, monkeypatch, capsys):
    steps = failing_then_ready(launcher, monkeypatch, failures=1)
    assert launcher.main(["--port", "8786", "--set", "TRACEBRIEF_BACKEND=hailo"]) == 0
    output = capsys.readouterr()
    assert steps == ["launch", "terminate", "pause", "launch"]  # the failed server is stopped before the next starts
    assert "VLM could not load" in output.err and "start 1 of 2 failed" in output.err
    assert "UGen300 backend ready" in output.out


def test_hailo_launch_gives_up_after_the_last_start(launcher, monkeypatch, capsys):
    steps = failing_then_ready(launcher, monkeypatch, failures=2)
    assert launcher.main(["--port", "8786", "--set", "TRACEBRIEF_BACKEND=hailo"]) == 1
    assert steps == ["launch", "terminate", "pause", "launch", "terminate"]
    assert "Open" not in capsys.readouterr().out


def test_start_attempts_come_from_the_flag_or_the_config_file(launcher, monkeypatch, tmp_path, capsys):
    steps = failing_then_ready(launcher, monkeypatch, failures=1)
    assert launcher.main(["--port", "8786", "--set", "TRACEBRIEF_BACKEND=hailo", "--start-attempts", "1"]) == 1
    assert steps == ["launch", "terminate"]  # 1 = never start again
    config = tmp_path / "tracebrief.json"
    config.write_text(json.dumps({"port": 8786, "start_attempts": 3, "env": {"TRACEBRIEF_BACKEND": "hailo"}}), encoding="utf-8")
    steps = failing_then_ready(launcher, monkeypatch, failures=2)
    assert launcher.main(["--config", str(config)]) == 0
    assert steps.count("launch") == 3 and steps.count("pause") == 2


def test_a_server_that_exits_during_start_is_started_again(launcher, monkeypatch, capsys):
    launches = []

    def start(*args, **kwargs):
        launches.append(1)
        exited = len(launches) == 1  # the first server dies before it answers
        return SimpleNamespace(poll=lambda: 4 if exited else None, wait=lambda **kwargs: 0,
                               terminate=lambda: pytest.fail("terminated a server that had already exited") if exited else None)

    monkeypatch.setattr(launcher.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0))
    monkeypatch.setattr(launcher.subprocess, "Popen", start)
    monkeypatch.setattr(OpenerDirector, "open", lambda *args, **kwargs: io.BytesIO(json.dumps({"backend": "hailo", "state": "ready"}).encode()))
    monkeypatch.setattr(launcher, "time", SimpleNamespace(monotonic=lambda: 0, sleep=lambda seconds: None), raising=False)
    assert launcher.main(["--port", "8786", "--set", "TRACEBRIEF_BACKEND=hailo"]) == 0
    assert len(launches) == 2 and "exited with code 4" in capsys.readouterr().err
