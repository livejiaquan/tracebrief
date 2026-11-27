"""device_guard: once a process opens the UGen300, no HailoRT object is released and every exit is a hard os._exit.

Runs on the fake hailo_platform, with device_guard.EXIT replaced; the subprocess tests end real interpreters and check
that a destructor (standing in for ~VLM) never runs while the guard is armed, and still runs when it is not.
"""
import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from tracebrief import device_guard
from tracebrief.hailo_backend import DeviceError

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def guard(monkeypatch):
    """The guard turned on for this test, its exits recorded instead of taken; disarmed afterwards."""
    exits = []
    monkeypatch.setenv("TRACEBRIEF_DEVICE_GUARD", "on")
    monkeypatch.setattr(device_guard, "EXIT", exits.append)
    monkeypatch.setattr(device_guard, "handle_signals", lambda: None)  # pytest's own handlers stay
    device_guard.reset()
    yield exits
    device_guard.reset()


def test_unarmed_the_guard_releases_and_returns_the_exit_code(monkeypatch):
    monkeypatch.setattr(device_guard, "EXIT", lambda code: pytest.fail("no hard exit without a device"))
    device_guard.reset()
    released = []
    assert device_guard.release("vlm", lambda: released.append("vlm")) is True and released == ["vlm"]
    assert device_guard.run(lambda: 3) == 3 and device_guard.run(lambda: None) == 0
    assert device_guard.run(lambda: sys.exit(2)) == 2 and not device_guard.armed()


def test_the_test_suite_runs_with_the_guard_off(fake_hailo):
    from tracebrief import hailo_backend
    fake_hailo()
    hailo_backend.shared_vdevice()
    assert not device_guard.armed()


def test_opening_the_vdevice_arms_the_guard_and_closing_the_runtime_releases_nothing(guard, fake_hailo, manifest, tmp_path):
    from tracebrief.hailo_backend import HailoRuntime
    fake = fake_hailo()
    runtime = HailoRuntime(manifest, tmp_path)
    assert device_guard.armed() and sys.excepthook is device_guard.uncaught
    configured = runtime.detector.configured
    runtime.close()
    runtime.close()
    assert not fake.vlms[0].released and not configured.shut and not fake.vdevices[0].released
    assert fake.genai == [("load", "vlm")]
    for item in (fake.vdevices[0], fake.vlms[0], configured):
        assert any(kept is item for kept in device_guard.KEPT)  # still referenced: no destructor runs either
    assert guard == []  # closing is not exiting


def test_under_the_guard_a_process_opens_the_device_once(guard, fake_hailo):
    from tracebrief import hailo_backend
    fake_hailo()
    hailo_backend.shared_vdevice()
    with pytest.raises(DeviceError, match="already opened the UGen300.*start it again"):
        hailo_backend.shared_vdevice()


def test_a_detector_batch_that_fails_under_the_guard_keeps_its_model(guard, fake_hailo, tmp_path, capsys):
    from tracebrief import hailo_backend
    fake = fake_hailo()
    vdevice = hailo_backend.shared_vdevice()
    hef = tmp_path / "detector.hef"
    hef.write_bytes(b"hef")
    detector = hailo_backend.HailoDetector(vdevice, hef, batch_size=8)
    configured = detector.configured
    fake.job_error = fake.HailoRTException("job failed")
    import numpy as np
    frame = (np.zeros((416, 416, 3), dtype=np.uint8), 640, 480)
    with pytest.raises(fake.HailoRTException):
        detector.detect_batch([frame] * 4)
    assert detector.configured is None and not configured.shut  # unusable, but not shut down on the device
    with pytest.raises(DeviceError, match="restart TraceBrief"):
        detector.detect_batch([frame])


def test_the_server_keeps_the_runtime_after_a_fault_under_the_guard(guard, fake_hailo, manifest, tmp_path, monkeypatch):
    from tracebrief import server
    fake = fake_hailo()
    monkeypatch.setenv("TRACEBRIEF_BACKEND", "hailo")
    monkeypatch.setenv("TRACEBRIEF_HAILO_MANIFEST", str(manifest))
    monkeypatch.setattr(server, "DEVICE", {"runtime": None, "error": None})
    runtime = server.device_runtime()
    server.close_device()  # as after a DeviceError, and at shutdown
    assert server.DEVICE["runtime"] is runtime and server.device_runtime() is runtime
    assert len(fake.vdevices) == 1 and not fake.vdevices[0].released and not fake.vlms[0].released


@pytest.mark.parametrize("main, code", [(lambda: None, 0), (lambda: 4, 4), (lambda: sys.exit(5), 5),
                                        (lambda: sys.exit("stopped"), 1)])
def test_every_end_of_main_flushes_then_hard_exits(guard, main, code):
    device_guard.arm()
    flushed = []
    device_guard.on_exit(lambda: flushed.append("records"))
    device_guard.run(main)
    assert flushed == ["records"] and guard == [code]


def test_an_error_or_ctrl_c_in_main_hard_exits_with_its_code(guard, capsys):
    device_guard.arm()

    def fail():
        raise RuntimeError("cp950 cannot encode")
    device_guard.run(fail)
    assert guard == [1] and "cp950 cannot encode" in capsys.readouterr().err
    device_guard.STATE["finishing"] = False

    def interrupted():
        raise KeyboardInterrupt
    device_guard.run(interrupted)
    assert guard == [1, 130]


def test_an_uncaught_exception_goes_through_the_guard(guard, capsys):
    device_guard.arm()
    flushed = []
    device_guard.on_exit(lambda: flushed.append("job record"))
    try:
        raise ValueError("boom")
    except ValueError:
        sys.excepthook(*sys.exc_info())
    assert flushed == ["job record"] and guard == [1] and "boom" in capsys.readouterr().err


def test_a_failing_flush_does_not_stop_the_hard_exit(guard, capsys):
    device_guard.arm()
    device_guard.on_exit(lambda: 1 / 0)
    device_guard.at_exit()  # the atexit hook, for scripts that do not use run()
    assert guard == [0] and "ZeroDivisionError" in capsys.readouterr().err


def test_the_guard_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("TRACEBRIEF_DEVICE_GUARD", "off")
    device_guard.reset()
    assert device_guard.arm() is False and not device_guard.armed()


# The start-up device check

def test_a_device_that_appears_during_the_retry_is_found(fake_hailo):
    from tracebrief import hailo_backend
    fake = fake_hailo()
    answers, pauses = [[], [], ["0001:01:00.0"]], []
    fake.Device.scan = classmethod(lambda cls: answers.pop(0))
    assert hailo_backend.scan_devices(fake, tries=3, gap_s=0.5, sleep=pauses.append) == ["0001:01:00.0"]
    assert pauses == [0.5, 0.5]


def test_no_device_after_the_retry_says_to_replug_the_cable(fake_hailo):
    from tracebrief import hailo_backend
    fake = fake_hailo(devices=())
    pauses = []
    with pytest.raises(DeviceError) as caught:
        hailo_backend.identify(fake, sleep=pauses.append)
    message = str(caught.value)
    assert message.startswith("UGen300 not found: replug the USB-C cable.")
    assert "restarting Windows does not cut the USB-C power" in message and "hailortcli scan" in message
    assert len(pauses) == hailo_backend.SCAN_TRIES - 1
    message.encode("cp950")  # printable on a Traditional Chinese Windows console


# Real interpreters

CHILD = """
import os, signal, sys, time
sys.path.insert(0, {src!r})
from tracebrief import device_guard

class Model:  # stands in for genai.VLM: its destructor would send a release request over USB
    def __del__(self):
        open({released!r}, "w").write("released")

def main():
    model = Model()
    {hold}
    device_guard.on_exit(lambda: open({record!r}, "w").write("flushed"))
    {action}

sys.exit(device_guard.run(main))
"""


def child(tmp_path, action, armed=True, wait=False):
    released, record = tmp_path / "released", tmp_path / "record"
    hold = "device_guard.arm(); device_guard.keep(model)" if armed else "pass"
    script = tmp_path / "child.py"
    script.write_text(textwrap.dedent(CHILD).format(src=str(SRC), released=str(released), record=str(record), hold=hold,
                                                    action=action), encoding="utf-8")
    env = {**os.environ, "TRACEBRIEF_DEVICE_GUARD": "on"}
    if wait:
        return subprocess.Popen([sys.executable, str(script)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE), released, record
    done = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=60)
    return done, released, record


@pytest.mark.parametrize("action, code", [("return 0", 0), ("raise RuntimeError('cp950')", 1), ("raise KeyboardInterrupt", 130),
                                          ("sys.exit(7)", 7)])
def test_a_process_holding_the_device_never_runs_a_destructor(tmp_path, action, code):
    done, released, record = child(tmp_path, action)
    assert done.returncode == code, done.stderr
    assert record.read_text() == "flushed" and not released.exists()


def test_a_process_that_never_opened_the_device_ends_as_before(tmp_path):
    done, released, record = child(tmp_path, "raise RuntimeError('cpu mode')", armed=False)
    assert done.returncode == 1 and "cpu mode" in done.stderr
    assert released.read_text() == "released" and not record.exists()  # normal teardown; no guard flush


@pytest.mark.skipif(os.name == "nt", reason="SIGTERM is not delivered to a Python handler on Windows")
def test_sigterm_ends_a_process_holding_the_device_through_the_guard(tmp_path):
    process, released, record = child(tmp_path, "print('ready', flush=True); time.sleep(60)", wait=True)
    assert process.stdout.readline().strip() == b"ready"
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=30) == 128 + signal.SIGTERM
    assert record.read_text() == "flushed" and not released.exists()
