"""Keep the UGen300 on the USB bus when a process that holds it ends: nothing is released, the process hard-exits.

Measured on a UGen300 over USB (HailoRT 5.3.2, Windows host, 2026-11-13): a process holding genai.VLM and
genai.Speech2Text ended normally after an uncaught exception; the objects' destructors sent their release requests,
which failed with LIBUSB_ERROR_IO (hailort.log, ~VLM and ~Speech2Text), and the device dropped off the bus until its
USB-C cable was unplugged and plugged back in. A community UGen300 pack for Windows reports the same on 5.3.2 and keeps
one VDevice per process, never released, with a hard os._exit at shutdown; our rerun with that pattern kept the device.

So once a process opens the device (hailo_backend.shared_vdevice arms the guard), every HailoRT object it creates is
kept here until the process ends, and no release, shutdown or destructor call reaches the device: release() keeps the
object instead of calling its release method. Every way out of the process goes through finish(), which runs the
registered flushes (on_exit), flushes stdout and stderr, and calls os._exit: the normal end of main (run(), or the
atexit hook for scripts that do not use it), an uncaught exception (sys.excepthook), Ctrl+C and SIGTERM / SIGBREAK.
A process that never opens the device (CPU mode) is not affected: the guard stays unarmed and release() releases.
A native crash inside HailoRT is not covered; the device may still drop off, and only a replug brings it back.

TRACEBRIEF_DEVICE_GUARD=off leaves the guard unarmed (the test suite's fake device; never on a real device).
"""
from __future__ import annotations

import atexit
import os
import signal
import sys
import threading
import traceback

KEPT: list = []  # every HailoRT object of this process, so none is collected and released before os._exit
FLUSHES: list = []  # run by finish() before the hard exit, most recent first
STATE = {"armed": False, "finishing": False, "vdevice": False}
EXIT = os._exit  # replaced by the tests


def enabled() -> bool:
    return os.environ.get("TRACEBRIEF_DEVICE_GUARD", "on").strip().lower() not in ("0", "off", "false", "no")


def armed() -> bool:
    return STATE["armed"]


def keep(*objects):
    """Hold objects (and what they reference) until the process ends; nothing to hold while the guard is unarmed."""
    if STATE["armed"]:
        KEPT.extend(item for item in objects if item is not None)


def release(item, how, *also) -> bool:
    """how() releases item, unless the guard is armed: then item and also are kept instead. True when released."""
    if STATE["armed"]:
        keep(item, *also)
        return False
    how()
    return True


def on_exit(flush):
    """Have finish() call flush() (write a record, stop a worker) before the process ends."""
    if flush not in FLUSHES:
        FLUSHES.append(flush)


def arm() -> bool:
    """From now on this process holds the device: exits go through finish(). Returns whether the guard is armed."""
    if STATE["armed"] or not enabled():
        return STATE["armed"]
    STATE["armed"] = True
    sys.excepthook = uncaught
    atexit.register(at_exit)  # registered after the libraries' own hooks, so it runs before them
    if threading.current_thread() is threading.main_thread():
        handle_signals()
    return True


def handle_signals():
    """SIGTERM (and SIGBREAK, Ctrl+Break on Windows) end the process as Ctrl+C does: through the caller's cleanup.

    Only a default handler is replaced; the server sets its own. While the guard is unarmed the signal keeps its
    default action. Signal handlers can be set from the main thread only.
    """
    for name in ("SIGTERM", "SIGBREAK"):
        number = getattr(signal, name, None)
        if number is not None and signal.getsignal(number) in (signal.SIG_DFL, None):
            signal.signal(number, stop)


def stop(number, frame):
    if not STATE["armed"]:  # no device held: the default action, as before
        signal.signal(number, signal.SIG_DFL)
        os.kill(os.getpid(), number)
        return
    raise SystemExit(128 + number)


def uncaught(kind, value, trace):
    """sys.excepthook while armed: print the error, then finish() instead of the interpreter's teardown."""
    try:
        traceback.print_exception(kind, value, trace)
    except Exception:
        pass
    finish(130 if issubclass(kind, KeyboardInterrupt) else 1)


def at_exit():
    finish(0)


def exit_code(code) -> int:
    """SystemExit's code as a process exit code: None is 0, a message is printed and gives 1."""
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=sys.stderr)
    return 1


def finish(code: int = 0):
    """Run the flushes, flush stdout and stderr, then end the process at once: no HailoRT destructor runs."""
    if STATE["finishing"]:  # a flush that itself exits
        EXIT(code)
        return
    STATE["finishing"] = True
    for flush in reversed(list(FLUSHES)):
        try:
            flush()
        except BaseException as exc:
            try:
                print(f"TraceBrief: a shutdown step failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            except Exception:
                pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    EXIT(code)


def run(main, *args) -> int:
    """Run main(*args) as a process's entry point; returns its exit code when the guard is not armed.

    The return value (or SystemExit's code) is the exit code; Ctrl+C gives 130 and any other error 1, with its
    traceback. When main opened the device, the process ends here through finish() and this does not return.
    """
    if threading.current_thread() is threading.main_thread():
        handle_signals()
    try:
        code = exit_code(main(*args))
    except SystemExit as exc:
        code = exit_code(exc.code)
    except KeyboardInterrupt:
        code = 130
    except BaseException:
        traceback.print_exc()
        code = 1
    if STATE["armed"]:
        finish(code)
    return code


def reset():
    """Unarmed, nothing kept: for the tests only (a real process never disarms)."""
    if STATE["armed"]:
        try:
            atexit.unregister(at_exit)
        except Exception:
            pass
        if sys.excepthook is uncaught:
            sys.excepthook = sys.__excepthook__
    KEPT.clear()
    FLUSHES.clear()
    STATE.update(armed=False, finishing=False, vdevice=False)
