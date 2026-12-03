"""PDF copies of the standalone HTML exports, printed by a headless Chromium-based browser.

No PDF library is added. Microsoft Edge (on Windows) or Google Chrome / Chromium (on Ubuntu) prints
the HTML with --headless --print-to-pdf, in a fresh profile folder so a browser window that is
already open is neither used nor disturbed. TRACEBRIEF_BROWSER names the executable; otherwise the
usual install folders and PATH are searched when an export is asked for. With no browser found, the
export says so; the HTML report prints to PDF from any browser's print dialog.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

TIMEOUT = 120
LATE_WRITE = 30  # seconds to wait for a PDF the browser writes after its first process returned
# Executable names on PATH, Edge first: it ships with Windows 11, the site PCs' system.
NAMES = ("msedge", "microsoft-edge", "microsoft-edge-stable", "google-chrome", "google-chrome-stable", "chromium",
         "chromium-browser", "chrome")
# Standard Windows installs: the folder variable and the path below it.
EDGE, CHROME = ("Microsoft", "Edge", "Application", "msedge.exe"), ("Google", "Chrome", "Application", "chrome.exe")
WINDOWS = (("ProgramFiles(x86)", EDGE), ("ProgramFiles", EDGE), ("ProgramFiles", CHROME), ("ProgramFiles(x86)", CHROME),
           ("LOCALAPPDATA", CHROME))
MISSING = ("No headless browser for PDF export was found: install Microsoft Edge, Google Chrome or Chromium, or set "
           "TRACEBRIEF_BROWSER to its executable. The HTML export prints to PDF from any browser's print dialog.")


class Unavailable(RuntimeError):
    """No browser could print the PDF; the message says why and what to do instead."""


def find_browser(environ=None, windows=None) -> str | None:
    """The browser executable to print with: TRACEBRIEF_BROWSER, a standard Windows install, or PATH."""
    environ = os.environ if environ is None else environ
    windows = os.name == "nt" if windows is None else windows
    named = environ.get("TRACEBRIEF_BROWSER", "").strip()
    if named:
        return named if Path(named).is_file() else shutil.which(named)
    if windows:
        for variable, parts in WINDOWS:
            base = environ.get(variable)
            if base and Path(base, *parts).is_file():
                return str(Path(base, *parts))
    for name in NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def label(browser: str | None) -> str | None:
    """A short name for /api/health and the export dialog."""
    if not browser:
        return None
    name = Path(browser).stem.lower()
    return "Microsoft Edge" if "edge" in name else "Chromium" if "chromium" in name else "Google Chrome" if "chrome" in name else Path(browser).name


def command(browser: str, page: Path, output: Path, profile: Path) -> list[str]:
    """--print-to-pdf-no-header is the older spelling of --no-pdf-header-footer; each browser ignores the one it does not know."""
    flags = [browser, "--headless", "--disable-gpu", "--no-first-run", "--no-default-browser-check", "--disable-extensions",
             "--disable-sync", f"--user-data-dir={profile}", "--no-pdf-header-footer", "--print-to-pdf-no-header",
             f"--print-to-pdf={output}"]
    if sys.platform != "win32" and hasattr(os, "geteuid") and os.geteuid() == 0:
        flags.append("--no-sandbox")  # Chromium refuses to run as root with its sandbox
    return flags + [page.as_uri()]


def finished(data: bytes) -> bool:
    return data.startswith(b"%PDF") and data.rstrip().endswith(b"%%EOF")


def written(output: Path, deadline: float) -> bytes:
    """The finished PDF, waiting until deadline for one written after the browser process returned; b"" if none finished.

    Started from WSL, msedge.exe returned before its PDF appeared (about 5 s later): the process that
    prints is not the one that was started. A PDF is finished when it ends with %%EOF and its size holds.
    """
    size = -1
    while True:
        data = output.read_bytes() if output.is_file() else b""
        if finished(data) and len(data) == size:
            return data
        if time.monotonic() > deadline:
            return data if finished(data) else b""  # a PDF still being written is not a PDF
        size = len(data)
        time.sleep(0.25)


@contextmanager
def scratch_folder(windows: bool | None = None):
    """A fresh folder for the page, the PDF and the browser profile, removed afterwards.

    On Windows the folder inherits the user's temp-folder permissions. tempfile's folders (mode 0o700) get an
    ACL of SYSTEM, Administrators and OWNER RIGHTS only there (CPython 3.10.15+, 3.11.10+, 3.12.4+), which
    Edge's sandboxed processes cannot use: Edge exits 0, reads no page and writes no PDF.
    """
    windows = os.name == "nt" if windows is None else windows
    if not windows:
        with tempfile.TemporaryDirectory(prefix="tracebrief-pdf-", ignore_cleanup_errors=True) as folder:
            yield Path(folder)
        return
    folder = Path(tempfile.gettempdir()) / f"tracebrief-pdf-{uuid.uuid4().hex}"
    os.mkdir(folder)  # no mode argument: inherit the parent's ACL
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)  # a browser process may still hold its profile for a moment


def print_pdf(document: str, browser: str | None = None, timeout: int = TIMEOUT) -> bytes:
    """The PDF of one standalone HTML document; raises Unavailable with the reason if it cannot be printed."""
    browser = browser or find_browser()
    if not browser:
        raise Unavailable(MISSING)
    with scratch_folder() as folder:
        page, output = folder / "export.html", folder / "export.pdf"
        page.write_text(document, encoding="utf-8")
        try:
            process = subprocess.run(command(browser, page, output, folder / "profile"), capture_output=True,
                                     timeout=timeout, stdin=subprocess.DEVNULL)
        except FileNotFoundError as exc:
            raise Unavailable(f"The browser {browser} could not be started ({exc}). {MISSING}") from exc
        except subprocess.TimeoutExpired as exc:
            raise Unavailable(f"{label(browser)} did not finish printing the PDF within {timeout} s.") from exc
        # A browser that failed has nothing left to write; one that exited cleanly may still be printing.
        data = written(output, time.monotonic() + (LATE_WRITE if process.returncode == 0 or output.is_file() else 0))
        if not finished(data):
            detail = (process.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-1:] or [f"exit {process.returncode}"]
            raise Unavailable(f"{label(browser)} did not write a PDF ({detail[0]}).")
        return data
