"""PDF export through a headless browser found at runtime; a stand-in browser unless TRACEBRIEF_TEST_BROWSER=1.

With TRACEBRIEF_TEST_BROWSER=1 and Edge, Chrome or Chromium installed, one test prints a Chinese page
with the real browser.
"""
import io
import os
from pathlib import Path
import threading

import pytest

from tracebrief import pdf, record_chain, server

PDF = b"%PDF-1.4\n% stand-in\n%%EOF\n"


def test_the_browser_is_found_by_setting_install_folder_or_path(tmp_path, monkeypatch):
    named = tmp_path / "custom-browser.exe"
    named.write_bytes(b"")
    assert pdf.find_browser({"TRACEBRIEF_BROWSER": str(named)}, windows=False) == str(named)
    edge = tmp_path / "x86" / "Microsoft" / "Edge" / "Application" / "msedge.exe"
    edge.parent.mkdir(parents=True)
    edge.write_bytes(b"")
    monkeypatch.setattr(pdf.shutil, "which", lambda name: None)
    assert pdf.find_browser({"ProgramFiles(x86)": str(tmp_path / "x86")}, windows=True) == str(edge)
    assert pdf.find_browser({}, windows=True) is None
    monkeypatch.setattr(pdf.shutil, "which", lambda name: "/usr/bin/chromium" if name == "chromium" else None)
    assert pdf.find_browser({}, windows=False) == "/usr/bin/chromium" and pdf.label("/usr/bin/chromium") == "Chromium"
    assert pdf.label(str(edge)) == "Microsoft Edge" and pdf.label("/usr/bin/google-chrome") == "Google Chrome"


def test_the_command_prints_in_a_fresh_profile(tmp_path):
    command = pdf.command("msedge", tmp_path / "export.html", tmp_path / "export.pdf", tmp_path / "profile")
    assert command[0] == "msedge" and "--headless" in command and f"--print-to-pdf={tmp_path / 'export.pdf'}" in command
    assert f"--user-data-dir={tmp_path / 'profile'}" in command and command[-1] == (tmp_path / "export.html").as_uri()


def fake_run(write=True, late=0.0, code=0, seen=None):
    def run(command, **kwargs):
        target = Path(next(c for c in command if c.startswith("--print-to-pdf=")).split("=", 1)[1])
        page = target.with_name("export.html")
        assert command[-1] == page.as_uri()
        if seen is not None:
            seen.append(page.read_text(encoding="utf-8"))
        if write:  # Edge started from WSL writes its PDF after the first process has returned
            threading.Timer(late, lambda: target.write_bytes(PDF)).start() if late else target.write_bytes(PDF)
        return type("Done", (), {"returncode": code, "stderr": b"no display"})()
    return run


def test_a_pdf_is_printed_from_the_html(monkeypatch):
    seen = []
    monkeypatch.setattr(pdf.subprocess, "run", fake_run(seen=seen))
    assert pdf.print_pdf("<p>虛驚事件通報單</p>", browser="chrome") == PDF and seen == ["<p>虛驚事件通報單</p>"]
    monkeypatch.setattr(pdf.subprocess, "run", fake_run(late=0.6))
    assert pdf.print_pdf("<p>late</p>", browser="msedge") == PDF


def test_on_windows_the_scratch_folder_keeps_the_temp_folders_permissions(tmp_path, monkeypatch):
    """tempfile's 0o700 folders get an owner-only ACL on Windows (CPython 3.10.15+), which Edge's sandbox cannot use."""
    made = []
    real_mkdir = os.mkdir
    monkeypatch.setattr(pdf.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(pdf.os, "mkdir", lambda path, *mode: (made.append((Path(path), mode)), real_mkdir(path))[1])
    with pdf.scratch_folder(windows=True) as folder:
        (folder / "export.html").write_text("page", encoding="utf-8")
        assert folder.parent == tmp_path and folder.name.startswith("tracebrief-pdf-")
    assert made == [(folder, ())] and not folder.exists()  # no mode argument, and removed afterwards
    with pdf.scratch_folder(windows=False) as other:  # elsewhere tempfile's private folder is kept
        assert other.is_dir() and other.name.startswith("tracebrief-pdf-")
    assert not other.exists()


def test_an_unfinished_pdf_is_not_returned(monkeypatch):
    def run(command, **kwargs):
        target = Path(next(c for c in command if c.startswith("--print-to-pdf=")).split("=", 1)[1])
        target.write_bytes(b"%PDF-1.4\nunfinished")
        return type("Done", (), {"returncode": 0, "stderr": b""})()
    monkeypatch.setattr(pdf.subprocess, "run", run)
    monkeypatch.setattr(pdf, "LATE_WRITE", 0.5)
    with pytest.raises(pdf.Unavailable, match="did not write a PDF"):
        pdf.print_pdf("<p>x</p>", browser="msedge")


def test_no_browser_or_no_pdf_is_a_clear_message(monkeypatch):
    monkeypatch.setattr(pdf, "find_browser", lambda: None)
    with pytest.raises(pdf.Unavailable, match="install Microsoft Edge, Google Chrome or Chromium"):
        pdf.print_pdf("<p>x</p>")
    monkeypatch.setattr(pdf.subprocess, "run", fake_run(write=False, code=1))
    with pytest.raises(pdf.Unavailable, match="did not write a PDF \\(no display\\)"):
        pdf.print_pdf("<p>x</p>", browser="chromium")


def handler(path):
    value = object.__new__(server.Handler)
    value.path, value.command, value.headers = path, "GET", {}
    value.responses, value.sent = [], []
    value.json_response = lambda answer, status=200: value.responses.append((status, answer))
    value.send_response = lambda status: value.sent.append(("status", status))
    value.send_header = lambda name, content: value.sent.append((name, content))
    value.end_headers = lambda: None
    value.wfile = io.BytesIO()
    return value


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "RUNTIME", tmp_path)
    result = {"id": "eeeeeeeeeeeeeeee", "title": "Fixture", "source_label": "Fixture", "source_sha256": "a" * 64, "generated_at": "fixture",
              "hardware_label": "test", "events": []}
    record_chain.start(result, server.now())
    server.write_json(server.job_path("eeeeeeeeeeeeeeee"), {"id": "eeeeeeeeeeeeeeee", "status": "completed", "result": result})
    return "eeeeeeeeeeeeeeee"


def test_the_pdf_exports_and_the_message_without_a_browser(job, monkeypatch):
    printed = []
    monkeypatch.setattr(server.pdf, "print_pdf", lambda document: printed.append(document) or PDF)
    request = handler(f"/api/jobs/{job}/export?format=pdf")
    request.do_GET()
    assert ("Content-Type", "application/pdf") in request.sent and request.wfile.getvalue() == PDF and "Record hash chain" in printed[0]
    request = handler(f"/api/jobs/{job}/export?format=form-pdf&lang=en")
    request.do_GET()
    assert ('Content-Disposition', f'attachment; filename="TraceBrief-{job}.form-en.pdf"') in request.sent
    assert "Near-miss report (forklift)" in printed[1]

    def missing(document):
        raise pdf.Unavailable(pdf.MISSING)
    monkeypatch.setattr(server.pdf, "print_pdf", missing)
    request = handler(f"/api/jobs/{job}/export?format=pdf")
    request.do_GET()
    assert request.responses[0][0] == 503 and "prints to PDF from any browser" in request.responses[0][1]["error"]


@pytest.mark.skipif(os.environ.get("TRACEBRIEF_TEST_BROWSER") != "1" or not pdf.find_browser(),
                    reason="set TRACEBRIEF_TEST_BROWSER=1 with Edge, Chrome or Chromium installed")
def test_a_real_browser_prints_a_chinese_page():
    data = pdf.print_pdf("<!doctype html><meta charset='utf-8'><h1>虛驚事件通報單（堆高機）</h1><p>事件經過</p>")
    assert data.startswith(b"%PDF") and len(data) > 1000
