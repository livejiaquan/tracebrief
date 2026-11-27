"""The header badge names the backend /api/health reports, not a fixed label."""
import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
SCRIPT = (ROOT / "web" / "app.js").read_text(encoding="utf-8")


def test_the_header_has_no_fixed_backend_label():
    assert "HOST PROTOTYPE" not in PAGE
    assert 'id="backend-badge"' in PAGE
    assert "showBackend();" in SCRIPT.split("async function init() {", 1)[1].split("}", 1)[0]


def badge_function() -> str:
    match = re.search(r"^function backendBadge\(health\) \{.*?^\}", SCRIPT, re.S | re.M)
    assert match, "backendBadge(health) is missing from web/app.js"
    return match.group(0)


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
@pytest.mark.parametrize("health, text, kind", [
    ({"backend": "cpu", "hardware": "host-cpu"}, "HOST CPU", "cpu"),
    ({"backend": "hailo", "state": "ready", "hardware": "ASUS UGen300 (Hailo-10H) · HailoRT 5.3.2"}, "UGEN300 DEVICE", "device"),
    ({"backend": "hailo", "state": "not-loaded", "hardware": "UGen300 not loaded"}, "UGEN300 · LOADING", "loading"),
    ({"backend": "hailo", "state": "failed", "error": "No UGen300 found"}, "UGEN300 · NOT READY", "fault"),
    (None, "BACKEND UNKNOWN", "unknown"),
])
def test_the_badge_follows_the_health_answer(health, text, kind):
    program = f"{badge_function()}\nprocess.stdout.write(JSON.stringify(backendBadge({json.dumps(health)})));"
    badge = json.loads(subprocess.run(["node", "-e", program], capture_output=True, text=True, encoding="utf-8", check=True).stdout)
    assert (badge["text"], badge["kind"]) == (text, kind)
    if kind == "device":
        assert badge["title"] == health["hardware"]
    if kind == "fault":
        assert badge["title"] == health["error"]


def test_health_reports_the_backend_the_badge_reads(tmp_path, monkeypatch):
    from tracebrief import server
    monkeypatch.setenv("TRACEBRIEF_BACKEND", "cpu")
    assert server.backend() == "cpu"
    monkeypatch.setattr(server, "DEVICE", {"runtime": None, "error": "No UGen300 found"})
    health = server.device_health()
    assert (health["backend"], health["state"], health["error"]) == ("hailo", "failed", "No UGen300 found")
