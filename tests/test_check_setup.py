"""scripts/check_setup.py checks the backend that TRACEBRIEF_BACKEND selects."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from conftest import V5_ONNX

ROOT = Path(__file__).resolve().parents[1]


def run(tmp_path, **env):
    environ = {key: value for key, value in os.environ.items() if not key.startswith("TRACEBRIEF_")}
    environ.update(env, PYTHONUTF8="1")
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_setup.py")], capture_output=True, text=True,
                            encoding="utf-8", env=environ, cwd=tmp_path, timeout=120)
    report = json.loads(result.stdout)
    return result.returncode, report, {row["check"]: row for row in report["checks"]}


def manifest(tmp_path, vlm_sha=None, *, onnx_hash=True):
    hefs = {name: tmp_path / f"{name}.hef" for name in ("detector", "vlm")}
    for name, file in hefs.items():
        file.write_bytes(name.encode())
    entries = {name: {"file": str(file), "sha256": hashlib.sha256(file.read_bytes()).hexdigest()} for name, file in hefs.items()}
    if onnx_hash:
        entries["detector"]["onnx_sha256"] = V5_ONNX
    if vlm_sha:
        entries["vlm"]["sha256"] = vlm_sha
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"hailort": "5.3", "models": entries}), encoding="utf-8")
    return path


def test_cpu_backend_checks_the_cpu_models(tmp_path):
    code, report, rows = run(tmp_path)
    assert report["backend"] == "cpu"
    assert {"Fast search imports", "generation model", "Broader and Stricter search model (optional)"} <= set(rows)
    assert "HEFs" not in rows


def test_fast_search_is_ready_without_torch_or_grounding_dino(tmp_path):
    """The Windows kit without -Broader has no torch and no Grounding DINO; Fast search still works, so setup is ready."""
    blocker = tmp_path / "blocked"
    for name in ("torch", "torchvision", "transformers"):
        (blocker / name).mkdir(parents=True)
        (blocker / name / "__init__.py").write_text("raise ImportError('not installed in this test')\n", encoding="utf-8")
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    code, report, rows = run(tmp_path, PYTHONPATH=str(blocker), TRACEBRIEF_MODEL_DIR=str(tmp_path / "no-model"),
                             TRACEBRIEF_LLM_MODEL=str(model))
    broader = rows["Broader and Stricter search imports (optional)"]
    assert not broader["ready"] and not broader["required"]
    assert not rows["Broader and Stricter search model (optional)"]["required"]
    assert report["search_profiles"]["broader"] is False and report["search_profiles"]["stricter"] is False
    required_ok = all(row["ready"] for row in report["checks"] if row["required"])
    assert report["ready"] == required_ok == report["search_profiles"]["fast"]
    assert code == (0 if required_ok else 1)


def test_hailo_backend_checks_hailort_and_every_hef_hash(tmp_path):
    code, report, rows = run(tmp_path, TRACEBRIEF_BACKEND="hailo", TRACEBRIEF_HAILO_MANIFEST=str(manifest(tmp_path)))
    assert report["backend"] == "hailo" and "the device is not opened" in report["scope"]
    assert "vision imports" not in rows and "generation model" not in rows
    assert rows["HEFs"]["ready"], rows["HEFs"]["detail"]
    assert rows["Device search profiles"]["ready"]
    try:
        import hailo_platform  # noqa: F401
    except ImportError:
        assert not rows["HailoRT"]["ready"] and code == 1


def test_hailo_backend_reports_a_hash_mismatch(tmp_path):
    code, report, rows = run(tmp_path, TRACEBRIEF_BACKEND="hailo", TRACEBRIEF_HAILO_MANIFEST=str(manifest(tmp_path, "00" * 32)))
    assert code == 1 and not rows["HEFs"]["ready"]
    assert "mismatch" in rows["HEFs"]["detail"]


def test_hailo_setup_reports_whether_the_pinned_whisper_file_exists(tmp_path):
    path = manifest(tmp_path)
    speech = tmp_path / "whisper_small.hef"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["models"]["whisper_small"] = {"file": str(speech), "sha256": hashlib.sha256(b"whisper").hexdigest()}
    path.write_text(json.dumps(value), encoding="utf-8")
    env = {"TRACEBRIEF_BACKEND": "hailo", "TRACEBRIEF_HAILO_MANIFEST": str(path)}
    _, _, rows = run(tmp_path, **env)
    assert not rows["Whisper files present"]["ready"] and not rows["Whisper files present"]["required"]
    assert "whisper_small" in rows["Whisper files present"]["detail"]
    assert rows["HEFs"]["ready"]

    speech.write_bytes(b"whisper")
    _, _, rows = run(tmp_path, **env)
    assert rows["Whisper files present"]["ready"]


def test_hailo_setup_reports_a_malformed_optional_whisper_entry(tmp_path):
    path = manifest(tmp_path)
    value = json.loads(path.read_text(encoding="utf-8"))
    value["models"]["whisper_small"] = {"file": ["whisper.hef"], "sha256": "a" * 64}
    path.write_text(json.dumps(value), encoding="utf-8")

    _, report, rows = run(tmp_path, TRACEBRIEF_BACKEND="hailo", TRACEBRIEF_HAILO_MANIFEST=str(path))
    assert report["backend"] == "hailo" and rows["HEFs"]["ready"]
    whisper = rows["Whisper files present"]
    assert not whisper["required"] and not whisper["ready"]
    assert "whisper_small" in whisper["detail"]


def test_hailo_backend_is_not_ready_without_the_detector_onnx_hash(tmp_path):
    code, report, rows = run(tmp_path, TRACEBRIEF_BACKEND="hailo",
                             TRACEBRIEF_HAILO_MANIFEST=str(manifest(tmp_path, onnx_hash=False)))
    assert code == 1 and not report["ready"]
    assert rows["HEFs"]["ready"]  # the artifacts are intact, but no device profile matches
    assert not rows["Device search profiles"]["ready"]
    assert "onnx_sha256" in rows["Device search profiles"]["detail"]


def test_repository_manifest_pins_the_public_vlm_hef():
    models = json.loads((ROOT / "config" / "hailo-manifest.json").read_text(encoding="utf-8"))["models"]
    assert models["vlm"]["sha256"] == "7b2a8ee15269172a6b5e63690ac88d3e59ff9eeaacb3d99d6e1049bc59fbc407"
    assert models["vlm"]["source"].startswith("https://dev-public.hailo.ai/v5.3.0/")
    assert models["detector"]["sha256"] is None  # compiled locally; a rebuild gives a different hash
    # The default detector HEF is detector v5's; v4's is an optional entry (TRACEBRIEF_HAILO_DETECTOR=detector_v4).
    assert models["detector"]["onnx_sha256"] == "35981c6de5815c824c328b397d368b0d84633fa34599ba271ef4b945d56b2f07"
    assert models["detector_v4"]["onnx_sha256"] == "fdcc92d11740c6a33125ef7c6d1412a7e55785a096c72a5fa899288571f05be2"
    assert models["detector_v4"]["sha256"] is None
