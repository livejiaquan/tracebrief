"""The public v5 build inputs ship as portable source-release evidence."""
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_source_release as release  # noqa: E402


def test_v5_build_inputs_are_portable_and_in_the_source_release():
    folder = ROOT / "data/evaluation/stage2/device/v5-o2s-max"
    path = folder / "build-inputs.json"
    assert release.allowed(path) and not path.is_symlink()
    content = path.read_text(encoding="utf-8")
    assert all(not pattern.search(content) for pattern in release.PATTERNS.values())
    record = json.loads(content)
    run = json.loads((folder / "device_run.json").read_text(encoding="utf-8"))
    assert record["hef_sha256"] == run["hef_sha256"]

    selectors = {}
    for key, count in (("calibration", record["calibration_frames"]), ("acceptance", record["held_out_frames"])):
        frames = record[key]["frames"]
        assert len({frame["name"] for frame in frames}) == len(frames) == count
        for frame in frames:
            name, selector = frame["name"], frame["dataset_selector"]
            assert Path(name).name == name and name.endswith(".jpg")
            assert not PureWindowsPath(selector).drive and not PurePosixPath(selector).is_absolute()
            assert "\\" not in selector and ".." not in PurePosixPath(selector).parts
        selectors[key] = {(frame["source"], frame["dataset_selector"]) for frame in frames}
    assert selectors["calibration"].isdisjoint(selectors["acceptance"])

    names = sorted(frame["name"] for frame in record["calibration"]["frames"])
    random.Random(record["calibration_seed"]).shuffle(names)
    order = "\n".join(names) + "\n"
    assert hashlib.sha256(order.encode()).hexdigest() == record["calibration_order_sha256"]
