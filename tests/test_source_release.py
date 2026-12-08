"""The source release carries what it needs to rebuild docs/FACTS.md, and the public v5 build inputs ship as
portable source-release evidence."""
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_source_release as release  # noqa: E402

# Runs scripts/build_facts.py's collect() in a child interpreter with an audit hook on "open" (audit hooks
# cannot be removed, so not in the test process) and prints every file under the root that it opened.
OPENED_BY_FACTS = r"""
import json, os, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
sys.dont_write_bytecode = True
sys.path.insert(0, str(root / "scripts"))
import build_facts
opened = set()
def hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        opened.add(Path(os.fsdecode(args[0])).resolve())
sys.addaudithook(hook)
build_facts.collect(root, tests=0)
print(json.dumps(sorted(p.relative_to(root).as_posix() for p in opened if root in p.parents and p.is_file())))
"""


def released():
    return {path.relative_to(ROOT).as_posix() for path in release.release_files()}


def test_the_release_holds_every_file_the_facts_build_reads():
    process = subprocess.run([sys.executable, "-c", OPENED_BY_FACTS, str(ROOT)], capture_output=True, text=True,
                             encoding="utf-8", timeout=300)
    assert process.returncode == 0, process.stderr[-2000:]
    opened = [name for name in json.loads(process.stdout) if "__pycache__" not in name]
    assert len(opened) > 100, f"the audit hook saw only {len(opened)} files"
    missing = sorted(set(opened) - released())
    assert missing == [], f"scripts/build_facts.py reads files the source release leaves out: {missing}"


def test_the_release_holds_every_file_a_record_folder_lists():
    files = released()
    missing = []
    for manifest in sorted((ROOT / "data" / "evaluation").rglob("COPY_MANIFEST.json")):
        listed = json.loads(manifest.read_text(encoding="utf-8")).get("files")
        if isinstance(listed, dict):  # {path relative to the folder: what was changed in the copy}
            folder = manifest.parent.relative_to(ROOT).as_posix()
            missing += [f"{folder}/{name}" for name in listed if f"{folder}/{name}" not in files]
    assert missing == [], f"record folders list files the source release leaves out: {missing}"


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
