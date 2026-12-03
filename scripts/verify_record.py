#!/usr/bin/env python3
"""Check an exported TraceBrief record (the JSON export) against its own hash chain.

Usage: python scripts/verify_record.py TraceBrief-<job-id>.json [--video clip.mp4] [--head SHA256] [--frames DIR]

Recomputes every entry's SHA-256 and link, the anchor (source video hash, detector, record header)
and each candidate's content against its last entry, then prints the result and the first link that
does not hold. --video also hashes a video file and compares it with the anchored source; --head
compares the chain's head with one kept elsewhere, such as the hash printed on the signed form.
--frames compares each candidate's evidence image hashes with the files in a folder (by default the
record's job folder in this machine's runtime, when it is there). A file holding NaN or Infinity,
which is not JSON and which TraceBrief never writes, does not verify.
Exit code 0 when the record verifies, 1 when it does not, 2 when the file cannot be read.
Standard library only; no network access is used.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tracebrief import record_chain, workers  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Verify the hash chain of an exported TraceBrief record")
    parser.add_argument("record", help="the JSON export of a review")
    parser.add_argument("--video", help="the source video, to compare its SHA-256 with the anchored one")
    parser.add_argument("--head", help="a head hash kept elsewhere (the signed form) to compare with the chain's head")
    parser.add_argument("--frames", help="the folder of the record's evidence images (the job's frames folder)")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        record = record_chain.loads(Path(args.record).read_text(encoding="utf-8"))
        video = workers.sha256(args.video) if args.video else None
    except record_chain.NotJSON as exc:
        print(f"Record {Path(args.record).name}: NOT verified. {exc}.")
        return 1
    except (OSError, ValueError) as exc:
        print(f"Cannot read {exc.filename if isinstance(exc, OSError) else args.record}: {exc}", file=sys.stderr)
        return 2
    report = record_chain.verify(record, video, args.head, *([args.frames] if args.frames else []))
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 1
    name = record.get("id", Path(args.record).name) if isinstance(record, dict) else Path(args.record).name
    if report["ok"]:
        extra = ((" The video matches the anchored source." if video else "") + (" The head matches." if args.head else "") +
                 (f" {report['images_checked']} evidence images match." if report["images_checked"] else ""))
        print(f"Record {name}: verified. {report['entries']} chain entries, {report['events']} candidates, "
              f"head {report['head']}.{extra}")
        return 0
    broken = report["broken"]
    where = f"entry {broken['entry']}" if broken["entry"] is not None else "the record"
    print(f"Record {name}: NOT verified. First broken link at {where}: {broken['reason']}")
    for problem in report["problems"][1:]:
        print(f"  also: {problem['reason']}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
