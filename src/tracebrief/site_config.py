"""Site configuration of the overnight scan: the NVR export folder, its cameras and the scan window.

A site file (config/site.example.json) names the folder the NVR exports to, a display name and an
optional zone for each camera, rules that read the camera and the recording start from a file's
path, the scan window, the sampling rate and when drafts are written. identify() places one file:
camera and start from the first rule that matches its path; when no rule gives a start, the
container's creation_time, then the file's modification time minus its duration. The record says
which source was used. A camera may also carry a floor calibration ("ground", ground.check_block):
4 or more floor points clicked in web/tools/calibrate.html, which lets the morning list show an
approximate distance, closing speed and time to contact. A camera may also carry ignore zones
("ignore", ignore_zones.check): polygons on its image, each with a label and the classes it applies
to, where detections are dropped before the pair rule. They are a site decision by the supervisor,
drawn in web/tools/ignore.html or accepted from a "never moved all night" suggestion; and ignore objects
("ignore_objects", ignore_zones.check_objects): remembered detector boxes of fixed things, where only a
detection matching the box is dropped. set_ignore() writes both back to the site file. "decode_workers" (default 1)
is how many recordings the UGen300 scan decodes at once during its detection phase (scan.Scanner.detect_concurrently);
the host CPU scan ignores it. "decode" and "hwaccel" (default "auto" for both) leave the decoding of each recording to
sampling.choose_decoder (keyframe-only software for H.264 with keyframes within the sampling interval, else the hardware
decoder when it works); "decode": "keyframes" or "all" and "hwaccel": "off" or a method force a path for every file.
Standard library only, like the server.
"""
from __future__ import annotations

from datetime import date, datetime, time as clock, timedelta, timezone
import json
from pathlib import Path
import re

import os
import threading
import uuid

from . import ground, ignore_zones

VIDEO_SUFFIXES = (".mp4", ".mkv", ".avi", ".mov", ".ts")
DRAFTS = ("on-open", "overnight")
DECODE = ("auto", "keyframes", "all")
HWACCEL = ("auto", "off", "vaapi", "qsv", "d3d11va")
# Common NVR export names; a site file can replace them. Searched in order on the path relative to
# the watch folder (forward slashes). Separators inside dates and times are ignored.
DEFAULT_RULES = [
    # CAM01_20261104_220000.mp4, ch01_20261104220000_20261104230000.mp4, Dock-East-20261104-220000.mkv
    {"name": "camera_date_time", "pattern": r"(?:^|/)(?P<camera>[^/]+?)[_-](?P<date>\d{8})[_-]?(?P<time>\d{6})[^/]*$"},
    # CAM03/20261104/231000.mp4, CAM03/2026-11-04/23-10-00.mp4
    {"name": "camera/date/time", "pattern": r"(?:^|/)(?P<camera>[^/]+)/(?P<date>\d{4}-?\d{2}-?\d{2})/(?P<time>\d{2}[-.:]?\d{2}[-.:]?\d{2})[^/]*$"},
    # CAM04/anything.mp4: the camera from the folder, the start from the file
    {"name": "camera folder", "pattern": r"^(?P<camera>[^/]+)/"},
]
DEFAULTS = {"sample_fps": 1.0, "drafts": "on-open", "stable_seconds": 30, "poll_seconds": 30,
            "decode": "auto", "hwaccel": "auto", "decode_threads": 2, "decode_workers": 1, "search_profile": "fast"}
MAX_DECODE_WORKERS = 16


def parse_offset(value) -> timezone:
    """"+08:00", "-0530" or "Z" as a fixed offset; None is this machine's current local offset."""
    if value is None:
        return timezone(datetime.now().astimezone().utcoffset() or timedelta(0))
    text = str(value).strip()
    if text == "Z":
        return timezone.utc
    match = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", text)
    if not match or int(match[2]) > 23 or int(match[3]) > 59:
        raise ValueError(f"utc_offset must look like +08:00, not {value!r}")
    delta = timedelta(hours=int(match[2]), minutes=int(match[3]))
    return timezone(-delta if match[1] == "-" else delta)


def parse_clock(value) -> clock:
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", str(value).strip())
    if not match or int(match[1]) > 23 or int(match[2]) > 59:
        raise ValueError(f"Scan window times must look like 18:00, not {value!r}")
    return clock(int(match[1]), int(match[2]))


def load(path) -> dict:
    """Read and check a site file; relative folders are taken from the file's folder."""
    path = Path(path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("A site file holds one JSON object")
    site = {**DEFAULTS, **raw}
    if not site.get("watch"):
        raise ValueError("The site file must name the watch folder (\"watch\")")
    watch = Path(site["watch"]).expanduser()
    # A Windows drive path (D:/NVR/export) is kept as written, also when the file is read on another system.
    absolute = watch.is_absolute() or re.match(r"^[A-Za-z]:[\\/]", str(site["watch"]))
    site["watch"] = str(watch if absolute else (path.parent / watch).resolve())
    site["id"] = re.sub(r"[^A-Za-z0-9_-]+", "-", str(site.get("id") or path.stem)).strip("-") or "site"
    site["name"] = str(site.get("name") or site["id"])
    site["file"] = str(path)
    site["timezone"] = parse_offset(site.get("utc_offset"))
    site["sample_fps"] = float(site["sample_fps"])
    if not 0 < site["sample_fps"] <= 30:
        raise ValueError("sample_fps must be above 0 and at most 30")
    for key, allowed in (("drafts", DRAFTS), ("decode", DECODE), ("hwaccel", HWACCEL)):
        if site[key] not in allowed:
            raise ValueError(f"{key} must be one of {', '.join(allowed)}, not {site[key]!r}")
    for key in ("stable_seconds", "poll_seconds", "decode_threads"):
        site[key] = float(site[key]) if key != "decode_threads" else int(site[key])
        if site[key] < 0:
            raise ValueError(f"{key} must not be negative")
    workers = site["decode_workers"]
    if isinstance(workers, bool) or not isinstance(workers, (int, float)) or workers != int(workers) or not 1 <= workers <= MAX_DECODE_WORKERS:
        raise ValueError(f"decode_workers must be a whole number from 1 to {MAX_DECODE_WORKERS}, not {workers!r}")
    site["decode_workers"] = int(workers)
    cameras = site.get("cameras") or {}
    if not isinstance(cameras, dict):
        raise ValueError("cameras maps a camera ID to {\"name\": ..., \"zone\": ...}")
    site["cameras"] = {str(key): ({"name": value} if isinstance(value, str) else dict(value or {})) for key, value in cameras.items()}
    for key, entry in site["cameras"].items():
        if entry.get("ground") is not None:
            entry["ground"] = ground.check_block(entry["ground"], f"cameras.{key}.ground")
        entry["ignore"] = ignore_zones.check(entry.get("ignore"), f"cameras.{key}.ignore")
        entry["ignore_objects"] = ignore_zones.check_objects(entry.get("ignore_objects"), f"cameras.{key}.ignore_objects")
    rules = site.get("rules") or DEFAULT_RULES
    site["rules"] = [{"name": rule.get("name", rule["pattern"]), "pattern": rule["pattern"], "regex": re.compile(rule["pattern"])}
                     for rule in rules]
    window = site.get("window")
    site["window"] = None if not window else {"start": parse_clock(window["start"]), "end": parse_clock(window["end"])}
    return site


def public(site: dict, discovered=()) -> dict:
    """The site as the API shows it: no compiled patterns, times as text."""
    window = site.get("window")
    cameras = site["cameras"]
    return {"id": site["id"], "name": site["name"], "watch": site["watch"], "sample_fps": site["sample_fps"],
            "drafts": site["drafts"], "utc_offset": offset_text(site["timezone"]),
            "window": {k: v.strftime("%H:%M") for k, v in window.items()} if window else None,
            "cameras": {key: {**camera(site, key), "calibrated": calibrated(site, key),
                              "ignore": cameras.get(key, {}).get("ignore") or [],
                              "ignore_objects": cameras.get(key, {}).get("ignore_objects") or []}
                        for key in dict.fromkeys((*cameras, *discovered))}}


# One change to a site file at a time: each request reads the file, changes one camera and writes it back.
WRITE_LOCK = threading.RLock()


def set_ignore(path, camera_id: str, zones, objects=None) -> dict:
    """Write one camera's ignore zones (and, when given, its ignore objects) into the site file (the supervisor's
    decision) and return the site read again.

    Only cameras.<id>.ignore and, when objects is not None, cameras.<id>.ignore_objects change; every other
    part of the file is kept as written. Both are checked first, and the file is replaced in one step, so a
    refused change leaves it as it was.
    """
    with WRITE_LOCK:
        return write_ignore(Path(path).resolve(), camera_id, zones, objects)


def write_ignore(path: Path, camera_id: str, zones, objects) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("A site file holds one JSON object")
    camera_id = str(camera_id or "").strip()
    if not camera_id or len(camera_id) > 120:
        raise ValueError("Name the camera the zones are for")
    zones = ignore_zones.check(zones, f"cameras.{camera_id}.ignore")
    if objects is not None:
        objects = ignore_zones.check_objects(objects, f"cameras.{camera_id}.ignore_objects")
    cameras = raw.get("cameras") if isinstance(raw.get("cameras"), dict) else {}
    entry = cameras.get(camera_id)
    entry = {"name": entry} if isinstance(entry, str) else dict(entry or {})
    if zones:
        entry["ignore"] = zones
    else:
        entry.pop("ignore", None)
    if objects:
        entry["ignore_objects"] = objects
    elif objects is not None:
        entry.pop("ignore_objects", None)
    raw["cameras"] = {**cameras, camera_id: entry}
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        load(tmp)  # the whole file must still load
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)
    return load(path)


def offset_text(zone: timezone) -> str:
    minutes = int(zone.utcoffset(None).total_seconds() // 60)
    return f"{'+' if minutes >= 0 else '-'}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}"


def camera(site: dict, camera_id: str) -> dict:
    """Display name and zone of a camera; an unlisted camera is shown by its ID."""
    entry = site["cameras"].get(camera_id, {})
    return {"id": camera_id, "name": str(entry.get("name") or camera_id), "zone": entry.get("zone")}


def calibrated(site: dict, camera_id: str) -> bool:
    """Whether a camera has a floor calibration, so its candidates can show an approximate distance."""
    return bool(site["cameras"].get(camera_id, {}).get("ground"))


def wall_time(groups: dict, zone: timezone) -> datetime | None:
    """A start time from a rule's named groups, or None when the rule gives none or an impossible one."""
    digits = {key: re.sub(r"\D", "", groups.get(key) or "") for key in ("date", "time")}
    try:
        if len(digits["date"]) == 8 and len(digits["time"]) == 6:
            value = datetime.strptime(digits["date"] + digits["time"], "%Y%m%d%H%M%S")
        elif all(groups.get(k) for k in ("year", "month", "day", "hour", "minute")):
            value = datetime(int(groups["year"]), int(groups["month"]), int(groups["day"]), int(groups["hour"]),
                             int(groups["minute"]), int(groups.get("second") or 0))
        else:
            return None
    except ValueError:
        return None
    return value.replace(tzinfo=zone)


def parse_creation_time(value) -> datetime | None:
    """ffprobe's creation_time ("2026-11-04T14:00:00.000000Z"); Python 3.10's fromisoformat cannot read the Z."""
    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})(?:\.\d+)?(Z|[+-]\d{2}:?\d{2})?", str(value or "").strip())
    if not match:
        return None
    try:
        value = datetime(*(int(match[i]) for i in range(1, 7)))
    except ValueError:
        return None
    if value.year < 2000:  # an unset MP4 clock reads 1904 or 1970
        return None
    return value.replace(tzinfo=parse_offset(match[7] or "Z"))


def identify(relative: str, site: dict, info: dict | None, mtime: float) -> dict:
    """Camera, display name, zone, start time and its source for one file under the watch folder.

    relative: the path under the watch folder with forward slashes; info: sampling.probe() of the
    file (duration and creation_time), or None; mtime: the file's modification time (epoch seconds).
    """
    zone = site["timezone"]
    duration = float((info or {}).get("duration") or 0) or None
    matches = [(rule["name"], match.groupdict()) for rule in site["rules"] for match in [rule["regex"].search(relative)] if match]
    # The first rule that gives a start time decides; otherwise the first rule that names a camera.
    timed = next(((name, groups, wall_time(groups, zone)) for name, groups in matches if wall_time(groups, zone)), None)
    named = next(((name, groups) for name, groups in matches if groups.get("camera")), None)
    rule, groups = (timed[0], timed[1]) if timed else named or (None, {})
    created = parse_creation_time((info or {}).get("creation_time"))
    if timed:
        start, source = timed[2], "filename"
    elif created:
        start, source = created.astimezone(zone), "creation_time"
    else:
        # The modification time is when the export finished writing: the end of the recording.
        start, source = datetime.fromtimestamp(mtime, zone) - timedelta(seconds=duration or 0), "modified_time"
    camera_id = (groups.get("camera") or (named[1]["camera"] if named else None)
                 or (relative.split("/")[0] if "/" in relative else "unassigned"))
    shown = camera(site, camera_id)
    return {"camera": camera_id, "camera_name": shown["name"], "camera_zone": shown["zone"], "start": start.isoformat(),
            "start_source": source, "rule": rule, "duration": duration, "night": night_of(start, duration, site.get("window"))}


def night_of(start: datetime, duration: float | None, window: dict | None) -> str | None:
    """The night (the date the scan window opens) this recording belongs to; None outside the window.

    A recording belongs to a night when any part of it falls inside that night's window. Without a
    window every recording belongs to its calendar day.
    """
    if window is None:
        return start.date().isoformat()
    end = start + timedelta(seconds=duration or 0)
    wraps = window["end"] <= window["start"]  # 18:00-07:00 ends the next morning; 00:00-00:00 is a whole day
    for day in (start.date() - timedelta(days=1), start.date()):
        opens = datetime.combine(day, window["start"], start.tzinfo)
        closes = datetime.combine(day + timedelta(days=1) if wraps else day, window["end"], start.tzinfo)
        if start < closes and (end > opens or start >= opens):
            return day.isoformat()
    return None


def window_hours(window: dict | None) -> list[int]:
    """The clock hours of the scan window, in order (18, 19, ..., 6), for the camera-by-hour grid."""
    if window is None:
        return list(range(24))
    first, last = window["start"].hour, window["end"].hour if window["end"].minute == 0 else window["end"].hour + 1
    count = (last - first) % 24 or 24
    return [(first + i) % 24 for i in range(count)]


def night_date(value: str) -> date:
    return date.fromisoformat(value)
