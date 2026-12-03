"""Site files of the overnight scan: camera and start time from NVR names, fallbacks, the scan window and nights."""
from datetime import datetime, timedelta, timezone
import json

import pytest

from tracebrief import site_config

PLUS8 = timezone(timedelta(hours=8))


def site(tmp_path, **overrides):
    path = tmp_path / "site.json"
    path.write_text(json.dumps({"watch": "nvr", "utc_offset": "+08:00", "window": {"start": "18:00", "end": "07:00"},
                                "cameras": {"CAM01": {"name": "Dock 1 east", "zone": "Loading dock"}, "CAM02": "Aisle 3"},
                                **overrides}), encoding="utf-8")
    return site_config.load(path)


def test_a_powershell_site_file_with_a_bom_can_be_loaded_and_edited(tmp_path):
    path = tmp_path / "site.json"
    path.write_text('{"watch": "nvr", "cameras": {"CAM01": "卸貨區"}}', encoding="utf-8-sig")

    assert site_config.load(path)["cameras"]["CAM01"]["name"] == "卸貨區"
    assert site_config.set_ignore(path, "CAM01", [])["cameras"]["CAM01"]["name"] == "卸貨區"


@pytest.mark.parametrize("relative, camera, start, rule", [
    ("CAM01_20261104_221500.mp4", "CAM01", "2026-11-04T22:15:00+08:00", "camera_date_time"),
    ("exports/CAM01_20261104_221500.mp4", "CAM01", "2026-11-04T22:15:00+08:00", "camera_date_time"),
    ("ch01_20261105020000_20261105030000.mp4", "ch01", "2026-11-05T02:00:00+08:00", "camera_date_time"),
    ("Dock-East-20261104-230000.mkv", "Dock-East", "2026-11-04T23:00:00+08:00", "camera_date_time"),
    ("CAM03/20261104/231000.mp4", "CAM03", "2026-11-04T23:10:00+08:00", "camera/date/time"),
    ("CAM03/2026-11-05/01-30-00.mp4", "CAM03", "2026-11-05T01:30:00+08:00", "camera/date/time"),
])
def test_common_nvr_names_give_camera_and_start(tmp_path, relative, camera, start, rule):
    placed = site_config.identify(relative, site(tmp_path), {"duration": 600}, 0)
    assert (placed["camera"], placed["start"], placed["start_source"], placed["rule"]) == (camera, start, "filename", rule)
    assert placed["night"] == "2026-11-04"


def test_display_name_and_zone_come_from_the_site_file(tmp_path):
    config = site(tmp_path)
    assert site_config.identify("CAM01_20261104_221500.mp4", config, None, 0)["camera_name"] == "Dock 1 east"
    placed = site_config.identify("CAM02_20261104_221500.mp4", config, None, 0)
    assert (placed["camera_name"], placed["camera_zone"]) == ("Aisle 3", None)
    assert site_config.identify("CAM09_20261104_221500.mp4", config, None, 0)["camera_name"] == "CAM09"  # unlisted: its ID


def test_without_a_time_in_the_name_the_container_creation_time_is_used(tmp_path):
    placed = site_config.identify("CAM04/export-1.mp4", site(tmp_path), {"duration": 30, "creation_time": "2026-11-04T16:20:00.000000Z"}, 0)
    assert (placed["camera"], placed["start"], placed["start_source"]) == ("CAM04", "2026-11-05T00:20:00+08:00", "creation_time")
    assert placed["night"] == "2026-11-04"


@pytest.mark.parametrize("creation_time", [None, "", "1904-01-01T00:00:00.000000Z", "1970-01-01T00:00:00.000000Z", "garbage"])
def test_then_the_modification_time_minus_the_duration(tmp_path, creation_time):
    end = datetime(2026, 11, 5, 6, 30, 10, tzinfo=PLUS8).timestamp()
    placed = site_config.identify("CAM04/export-2.mp4", site(tmp_path), {"duration": 10, "creation_time": creation_time}, end)
    assert (placed["start"], placed["start_source"]) == ("2026-11-05T06:30:00+08:00", "modified_time")


def test_a_rule_that_names_only_a_camera_keeps_it_when_another_rule_gives_the_time(tmp_path):
    rules = [{"name": "folder", "pattern": r"^(?P<camera>[^/]+)/"}, {"name": "stamp", "pattern": r"(?P<date>\d{8})T(?P<time>\d{6})"}]
    placed = site_config.identify("CAM07/rec-20261104T201500.mp4", site(tmp_path, rules=rules), None, 0)
    assert (placed["camera"], placed["start"], placed["rule"]) == ("CAM07", "2026-11-04T20:15:00+08:00", "stamp")


def test_impossible_dates_in_names_fall_back(tmp_path):
    placed = site_config.identify("CAM01_20261340_256100.mp4", site(tmp_path), {"duration": 5}, 0)
    assert placed["start_source"] == "modified_time" and placed["camera"] == "CAM01"


@pytest.mark.parametrize("start, duration, night", [
    ("2026-11-04T18:00:00", 60, "2026-11-04"),    # the window opens
    ("2026-11-04T23:59:00", 600, "2026-11-04"),   # across midnight
    ("2026-11-05T06:59:00", 60, "2026-11-04"),    # last minute of the night
    ("2026-11-05T07:00:00", 60, None),            # the window has closed
    ("2026-11-04T12:30:00", 60, None),            # midday
    ("2026-11-04T17:30:00", 3600, "2026-11-04"),  # starts before, runs into the window
    ("2026-11-04T06:30:00", 600, "2026-11-03"),   # the morning belongs to the night before
])
def test_nights_follow_the_scan_window(start, duration, night):
    window = {"start": site_config.parse_clock("18:00"), "end": site_config.parse_clock("07:00")}
    assert site_config.night_of(datetime.fromisoformat(start).replace(tzinfo=PLUS8), duration, window) == night


def test_without_a_window_each_recording_belongs_to_its_day():
    assert site_config.night_of(datetime(2026, 11, 5, 3, 0, tzinfo=PLUS8), 60, None) == "2026-11-05"


def test_a_daytime_window_does_not_wrap():
    window = {"start": site_config.parse_clock("08:00"), "end": site_config.parse_clock("17:00")}
    assert site_config.night_of(datetime(2026, 11, 4, 9, 0, tzinfo=PLUS8), 60, window) == "2026-11-04"
    assert site_config.night_of(datetime(2026, 11, 4, 20, 0, tzinfo=PLUS8), 60, window) is None
    assert site_config.window_hours(window) == list(range(8, 17))


def test_window_hours_run_across_midnight():
    window = {"start": site_config.parse_clock("18:00"), "end": site_config.parse_clock("07:30")}
    assert site_config.window_hours(window) == [18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7]
    assert site_config.window_hours(None) == list(range(24))


def test_defaults_relative_watch_folder_and_public_view(tmp_path):
    config = site(tmp_path)
    assert config["watch"] == str((tmp_path / "nvr").resolve())
    assert (config["sample_fps"], config["drafts"], config["decode"], config["hwaccel"], config["search_profile"]) == (1.0, "on-open", "auto", "auto", "fast")
    assert config["decode_workers"] == 1 and site(tmp_path, decode_workers=4.0)["decode_workers"] == 4
    shown = site_config.public(config)
    assert shown["utc_offset"] == "+08:00" and shown["window"] == {"start": "18:00", "end": "07:00"}
    json.dumps(shown)  # no compiled patterns or time objects


@pytest.mark.parametrize("overrides, message", [
    ({"watch": ""}, "watch folder"), ({"sample_fps": 0}, "sample_fps"), ({"drafts": "later"}, "drafts"),
    ({"decode": "fast"}, "decode"), ({"hwaccel": "vulkan"}, "hwaccel"), ({"utc_offset": "8"}, "utc_offset"),
    ({"window": {"start": "25:00", "end": "07:00"}}, "window"), ({"stable_seconds": -1}, "stable_seconds"),
    ({"decode_workers": 0}, "decode_workers"), ({"decode_workers": 17}, "decode_workers"), ({"decode_workers": 1.5}, "decode_workers"),
    ({"decode_workers": "4"}, "decode_workers"),
])
def test_invalid_site_files_are_refused(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        site(tmp_path, **overrides)


def test_offsets_and_creation_times_parse_on_python_310():
    assert site_config.parse_offset("-05:30").utcoffset(None) == -timedelta(hours=5, minutes=30)
    assert site_config.parse_offset("Z") == timezone.utc
    assert site_config.parse_creation_time("2026-11-04T16:20:00Z") == datetime(2026, 11, 4, 16, 20, tzinfo=timezone.utc)
    assert site_config.parse_creation_time("2026-11-04 16:20:00+0800").utcoffset() == timedelta(hours=8)
