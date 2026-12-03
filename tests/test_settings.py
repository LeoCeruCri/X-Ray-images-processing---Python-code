"""Tests of the settings reader on the two real files and on synthetic runs."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import tifffile

from xrayfb import run_checks, settings
from xrayfb.settings import ExpectedAcquisition

DATA = Path(__file__).parent / "fixtures"
RUN_TEXT = (DATA / "settings_run_8100.txt").read_bytes().decode("utf-8")
REF_TEXT = (DATA / "settings_reference_1350.txt").read_bytes().decode("utf-8")
EXPECTED = ExpectedAcquisition(start_line=360, stop_line=1150, framerate_hz=45.0)


def test_sample_files_keep_crlf():
    assert "\r\n" in RUN_TEXT  # the parser must cope with Windows line endings


def test_real_run_file_is_parsed():
    s = settings.parse_settings(RUN_TEXT)
    assert s.timestamp == datetime(2026, 7, 27, 16, 23, 49)
    assert s.timestamp_raw == "20260727_162349_0"
    assert s.tube_kv == (120.0, 120.0, 120.0)
    assert s.tube_ma == (1.55, 1.55, 1.75)
    assert (s.start_line, s.stop_line, s.vroi_rows) == (360, 1150, 790)
    assert (s.n_frames, s.framerate_hz) == (8100, 45.0)


def test_real_reference_file_is_parsed():
    s = settings.parse_settings(REF_TEXT)
    assert s.n_frames == 1350
    assert s.timestamp == datetime(2026, 7, 27, 14, 13, 24)


def test_key_without_colon_is_kept():
    fields = settings.parse_lines(RUN_TEXT)
    assert fields["TriggerDelay"] == "4"  # no colon in the file
    assert fields["Frames"] == "8100"  # spaces before the tab


def test_unused_fields_do_not_matter():
    text = RUN_TEXT.replace("Mfc 1:  \t1.00 l/min", "Mfc 1:  \tgarbage")
    assert settings.parse_settings(text).n_frames == 8100


@pytest.mark.parametrize(
    "old, new, error",
    [
        ("Frames:    \t8100", "Frames:    \teight", ValueError),
        ("StopLine1:\t1150", "StopLine1:\t300", ValueError),
        ("Cam Mode: \tVROI", "Cam Mode: \tMAG0", ValueError),
        ("Framerate:\t45", "Speed:\t45", KeyError),
        ("TriggerDelay\t4", "TriggerDelay 4", ValueError),  # format change: no tab
        ("Tube 3 mA:\t1.75", "Tube 1 mA:\t1.75", ValueError),  # repeated key
    ],
)
def test_malformed_files_raise(old, new, error):
    assert old in RUN_TEXT
    with pytest.raises(error):
        settings.parse_settings(RUN_TEXT.replace(old, new))


def test_detector_check():
    s = settings.parse_settings(RUN_TEXT)
    settings.check_detector("run", s, EXPECTED)
    with pytest.raises(ValueError, match="framerate"):
        settings.check_detector("run", s, ExpectedAcquisition(360, 1150, 50.0))
    with pytest.raises(ValueError, match="VROI"):
        settings.check_detector("run", s, ExpectedAcquisition(370, 1130, 45.0))


def test_tube_check():
    run = settings.parse_settings(RUN_TEXT)
    settings.check_same_tubes("empty", settings.parse_settings(REF_TEXT), run)
    other = settings.parse_settings(RUN_TEXT.replace("Tube 3 mA:\t1.75", "Tube 3 mA:\t1.85"))
    with pytest.raises(ValueError, match="mA"):
        settings.check_same_tubes("empty", other, run)


def test_completeness():
    s = settings.parse_settings(RUN_TEXT)
    assert settings.is_complete(s, 8100)  # img_0 ... img_8100
    assert not settings.is_complete(s, 6348)  # Plate7_30Lmin-like
    with pytest.raises(ValueError):
        settings.is_complete(s, 8101)


# --- whole-run checks on synthetic folders ---------------------------------


class _Cfg:
    """Minimal stand-in for RunConfig."""

    def __init__(self, root, stop=None):
        self.measurement, self.dark = root / "meas", root / "dark"
        self.empty, self.packed = root / "empty", root / "packed"
        self.cameras = (1, 2)
        self.acquisition = EXPECTED
        self.first_valid_frame = 1

        class _Frames:
            pass

        self.frames = _Frames()
        self.frames.stop = stop


def _make_folder(folder, text, last_frames, rows=790, cols=4):
    for camera, last in last_frames.items():
        cam = folder / f"camera {camera}"
        cam.mkdir(parents=True)
        (cam / "img_0.tif").write_bytes(b"leftover")
        for n in range(1, last + 1):
            tifffile.imwrite(cam / f"img_{n}.tif", np.zeros((rows, cols), np.uint16))
    (folder / settings.SETTINGS_FILENAME).write_bytes(text.encode("utf-8"))


def _small(text, frames):
    return text.replace("Frames:    \t8100", f"Frames:    \t{frames}").replace(
        "Frames:    \t1350", f"Frames:    \t{frames}"
    )


def _make_run(root, meas_last=None, meas_text=None, rows=790):
    meas_last = meas_last or {1: 6, 2: 6}
    _make_folder(root / "meas", meas_text or _small(RUN_TEXT, 6), meas_last, rows=rows)
    for name in ("dark", "empty", "packed"):
        _make_folder(root / name, _small(REF_TEXT, 3), {1: 3, 2: 3})


def test_complete_run_passes(tmp_path):
    _make_run(tmp_path)
    reports = run_checks.verify_run(_Cfg(tmp_path))
    assert all(reports["measurement"].complete.values())
    run_checks.require_explicit_stop_if_incomplete(_Cfg(tmp_path), reports)
    assert "measurement" in run_checks.format_report(reports)


def test_wrong_image_height_is_refused(tmp_path):
    _make_run(tmp_path, rows=791)  # e.g. if StopLine1 were inclusive
    with pytest.raises(ValueError, match="rows"):
        run_checks.verify_run(_Cfg(tmp_path))


def test_reference_with_other_mA_is_refused(tmp_path):
    _make_run(tmp_path, meas_text=_small(RUN_TEXT, 6).replace("1.75", "1.85"))
    with pytest.raises(ValueError, match="empty"):
        run_checks.verify_run(_Cfg(tmp_path))


def test_incomplete_run_needs_explicit_stop(tmp_path):
    _make_run(tmp_path, meas_last={1: 6, 2: 4})  # camera 2 lost frames
    reports = run_checks.verify_run(_Cfg(tmp_path))
    assert reports["measurement"].complete == {1: True, 2: False}
    with pytest.raises(ValueError, match="frames.stop"):
        run_checks.require_explicit_stop_if_incomplete(_Cfg(tmp_path, stop=None), reports)
    run_checks.require_explicit_stop_if_incomplete(_Cfg(tmp_path, stop=4), reports)


@pytest.mark.parametrize("name", ["settings  data.txt", "Settings  data.txt"])
def test_settings_file_is_found_in_either_case(tmp_path, name):
    (tmp_path / name).write_bytes(RUN_TEXT.encode("utf-8"))
    (tmp_path / "camera 1").mkdir()
    assert settings.read_settings(tmp_path).n_frames == 8100


def test_name_with_one_space_is_not_accepted(tmp_path):
    (tmp_path / "settings data.txt").write_bytes(RUN_TEXT.encode("utf-8"))
    with pytest.raises(FileNotFoundError):
        settings.read_settings(tmp_path)


def test_two_settings_files_are_refused(tmp_path):
    (tmp_path / "settings  data.txt").write_bytes(RUN_TEXT.encode("utf-8"))
    (tmp_path / "Settings  data.txt").write_bytes(RUN_TEXT.encode("utf-8"))
    with pytest.raises(ValueError, match="Several"):
        settings.read_settings(tmp_path)
