import pytest
import yaml

from xrayfb.config import FrameRange, load_config


def _write_config(tmp_path, **overrides):
    raw = tmp_path / "raw"
    for name in ("meas", "dark", "empty", "packed"):
        (raw / name).mkdir(parents=True, exist_ok=True)
    cfg = {
        "raw_root": str(raw),
        "output_root": str(tmp_path / "processed"),
        "cameras": [1, 2, 3],
        "folders": {"measurement": "meas", "dark": "dark", "empty": "empty", "packed": "packed"},
        "first_valid_frame": 1,
        "block_size": 100,
        "acquisition": {"vroi": {"start_line": 360, "stop_line": 1150}, "framerate_hz": 45},
        "frames": {"start": 1, "stop": None},
        "reference_frames": {"start": 20, "stop": 120},
    }
    cfg.update(overrides)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_block_size_and_first_valid_frame_are_read(tmp_path):
    cfg = load_config(_write_config(tmp_path))
    assert cfg.block_size == 100
    assert cfg.first_valid_frame == 1


def test_open_stop_resolves_to_last_frame_on_disk():
    assert FrameRange(start=1, stop=None).resolve(last_frame=8100) == range(1, 8101)
    assert FrameRange(start=1, stop=50).resolve(last_frame=8100) == range(1, 50)


@pytest.mark.parametrize("key", ["frames", "reference_frames"])
def test_range_starting_at_img_0_is_refused(tmp_path, key):
    with pytest.raises(ValueError, match="first_valid_frame"):
        load_config(_write_config(tmp_path, **{key: {"start": 0, "stop": 10}}))


def test_invalid_block_size_is_refused(tmp_path):
    with pytest.raises(ValueError, match="block_size"):
        load_config(_write_config(tmp_path, block_size=0))


def test_missing_parameter_is_an_error(tmp_path):
    path = _write_config(tmp_path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    del cfg["block_size"]
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(KeyError):
        load_config(path)


def test_acquisition_section_is_read(tmp_path):
    acq = load_config(_write_config(tmp_path)).acquisition
    assert (acq.start_line, acq.stop_line, acq.framerate_hz) == (360, 1150, 45.0)


@pytest.mark.parametrize("key", ["raw_root", "output_root"])
def test_relative_roots_are_refused(tmp_path, key):
    # "D:" (no backslash) is relative on Windows; a plain relative path behaves
    # the same way on every OS, so it stands in for it here.
    with pytest.raises(ValueError, match="absolute"):
        load_config(_write_config(tmp_path, **{key: "relative/folder"}))


def test_bare_windows_drive_is_not_absolute():
    from pathlib import PureWindowsPath

    assert not PureWindowsPath("D:").is_absolute()
    assert PureWindowsPath("D:\\").is_absolute()
