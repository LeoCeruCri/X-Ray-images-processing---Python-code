"""Synthetic tests of the artefact indicators and of the valid-segment logic.

A clean run is a smooth image with Gaussian detector noise and a slow global
fluctuation (standing in for the bed dynamics). Each failure type is injected
from a known frame; the detection must return that frame and flag nothing
before it.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml

from xrayfb import artifacts, settings
from xrayfb.io import FrameBlock

SHAPE = (40, 60)
N_FRAMES = 600
FIRST_FRAME = 1
BASE_COUNTS = 10000.0
NOISE_COUNTS = 100.0  # ~ sqrt(BASE_COUNTS), shot-noise scale
FLUCTUATION = 0.01  # relative amplitude of the global (bed) fluctuation
FLUCTUATION_PERIOD = 45  # frames (1 Hz at 45 Hz)
SATURATION = 16383.0
FAILURE_FRAME = 400

THRESHOLDS = artifacts.ArtifactThresholds(
    saturation_level=SATURATION,
    baseline_frames=range(FIRST_FRAME, FIRST_FRAME + 200),
    max_abs_robust_z=10.0,
    max_excess_fraction=1e-3,
    max_abs_row_z=20.0,
    min_row_change_ratio=0.2,
    margin_frames=45,
)


def clean_stack(seed=0, n_frames=N_FRAMES):
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    image = BASE_COUNTS * (1 + 0.2 * np.sin(cols / 10.0) + 0.1 * rows / SHAPE[0])
    t = np.arange(n_frames)
    modulation = 1 + FLUCTUATION * np.sin(2 * np.pi * t / FLUCTUATION_PERIOD)
    stack = image[None] * modulation[:, None, None]
    stack = stack + rng.normal(0, NOISE_COUNTS, size=stack.shape)
    return np.clip(stack, 1, None).astype(np.float32)


def blocks(stack, block_size, first=FIRST_FRAME):
    frames = np.arange(first, first + stack.shape[0])
    for i in range(0, stack.shape[0], block_size):
        yield FrameBlock(frames=frames[i : i + block_size], data=stack[i : i + block_size])


def detect(stack, block_size=50):
    ind = artifacts.run_indicators(blocks(stack, block_size), SATURATION)
    flags = artifacts.flag_frames(ind, THRESHOLDS)
    return ind, flags, artifacts.first_flagged_frame(ind["frame"], flags["any"])


def frame_index(frame):
    return frame - FIRST_FRAME


def test_clean_run_has_no_flags():
    _, flags, first = detect(clean_stack())
    assert first is None
    assert not flags["any"].any()


def test_indicators_do_not_depend_on_block_size():
    stack = clean_stack()
    ref = artifacts.run_indicators(blocks(stack, N_FRAMES), SATURATION)
    for size in (1, 7, 100):
        other = artifacts.run_indicators(blocks(stack, size), SATURATION)
        for name in ref:
            np.testing.assert_allclose(other[name], ref[name], rtol=1e-12, equal_nan=True)


def test_first_frame_has_no_difference_indicators():
    ind = artifacts.run_indicators(blocks(clean_stack(), 50), SATURATION)
    for name in ("mean_abs_diff", "max_row_jump", "max_col_jump"):
        assert np.isnan(ind[name][0]) and not np.isnan(ind[name][1:]).any()


def _frozen(stack):
    k = frame_index(FAILURE_FRAME)
    stack[k:] = stack[k - 1]  # detector stops updating
    return stack


def _dark_band(stack):
    stack[frame_index(FAILURE_FRAME) :, 10:16, :] = 0  # lines not read out
    return stack


def _shifted(stack):
    k = frame_index(FAILURE_FRAME)
    stack[k:] = np.roll(stack[k:], 5, axis=2)  # torn / misaligned frame
    return stack


def _saturated(stack):
    stack[frame_index(FAILURE_FRAME), :, :20] = SATURATION
    return stack


def _single_repeat(stack):
    k = frame_index(FAILURE_FRAME)
    stack[k] = stack[k - 1]  # one repeated frame only
    return stack


@pytest.mark.parametrize(
    "inject, expected_indicator",
    [
        (_frozen, "mean_abs_diff"),
        (_dark_band, "zero_fraction"),
        (_shifted, "max_col_jump"),
        (_single_repeat, "mean_abs_diff"),
    ],
)
def test_injected_failure_is_found_at_its_frame(inject, expected_indicator):
    _, flags, first = detect(inject(clean_stack()))
    assert first == FAILURE_FRAME
    assert not flags["any"][: frame_index(FAILURE_FRAME)].any()
    assert flags[expected_indicator][frame_index(FAILURE_FRAME)]


def test_saturation_is_reported_but_does_not_flag():
    # Only the saturated fraction changes: reported, but no frame flagged.
    ind = artifacts.run_indicators(blocks(clean_stack(), 50), SATURATION)
    ind["saturated_fraction"][frame_index(FAILURE_FRAME)] = 0.5
    flags = artifacts.flag_frames(ind, THRESHOLDS)
    assert flags["saturated_fraction"][frame_index(FAILURE_FRAME)]
    assert not flags["any"].any()


def test_isolated_artefacts_are_listed_as_runs():
    stack = clean_stack()
    for k in (100, 101, 102, 300):  # a 3-frame and a 1-frame spurious band
        stack[frame_index(k), 10:16, :] = 0
    ind, flags, _ = detect(stack)
    # The frame after a band is flagged too: its row means jump back.
    assert artifacts.flagged_ranges(ind["frame"], flags["any"]) == [(100, 103), (300, 301)]


def _bubbly_stack(seed=3):
    """Clean run plus moving local dips (bubbles), so that rows differ in time."""
    stack = clean_stack(seed=seed)
    rows, cols = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    for t in range(N_FRAMES):
        # Smooth path: a bubble moves a fraction of a pixel per frame.
        r0 = SHAPE[0] / 2 + 12 * np.sin(2 * np.pi * t / 97 + seed)
        c0 = SHAPE[1] / 2 + 25 * np.sin(2 * np.pi * t / 150)
        bubble = np.exp(-((rows - r0) ** 2 + (cols - c0) ** 2) / (2 * 4.0**2))
        stack[t] *= (1 - 0.3 * bubble).astype(np.float32)
    return stack


def test_band_from_another_frame_is_found_by_the_seam():
    # Rows 12-17 of the failure frame come from 37 frames earlier (content of
    # another instant), as in the bands seen in Plate7_30Lmin.
    stack = _bubbly_stack()
    k = frame_index(FAILURE_FRAME)
    stack[k, 12:18] = stack[k - 37, 12:18]
    _, flags, first = detect(stack)
    assert first == FAILURE_FRAME
    assert flags["row_seam"][k]
    assert not flags["any"][:k].any()


def test_band_copied_from_previous_frame_is_found_by_row_change():
    stack = _bubbly_stack()
    k = frame_index(FAILURE_FRAME)
    stack[k, 20:26] = stack[k - 1, 20:26]  # stale rows: no change at all
    _, flags, first = detect(stack)
    assert first == FAILURE_FRAME
    assert flags["row_change"][k]


def test_permanent_dead_rows_raise_no_alarm():
    stack = _bubbly_stack()
    stack[:, :3] = 0  # dead rows at the top of every frame, as in the detector
    _, _, first = detect(stack)
    assert first is None


def test_non_consecutive_frames_are_refused():
    stack = clean_stack(n_frames=10)
    gap = [
        FrameBlock(frames=np.arange(1, 6), data=stack[:5]),
        FrameBlock(frames=np.arange(7, 12), data=stack[5:]),
    ]
    with pytest.raises(ValueError, match="consecutive"):
        artifacts.run_indicators(gap, SATURATION)


def test_robust_z_of_known_values():
    baseline = np.array([1.0, 2.0, 3.0, 4.0, 5.0])  # median 3, MAD 1
    z = artifacts.robust_z(np.array([3.0, 3.0 + 1.4826 * 2]), baseline)
    np.testing.assert_allclose(z, [0.0, 2.0])
    flat = artifacts.robust_z(np.array([0.0, 0.5]), np.zeros(4))  # zero spread
    assert flat[0] == 0.0 and np.isinf(flat[1])


def test_baseline_outside_the_run_raises():
    ind = artifacts.run_indicators(blocks(clean_stack(n_frames=20), 10, first=5000), SATURATION)
    with pytest.raises(ValueError, match="baseline"):
        artifacts.flag_frames(ind, THRESHOLDS)


def test_valid_stop_takes_the_earliest_camera_minus_margin():
    assert artifacts.valid_stop([None, 5000, 4800], margin_frames=45) == 4755
    assert artifacts.valid_stop([None, None, None], margin_frames=45) is None


def test_lag_of_a_shifted_series_is_recovered():
    rng = np.random.default_rng(1)
    a = rng.normal(size=2000)
    b = np.roll(a, 3)  # b[n + 3] = a[n]
    lag, r = artifacts.estimate_lag(a, b, max_lag=10)
    assert lag == 3 and r > 0.99


def test_lost_frames_show_as_a_lag_change():
    # Camera B loses 7 frames at index 1000 and the numbering closes the gap,
    # as in Plate7_30Lmin: the lag is 0 before the loss and -7 after it.
    rng = np.random.default_rng(2)
    signal = np.convolve(rng.normal(size=3100), np.ones(5) / 5, mode="same")
    a = signal[:3000]
    b = np.concatenate([signal[:1000], signal[1007:3007]])
    lags = [lag for _, lag, _ in artifacts.windowed_lag(a, b, window=500, max_lag=20)]
    assert lags[:2] == [0, 0]
    assert lags[2:] == [-7, -7, -7, -7]


def test_constant_series_has_no_lag():
    lag, r = artifacts.estimate_lag(np.ones(100), np.arange(100.0), max_lag=5)
    assert lag is None and np.isnan(r)


def test_csv_is_refused_inside_raw_root(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(PermissionError):
        artifacts.write_indicators_csv(raw / "x.csv", {"frame": np.arange(3)}, raw_root=raw)
    out = tmp_path / "out" / "x.csv"
    artifacts.write_indicators_csv(out, {"frame": np.arange(3), "f": np.ones(3)}, raw_root=raw)
    assert out.read_text(encoding="utf-8").splitlines()[:2] == ["frame,f", "0,1"]


# Settings sample adapted to the synthetic images: SHAPE[0] rows, N_FRAMES frames.
SETTINGS_TEXT = (
    (Path(__file__).parent / "fixtures" / "settings_run_8100.txt")
    .read_bytes()
    .decode("utf-8")
    .replace("StopLine1:\t1150", f"StopLine1:\t{360 + SHAPE[0]}")
)


def _settings_text(n_frames):
    return SETTINGS_TEXT.replace("Frames:    \t8100", f"Frames:    \t{n_frames}")


def _run_script(tmp_path, monkeypatch, capsys, last_frame_cam2=N_FRAMES):
    """Three cameras on disk; camera 2 freezes at FAILURE_FRAME and keeps only
    ``last_frame_cam2`` frames (fewer than announced = lost frames)."""
    sys.path.insert(0, "scripts")
    import artifact_indicators

    raw = tmp_path / "raw"
    for cam in (1, 2, 3):
        folder = raw / "meas" / f"camera {cam}"
        folder.mkdir(parents=True)
        stack = clean_stack(seed=cam)
        if cam == 2:
            stack = _frozen(stack)[: last_frame_cam2 - FIRST_FRAME + 1]
        (folder / "img_0.tif").write_bytes(b"leftover")  # must never be read
        for i, img in enumerate(stack):
            tifffile.imwrite(folder / f"img_{FIRST_FRAME + i}.tif", img.astype(np.uint16))
    (raw / "meas" / settings.SETTINGS_FILENAME).write_bytes(_settings_text(N_FRAMES).encode())
    for name in ("dark", "empty", "packed"):
        for cam in (1, 2, 3):
            folder = raw / name / f"camera {cam}"
            folder.mkdir(parents=True)
            for n in range(FIRST_FRAME, FIRST_FRAME + 3):
                tifffile.imwrite(folder / f"img_{n}.tif", np.ones(SHAPE, np.uint16))
        (raw / name / settings.SETTINGS_FILENAME).write_bytes(_settings_text(3).encode())
    cfg = {
        "raw_root": str(raw),
        "output_root": str(tmp_path / "processed"),
        "cameras": [1, 2, 3],
        "folders": {"measurement": "meas", "dark": "dark", "empty": "empty", "packed": "packed"},
        "first_valid_frame": FIRST_FRAME,
        "block_size": 64,
        "acquisition": {
            "vroi": {"start_line": 360, "stop_line": 360 + SHAPE[0]},
            "framerate_hz": 45,
        },
        "frames": {"start": FIRST_FRAME, "stop": None},
        "reference_frames": {"start": FIRST_FRAME, "stop": 10},
        "artifacts": {
            "saturation_level": SATURATION,
            "baseline_frames": {"start": FIRST_FRAME, "stop": FIRST_FRAME + 200},
            "max_abs_robust_z": THRESHOLDS.max_abs_robust_z,
            "max_excess_fraction": THRESHOLDS.max_excess_fraction,
            "max_abs_row_z": THRESHOLDS.max_abs_row_z,
            "min_row_change_ratio": THRESHOLDS.min_row_change_ratio,
            "margin_frames": THRESHOLDS.margin_frames,
            "lag_window_frames": 150,
            "max_lag_frames": 10,
        },
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["artifact_indicators.py", str(path)])
    artifact_indicators.main()
    return capsys.readouterr().out, tmp_path / "processed" / "meas"


def test_script_on_incomplete_run_truncates(tmp_path, monkeypatch, capsys):
    out, out_dir = _run_script(tmp_path, monkeypatch, capsys, last_frame_cam2=550)
    assert out.startswith("Folder")  # run checks printed first
    assert "INCOMPLETE" in out
    assert f"camera 3: {N_FRAMES}/{N_FRAMES} frames" in out  # progress reaches the end
    expected_stop = FAILURE_FRAME - THRESHOLDS.margin_frames
    assert f"Incomplete run. Valid in every camera: frames < {expected_stop}" in out
    lines = (out_dir / "camera 2" / "frame_indicators.csv").read_text(encoding="utf-8")
    assert len(lines.splitlines()) == 550 + 1


def test_script_on_complete_run_excludes_frames(tmp_path, monkeypatch, capsys):
    out, out_dir = _run_script(tmp_path, monkeypatch, capsys)
    assert "Complete run: no truncation." in out
    rows = (out_dir / "flagged_frames.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "frame,camera_1,camera_2,camera_3"
    assert rows[1] == f"{FAILURE_FRAME},0,1,0"  # frozen camera 2 from FAILURE_FRAME on


def test_flagged_table_marks_cameras():
    table = artifacts.flagged_table({1: np.array([5, 9]), 2: np.array([9]), 3: np.array([])})
    np.testing.assert_array_equal(table["frame"], [5, 9])
    np.testing.assert_array_equal(table["camera_1"], [1, 1])
    np.testing.assert_array_equal(table["camera_2"], [0, 1])
    np.testing.assert_array_equal(table["camera_3"], [0, 0])
