"""Synthetic tests of the validation statistics (xrayfb.validation)."""

import numpy as np
import pytest
import yaml
from test_frame_holdup import _example_holdup, _write_config

from xrayfb import frame_holdup as fh
from xrayfb import validation as val
from xrayfb.artifacts import write_indicators_csv
from xrayfb.config import load_config

BANDS = fh.HeightBands(start=10, width=10, count=3)  # columns 10-39
FPS = 45.0


def test_map_stats_inside_the_band_columns_only():
    rng = np.random.default_rng(4)
    mean = 1.0 + rng.normal(0.002, 0.01, (50, 60))
    mean[:, :10] = 5.0  # outside the bands (e.g. windbox): ignored
    mean[:, 40:] = -3.0
    mean[0:5, 10:40] = np.nan  # not analysed
    std = np.full((50, 60), 0.08)
    region = val.bed_region(mean.shape, BANDS)
    s = val.map_stats(mean, std, 1.0, region, n_frames=400)
    assert s.n_pixels == 45 * 30
    assert s.median == pytest.approx(0.002, abs=2e-3)
    assert s.spatial_std == pytest.approx(0.01, rel=0.15)
    assert s.p5 < s.median < s.p95
    assert s.frame_std == pytest.approx(0.08) and s.mean_std == pytest.approx(0.004)


def test_map_stats_without_pixels_is_refused():
    mean = np.full((5, 60), np.nan)
    with pytest.raises(ValueError, match="No analysed pixel"):
        val.map_stats(mean, mean, 0.0, val.bed_region(mean.shape, BANDS), 10)


def _table(n=8100, drift_per_min=(0.0, 0.002, -0.001), offset=(0.0, 0.01, 0.0), noise=0.002):
    rng = np.random.default_rng(5)
    frames = np.arange(1, n + 1)
    t = frames / FPS
    table = {"frame": frames, "t_s": t, "excluded": np.zeros(n, int)}
    for lab, d, o in zip(BANDS.labels(), drift_per_min, offset, strict=True):
        table[lab] = 1.0 + o + d * t / 60.0 + rng.normal(0, noise, n)
    return table


def test_band_stats_recover_offset_noise_and_drift():
    table = _table()
    table["excluded"][100:110] = 1
    for lab in BANDS.labels():
        table[lab][100:110] = np.nan  # excluded frames hold NaN
    b = val.band_stats(table, BANDS.labels(), expected=1.0)
    assert b.n_frames == 8090
    # slope uncertainty ~ 0.002 / (0.87 min x sqrt(8090)) ~ 3e-5 per min
    np.testing.assert_allclose(b.drift_per_min, [0.0, 0.002, -0.001], atol=1.5e-4)
    # The std over frames includes the drift: (d x 3 min)^2 / 12 adds to the noise.
    expected_noise = np.sqrt(0.002**2 + (np.array([0.0, 0.002, -0.001]) * 3.0) ** 2 / 12)
    np.testing.assert_allclose(b.noise, expected_noise, rtol=0.05)
    # deviation = offset + drift x mean time (1.5 min for 8100 frames at 45 Hz)
    np.testing.assert_allclose(b.deviation, [0.0, 0.013, -0.0015], atol=1e-4)


def test_band_without_data_gives_nan():
    table = _table(n=50)
    table[BANDS.labels()[1]][:] = np.nan
    b = val.band_stats(table, BANDS.labels(), expected=1.0)
    assert np.isnan(b.deviation[1]) and np.isnan(b.drift_per_min[1])
    assert np.isfinite(b.deviation[[0, 2]]).all()


def test_band_table_round_trip(tmp_path):
    """The CSV written by holdup_frames.py is read back with its band columns."""
    table = _table(n=20)
    table["excluded"][3] = 1
    table[BANDS.labels()[0]][3] = np.nan
    path = tmp_path / "out" / "holdup_bands.csv"
    write_indicators_csv(path, table, raw_root=tmp_path / "raw")
    back = val.read_band_table(path)
    assert set(BANDS.labels()) <= set(back)
    np.testing.assert_array_equal(back["excluded"], table["excluded"])
    np.testing.assert_allclose(back[BANDS.labels()[1]], table[BANDS.labels()[1]], rtol=1e-5)
    assert np.isnan(back[BANDS.labels()[0]][3])


def test_validation_section_is_read(tmp_path):
    path = _write_config(tmp_path, _example_holdup())
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["validation"] = {"expected_holdup": 1.0, "display_half_range": 0.05}
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    v = load_config(path).validation
    assert v.expected_holdup == 1.0 and v.display_half_range == 0.05
    assert load_config(_write_config(tmp_path, _example_holdup())).validation is None


@pytest.mark.parametrize(
    "section",
    [
        {"expected_holdup": 1.0, "display_half_range": 0.0},
        {"expected_holdup": 1.0},
        {"expected_holdup": 1.0, "display_half_range": 0.05, "tolerance": 0.01},
    ],
)
def test_invalid_validation_section_is_refused(tmp_path, section):
    path = _write_config(tmp_path, _example_holdup())
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["validation"] = section
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises((ValueError, KeyError)):
        load_config(path)
