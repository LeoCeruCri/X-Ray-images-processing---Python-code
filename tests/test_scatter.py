"""Synthetic tests of the cross-scatter maps (xrayfb.scatter)."""

from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml
from conftest import DARK_LEVEL, I0, MU_SOLID_L

from xrayfb import dead_pixels as dp
from xrayfb import frame_holdup as fh
from xrayfb import io, scatter, settings
from xrayfb.config import load_config, read_run_yaml
from xrayfb.holdup import make_references, two_point_holdup

REPO = Path(__file__).resolve().parents[1]
SCATTER_TEXT = (
    (Path(__file__).parent / "fixtures" / "settings_scatter_S12D3.txt").read_bytes().decode("utf-8")
)
SHAPE = (790, 1548)
CAMERA = 3


def _layout():
    """Dead lines of camera 3 in the small bed, from the example YAML."""
    path = REPO / "configs" / "example_run.yaml"
    raw = read_run_yaml(path)
    parsed = dp.parse_dead_pixel_settings(raw, path.parent, raw["cameras"])
    return parsed.layout(CAMERA, SHAPE, raw["acquisition"]["vroi"]["start_line"])


# ------------------------------------------------------------------ source checks


def test_real_scatter_file_has_the_two_non_facing_sources_on():
    s = settings.parse_settings(SCATTER_TEXT)
    assert s.tube_on == (True, True, False) and s.camera_on == (False, False, True)
    assert s.n_frames == 1350
    scatter.check_scatter_sources("S12D3", s, camera=3)


@pytest.mark.parametrize(
    "old, new, camera, message",
    [
        ("", "", 1, "tubes on"),  # folder of another camera
        ("Tube 3:  \tOff", "Tube 3:  \tOn", 3, "tubes on"),  # an ordinary run
        ("Tube 1:  \tOn", "Tube 1:  \tOff", 3, "tubes on"),  # only one source
        ("Cam 3:  \tOn", "Cam 3:  \tOff", 3, "was off"),
    ],
)
def test_wrong_scatter_recording_is_refused(old, new, camera, message):
    assert old in SCATTER_TEXT
    s = settings.parse_settings(SCATTER_TEXT.replace(old, new))
    with pytest.raises(ValueError, match=message):
        scatter.check_scatter_sources("folder", s, camera)


def test_unknown_tube_state_is_refused():
    with pytest.raises(ValueError, match="neither On nor Off"):
        settings.parse_settings(SCATTER_TEXT.replace("Tube 3:  \tOff", "Tube 3:  \tStandby"))


# --------------------------------------------------------------------------- maps


def test_scatter_map_recovers_scatter_drift_and_dead_lines(tmp_path):
    """Known scatter + dark; the detector gives a reduced signal in the dead lines."""
    layout = _layout()
    rows, cols = np.mgrid[: SHAPE[0], : SHAPE[1]]
    truth = 200.0 + 0.1 * rows + 0.05 * cols  # linear, so the interpolation is exact
    marker = np.random.default_rng(1).random(SHAPE)
    dead = dp.correct_dead_lines(marker, layout) != marker
    recorded = np.where(dead, 0.3 * truth, truth)
    cam = tmp_path / "camera 3"
    cam.mkdir()
    (cam / "img_0.tif").write_bytes(b"leftover frame")
    frames = [1, 2, 3, 4]
    for n, change in zip(frames, (-2, -2, 2, 2), strict=True):  # drift of 4 counts
        raw = np.rint(recorded + DARK_LEVEL + change).astype(np.uint16)
        tifffile.imwrite(cam / f"img_{n}.tif", raw)
    result = scatter.scatter_map(
        cam, frames, np.full(SHAPE, DARK_LEVEL), layout, block_size=3, first_valid_frame=1
    )
    analysed = dp.analysis_mask(layout)
    assert dead[analysed].any() and result.n_frames == 4
    np.testing.assert_allclose(result.mean[analysed], truth[analysed], atol=1.01)  # rounding
    np.testing.assert_allclose(result.drift[analysed], 4.0, atol=1e-3)


def test_negative_scatter_stays_visible(tmp_path):
    """A dark that is too high must show up, not be clipped to zero."""
    cam = tmp_path / "camera 3"
    cam.mkdir()
    for n in (1, 2):
        tifffile.imwrite(cam / f"img_{n}.tif", np.full(SHAPE, 90, np.uint16))
    result = scatter.scatter_map(cam, [1, 2], np.full(SHAPE, 100.0), _layout(), 2, 1)
    np.testing.assert_allclose(result.mean, -10.0)


# ------------------------------------------------------------------- holdup error


def _beds(scatter_empty, scatter_packed):
    shape = (4, 5)
    primary_e, primary_p = np.full(shape, I0), np.full(shape, I0 * np.exp(-MU_SOLID_L))
    se, sp = np.full(shape, scatter_empty), np.full(shape, scatter_packed)
    return primary_e, primary_p, se, sp, np.ones(shape, bool)


@pytest.mark.parametrize("holdup", [0.0, 0.3, 0.5, 1.0])
def test_holdup_bias_matches_a_simulated_measurement(holdup):
    pe, pp, se, sp, valid = _beds(500.0, 600.0)
    bias = scatter.holdup_bias(pe + se, pp + sp, se, sp, valid, holdup)
    true_scatter = holdup * se + (1 - holdup) * sp
    measured = I0 * np.exp(-MU_SOLID_L * (1 - holdup)) + true_scatter
    np.testing.assert_allclose(
        bias.uncorrected, two_point_holdup(measured, pe + se, pp + sp) - holdup, atol=1e-12
    )
    np.testing.assert_allclose(
        bias.single_map, two_point_holdup(measured - 550.0, pe, pp) - holdup, atol=1e-12
    )
    if holdup in (0.0, 1.0):
        np.testing.assert_allclose(bias.uncorrected, 0.0, atol=1e-12)
    else:
        assert (bias.uncorrected < -0.005).all()  # scatter lowers intermediate holdups


def test_equal_maps_leave_no_error_after_the_common_correction():
    pe, pp, se, sp, valid = _beds(500.0, 500.0)
    bias = scatter.holdup_bias(pe + se, pp + sp, se, sp, valid, 0.4)
    np.testing.assert_allclose(bias.single_map, 0.0, atol=1e-12)


def test_pixels_without_primary_signal_are_nan():
    pe, pp, se, sp, valid = _beds(500.0, 600.0)
    packed = pp + sp
    packed[0, 0] = 550.0  # below the scatter
    valid[1, 1] = False
    bias = scatter.holdup_bias(pe + se, packed, se, sp, valid, 0.5)
    assert np.isnan(bias.uncorrected[0, 0]) and np.isnan(bias.uncorrected[1, 1])
    assert np.isfinite(bias.uncorrected).sum() == valid.size - 2


# ------------------------------------------------------------------------- config


def _config(tmp_path, section, cameras=(1, 3)):
    raw = tmp_path / "raw"
    for name in ("meas", "dark", "empty", "packed", "E_S23D1", "E_S12D3", "P_S23D1", "P_S12D3"):
        (raw / name).mkdir(parents=True, exist_ok=True)
    cfg = {
        "raw_root": str(raw),
        "output_root": str(tmp_path / "processed"),
        "cameras": list(cameras),
        "folders": {"measurement": "meas", "dark": "dark", "empty": "empty", "packed": "packed"},
        "first_valid_frame": 1,
        "block_size": 10,
        "acquisition": {"vroi": {"start_line": 360, "stop_line": 1150}, "framerate_hz": 45},
        "frames": {"start": 1, "stop": None},
        "reference_frames": {"start": 1, "stop": 1351},
    }
    if section is not None:
        cfg["scatter"] = section
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


GOOD = {
    "empty": {1: "E_S23D1", 3: "E_S12D3"},
    "packed": {1: "P_S23D1", 3: "P_S12D3"},
    "measurement_map": "packed",
}


def test_scatter_section_is_read_and_optional(tmp_path):
    cfg = load_config(_config(tmp_path, GOOD)).scatter
    assert cfg.empty[3] == tmp_path / "raw" / "E_S12D3" and cfg.packed[1].name == "P_S23D1"
    assert load_config(_config(tmp_path, None)).scatter is None
    assert load_config(_config(tmp_path, GOOD)).scatter.measurement_map == "packed"


@pytest.mark.parametrize(
    "section, error",
    [
        ({"empty": GOOD["empty"]}, ValueError),
        ({"empty": GOOD["empty"], "packed": GOOD["packed"]}, ValueError),  # no measurement_map
        ({**GOOD, "measurement_map": "full"}, ValueError),
        ({**GOOD, "dark": {}}, ValueError),
        ({**GOOD, "packed": {1: "P_S23D1"}}, ValueError),  # camera 3 missing
        ({**GOOD, "packed": {1: "P_S23D1", 3: "missing"}}, FileNotFoundError),
    ],
)
def test_invalid_scatter_section_is_refused(tmp_path, section, error):
    with pytest.raises(error):
        load_config(_config(tmp_path, section))


# -------------------------------------------------------------------- correction


def _beer_lambert(shape=(6, 40)):
    """Primary intensities of both beds and additive scatter maps (counts)."""
    rng = np.random.default_rng(3)
    primary_empty = I0 * rng.uniform(0.9, 1.1, shape)
    primary_packed = primary_empty * np.exp(-MU_SOLID_L * rng.uniform(0.6, 1.0, shape))
    scatter_empty = rng.uniform(450.0, 550.0, shape)
    scatter_packed = scatter_empty + rng.uniform(100.0, 140.0, shape)
    return primary_empty, primary_packed, scatter_empty, scatter_packed


def _holdup(frames, maps, measurement_map, refs_corrected=True):
    """Per-frame holdup of ``frames`` (raw counts) with the scatter correction."""
    pe, pp, se, sp = maps
    shape = pe.shape
    dark = np.full(shape, DARK_LEVEL, np.float32)
    if refs_corrected:
        empty, packed = pe, pp  # (primary + scatter) - own map
    else:
        empty, packed = pe + se, pp + sp
    refs = make_references(empty, packed, 1e-3)
    blocks = [fh_block(np.arange(1, len(frames) + 1), np.asarray(frames, np.float32) + DARK_LEVEL)]
    scatter_map = {"empty": se, "packed": sp, None: None}[measurement_map]
    bands = fh.HeightBands(0, shape[1], 1)
    return fh.accumulate_frame_holdup(blocks, dark, refs, None, bands, 1.0, None, scatter_map)


def fh_block(frames, data):
    return io.FrameBlock(frames=frames, data=data)


@pytest.mark.parametrize("holdup", [0.0, 0.2, 0.5, 0.8])
def test_frames_with_packed_bed_scatter_give_the_true_holdup(holdup):
    """A frame whose scatter equals the packed-bed map is recovered exactly."""
    maps = _beer_lambert()
    pe, pp, _, sp = maps
    frame = pe**holdup * pp ** (1 - holdup) + sp
    result = _holdup([frame, frame], maps, "packed")
    np.testing.assert_allclose(result.mean, holdup, atol=1e-4)
    if 0 < holdup:
        uncorrected = _holdup([frame], maps, None, refs_corrected=False)
        assert (uncorrected.mean < holdup).all()  # scatter lowers the holdup


def test_empty_bed_corrected_with_the_packed_map_is_slightly_low():
    """Decision 2026-12-30: empty reference - empty map, frames - packed map. An
    empty-bed frame then reads below 1, by ln(1 - (Sp - Se) / Pe) / C."""
    maps = _beer_lambert()
    pe, pp, se, sp = maps
    frame = pe + se
    result = _holdup([frame], maps, "packed")
    expected = 1 + np.log(1 - (sp - se) / pe) / np.log(pe / pp)
    np.testing.assert_allclose(result.mean, expected, atol=1e-4)
    assert (result.mean < 1).all()
    np.testing.assert_allclose(_holdup([frame], maps, "empty").mean, 1.0, atol=1e-4)


def test_scatter_is_subtracted_after_dark_and_dead_lines():
    layout = _layout()
    rows, cols = np.mgrid[: SHAPE[0], : SHAPE[1]]
    signal = 5000.0 + rows + cols  # linear: interpolation exact
    marker = np.random.default_rng(1).random(SHAPE)
    dead = dp.correct_dead_lines(marker, layout) != marker
    raw = np.where(dead, 0.3 * signal, signal) + DARK_LEVEL
    scatter_map = np.full(SHAPE, 600.0)
    block = io.FrameBlock(np.array([1]), raw[None].astype(np.float32))
    out = fh.correct_block(block, np.full(SHAPE, DARK_LEVEL, np.float32), layout, scatter_map)
    analysed = dp.analysis_mask(layout)
    np.testing.assert_allclose(out[0][analysed], (signal - 600.0)[analysed], rtol=1e-5)
    with pytest.raises(ValueError, match="Scatter shape"):
        fh.correct_block(block, np.zeros(SHAPE, np.float32), None, np.zeros((5, 5)))
