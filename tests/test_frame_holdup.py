"""Synthetic tests of the per-frame holdup (xrayfb.holdup, xrayfb.frame_holdup).

Intensities follow Beer-Lambert with a monochromatic beam (conftest.py):
I = I0 * exp(-mu_L * (1 - holdup)), plus a uniform dark offset.
"""

from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml
from conftest import DARK_LEVEL, I0, MU_SOLID_L, make_measurement

from xrayfb import dead_pixels as dp
from xrayfb import frame_holdup as fh
from xrayfb import io
from xrayfb.artifacts import flagged_table, write_indicators_csv
from xrayfb.config import load_config
from xrayfb.holdup import holdup_from_intensity, make_references, two_point_holdup

SHAPE = (24, 40)
MIN_CONTRAST = 1e-3
FLOOR = 1.0
FPS = 45.0
REPO = Path(__file__).resolve().parents[1]


def _refs(shape=SHAPE, mask=None):
    empty = np.full(shape, I0)
    packed = np.full(shape, I0 * np.exp(-MU_SOLID_L))
    return empty, packed, make_references(empty, packed, MIN_CONTRAST, mask)


def _blocks(stack, frames, sizes):
    """Split a stack (n, rows, cols) into FrameBlocks of the given sizes (float32 copies)."""
    out, start = [], 0
    for size in sizes:
        out.append(
            io.FrameBlock(
                frames=np.asarray(frames[start : start + size]),
                data=stack[start : start + size].astype(np.float32),
            )
        )
        start += size
    assert start == len(frames)
    return out


# ------------------------------------------------------------ references / holdup


def test_per_frame_holdup_matches_two_point_holdup():
    rng = np.random.default_rng(1)
    empty = I0 * rng.uniform(0.8, 1.2, SHAPE)
    packed = empty * np.exp(-MU_SOLID_L * rng.uniform(0.5, 1.5, SHAPE))
    meas = packed * np.exp(rng.uniform(0, 1, (3, *SHAPE)) * np.log(empty / packed))
    refs = make_references(empty, packed, MIN_CONTRAST)
    np.testing.assert_allclose(
        holdup_from_intensity(meas, refs, FLOOR),
        two_point_holdup(meas, empty, packed, MIN_CONTRAST),
        atol=2e-5,  # references stored in float32
    )


def test_holdup_is_written_in_place():
    _, _, refs = _refs()
    block = make_measurement(np.full((4, *SHAPE), 0.3)).astype(np.float32)
    result = holdup_from_intensity(block, refs, FLOOR, out=block)
    assert result is block
    np.testing.assert_allclose(block, 0.3, atol=1e-5)


def test_excluded_edges_and_low_contrast_are_nan():
    empty, packed, _ = _refs()
    empty, packed = empty.copy(), packed.copy()
    empty[:, 0] = packed[:, 0] = 0.0  # excluded edge reading 0 counts
    packed[5, 10] = empty[5, 10]  # no contrast (e.g. outside the column)
    mask = np.ones(SHAPE, bool)
    mask[:, 0] = False
    refs = make_references(empty, packed, MIN_CONTRAST, mask)
    alpha = holdup_from_intensity(make_measurement(np.full(SHAPE, 0.5)), refs, FLOOR)
    assert np.isnan(alpha[:, 0]).all() and np.isnan(alpha[5, 10])
    assert np.isfinite(alpha[refs.valid]).all() and refs.valid.sum() == SHAPE[0] * 39 - 1


def test_reference_pixels_without_signal_are_left_out():
    """A pixel at or below 0 counts in either reference (after dark subtraction) has
    no transmitted signal: NaN and reported, without stopping the run."""
    empty, packed, _ = _refs()
    empty, packed = empty.copy(), packed.copy()
    empty[3, 3] = 0.0  # unexposed in the empty bed
    packed[7, 20] = -2.0  # below the dark in the packed bed
    empty[:, 0] = packed[:, 0] = 0.0  # excluded edge: not reported
    mask = np.ones(SHAPE, bool)
    mask[:, 0] = False
    refs = make_references(empty, packed, MIN_CONTRAST, mask)
    expected = np.zeros(SHAPE, bool)
    expected[3, 3] = expected[7, 20] = True
    np.testing.assert_array_equal(refs.no_signal, expected)
    alpha = holdup_from_intensity(make_measurement(np.full(SHAPE, 0.5)), refs, FLOOR)
    assert np.isnan(alpha[3, 3]) and np.isnan(alpha[7, 20])
    assert refs.valid.sum() == SHAPE[0] * 39 - 2
    np.testing.assert_allclose(alpha[refs.valid], 0.5, atol=1e-5)


def test_floor_keeps_the_logarithm_defined():
    _, _, refs = _refs()
    alpha = holdup_from_intensity(np.zeros(SHAPE), refs, FLOOR)
    expected = (np.log(FLOOR) - np.log(I0) + MU_SOLID_L) / MU_SOLID_L
    np.testing.assert_allclose(alpha, expected, rtol=1e-5)


# ------------------------------------------------------------- running moments


def test_running_moments_match_numpy():
    rng = np.random.default_rng(2)
    frames = rng.normal(0.4, 0.2, (57, 5, 6))
    acc = fh.RunningMoments((5, 6))
    for f in frames:
        acc.add(f)
    np.testing.assert_allclose(acc.mean, frames.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(acc.std(), frames.std(axis=0, ddof=1), rtol=1e-10)


def test_running_moments_are_stable_with_a_large_offset():
    # Intensities ~1e4 counts with a spread of 1 count: a naive sum of squares in
    # float64 over 8100 frames loses most digits of the variance.
    rng = np.random.default_rng(3)
    frames = 1e4 + rng.normal(0, 1, (8100, 2, 2))
    acc = fh.RunningMoments((2, 2))
    for f in frames:
        acc.add(f)
    np.testing.assert_allclose(acc.std(), frames.std(axis=0, ddof=1), rtol=1e-9)


def test_std_of_a_single_frame_is_nan():
    acc = fh.RunningMoments((2, 2))
    acc.add(np.ones((2, 2)))
    assert np.isnan(acc.std()).all()


# ---------------------------------------------------------------------- bands


def test_band_means_and_bands_without_pixels():
    bands = fh.HeightBands(start=4, width=6, count=5)  # columns 4-33
    assert bands.labels()[0] == "col_4_10" and bands.stop == 34
    alpha = np.zeros(SHAPE)
    for k, (a, b) in enumerate(bands.edges()):
        alpha[:, a:b] = 0.1 * k
    valid = np.ones(SHAPE, bool)
    valid[:, 22:28] = False  # band 3 entirely outside the analysed pixels
    valid[:12, 4:10] = False  # band 0 half outside
    alpha[~valid] = np.nan
    n_valid = bands.valid_pixels(valid)
    np.testing.assert_array_equal(n_valid, [72, 144, 144, 0, 144])
    means = bands.means(alpha, valid, n_valid)
    np.testing.assert_allclose(means[[0, 1, 2, 4]], [0.0, 0.1, 0.2, 0.4])
    assert np.isnan(means[3])


@pytest.mark.parametrize("start, count", [(2, 3), (30, 2)])
def test_bands_outside_the_analysed_columns_are_refused(start, count):
    with pytest.raises(ValueError, match="analysed columns"):
        fh.HeightBands(start, 6, count).check_fits(SHAPE, range(4, SHAPE[1]))


def test_invalid_bands_are_refused():
    with pytest.raises(ValueError):
        fh.HeightBands(0, 0, 3)


# -------------------------------------------------------------------- pipeline


def _intensity_frames(truth):
    """Raw intensities (with the dark offset) of a stack of holdup images."""
    return make_measurement(truth) + DARK_LEVEL


def test_mean_of_frame_holdup_differs_from_holdup_of_mean():
    """Bubble (0.9) and emulsion (0.1) alternating: the mean holdup is 0.5 exactly,
    the holdup of the mean intensity is not (ln is concave)."""
    _, _, refs = _refs()
    truth = np.stack([np.full(SHAPE, 0.9 if n % 2 else 0.1) for n in range(10)])
    dark = np.full(SHAPE, DARK_LEVEL, dtype=np.float32)
    bands = fh.HeightBands(0, 8, 5)
    blocks = _blocks(_intensity_frames(truth), list(range(1, 11)), [3, 3, 3, 1])
    res = fh.accumulate_frame_holdup(blocks, dark, refs, None, bands, FLOOR)
    np.testing.assert_allclose(res.mean, 0.5, atol=1e-5)
    np.testing.assert_allclose(res.std, truth[:, 0, 0].std(ddof=1), atol=1e-5)
    expected_of_mean = np.log(np.mean(np.exp(-MU_SOLID_L * (1 - truth[:, 0, 0])))) / MU_SOLID_L + 1
    np.testing.assert_allclose(res.holdup_of_mean, expected_of_mean, atol=1e-5)
    assert abs(expected_of_mean - 0.5) > 0.1
    np.testing.assert_array_equal(res.frames, np.arange(1, 11))
    np.testing.assert_allclose(res.band_values[:, 0], truth[:, 0, 0], atol=1e-5)
    assert res.n_floored == 0


def _layout(shape):
    """Dead-line layout of camera 1 with the real map (small-bed VROI, full width)."""
    settings = dp.DeadPixelSettings(
        line_map=dp.load_line_map(REPO / "configs" / "detector" / "dead_pixel_lines.yaml"),
        shifts={1: dp.LineShifts()},
        seam_half_width=0,
        excluded_rows=range(1),
        excluded_columns=range(14),
        check=dp.CheckSettings(
            max_shift=3, max_line_ratio=0.5, residual_window=9, residual_tolerance=0.02
        ),
    )
    return settings.layout(1, shape, 360)


def test_dead_lines_are_corrected_before_the_holdup():
    shape = (790, 1548)
    layout = _layout(shape)

    def kill(img):
        out = img.copy()
        for seg in layout.segments:
            if seg.axis == 1:
                out[..., seg.span.start : seg.span.stop, seg.first : seg.last + 1] = DARK_LEVEL
            else:
                out[..., seg.first : seg.last + 1, :] = DARK_LEVEL
        out[..., 0, :] = 0.0
        return out

    empty, packed = (
        dp.correct_dead_lines(kill(np.full(shape, i + DARK_LEVEL)) - DARK_LEVEL, layout)
        for i in (I0, I0 * np.exp(-MU_SOLID_L))
    )
    refs = make_references(empty, packed, MIN_CONTRAST, dp.analysis_mask(layout))
    truth = np.stack([np.full(shape, h) for h in (0.2, 0.6, 0.7)])
    blocks = _blocks(kill(_intensity_frames(truth)), [5, 6, 7], [2, 1])
    dark = np.full(shape, DARK_LEVEL, dtype=np.float32)
    bands = fh.HeightBands(14, 100, 15)
    res = fh.accumulate_frame_holdup(blocks, dark, refs, layout, bands, FLOOR)
    analysed = dp.analysis_mask(layout)
    np.testing.assert_allclose(res.mean[analysed], 0.5, atol=1e-4)
    assert np.isnan(res.mean[~analysed]).all()
    np.testing.assert_allclose(res.band_values, truth[:, :1, 0].repeat(15, axis=1), atol=1e-4)


def test_floored_values_are_counted():
    _, _, refs = _refs()
    raw = _intensity_frames(np.full((2, *SHAPE), 0.5))
    raw[1, 2:4, 5] = 0.0  # below the dark: 0 after subtraction
    blocks = _blocks(raw, [1, 2], [2])
    dark = np.full(SHAPE, DARK_LEVEL, dtype=np.float32)
    res = fh.accumulate_frame_holdup(blocks, dark, refs, None, fh.HeightBands(0, 8, 5), FLOOR)
    assert res.n_floored == 2


# ----------------------------------------------------- flagged frames and table


def test_flagged_frames_are_read_and_excluded(tmp_path):
    out = tmp_path / "processed"
    table = flagged_table({1: np.array([4, 9]), 2: np.array([4]), 3: np.array([7])})
    write_indicators_csv(out / "flagged_frames.csv", table, raw_root=tmp_path / "raw")
    flagged = fh.read_flagged_frames(out / "flagged_frames.csv")
    np.testing.assert_array_equal(flagged, [4, 7, 9])
    keep, excluded = fh.split_excluded(list(range(1, 9)), flagged)
    assert keep == [1, 2, 3, 5, 6, 8]
    np.testing.assert_array_equal(excluded, [0, 0, 0, 1, 0, 0, 1, 0])
    with pytest.raises(ValueError, match="Every selected frame"):
        fh.split_excluded([4, 7], flagged)


def test_flagged_frames_are_never_read_and_keep_a_nan_row(tmp_path):
    """The flagged frame on disk is not a TIFF: reading it would fail."""
    _, _, refs = _refs()
    cam = tmp_path / "raw" / "meas" / "camera 1"
    cam.mkdir(parents=True)
    truth = [0.1, 0.4, None, 0.7]
    for n, h in enumerate(truth, start=1):
        if h is None:
            (cam / f"img_{n}.tif").write_bytes(b"corrupted frame")
        else:
            raw = np.rint(_intensity_frames(np.full(SHAPE, h))).astype(np.uint16)
            tifffile.imwrite(cam / f"img_{n}.tif", raw)
    selected = [1, 2, 3, 4]
    keep, excluded = fh.split_excluded(selected, [3])
    blocks = io.iter_blocks(cam, keep, block_size=2, first_valid_frame=1)
    dark = np.full(SHAPE, DARK_LEVEL, dtype=np.float32)
    bands = fh.HeightBands(0, 20, 2)
    res = fh.accumulate_frame_holdup(blocks, dark, refs, None, bands, FLOOR)
    table = fh.band_table(selected, excluded, res, bands, FPS)
    np.testing.assert_array_equal(table["frame"], selected)
    np.testing.assert_allclose(table["t_s"], np.array(selected) / FPS)
    np.testing.assert_array_equal(table["excluded"], [0, 0, 1, 0])
    np.testing.assert_allclose(table["col_0_20"][[0, 1, 3]], [0.1, 0.4, 0.7], atol=1e-3)
    assert np.isnan(table["col_20_40"][2])
    np.testing.assert_allclose(res.mean, 0.4, atol=1e-3)


def test_measurement_sharing_reference_frames_is_refused(tmp_path):
    empty = tmp_path / "empty"
    refs = {"empty": (empty, range(20, 120)), "packed": (tmp_path / "packed", range(20, 120))}
    with pytest.raises(ValueError, match="empty folder"):
        fh.check_disjoint_from_references(empty, range(100, 300), refs)
    fh.check_disjoint_from_references(empty, range(200, 1351), refs)
    fh.check_disjoint_from_references(tmp_path / "meas", range(1, 300), refs)


# ------------------------------------------------------------------ frame stack


def test_frame_stack_is_float16_with_nan_in_excluded_frames(tmp_path):
    folder = tmp_path / "stack"
    writer = fh.FrameStackWriter(
        folder, [10, 11, 12], np.array([False, True, False]), FPS, SHAPE, tmp_path / "raw"
    )
    alpha = np.stack([np.full(SHAPE, v) for v in (0.25, 0.5, 0.75)])
    writer.write(np.array([9, 10]), alpha[:2])  # frame 9 is outside the saved range
    writer.write(np.array([12]), alpha[2:])
    writer.close()
    stack = np.load(folder / fh.FrameStackWriter.ARRAY_NAME)
    assert stack.dtype == np.float16 and stack.shape == (3, *SHAPE)
    np.testing.assert_array_equal(stack[0], 0.5)  # frame 10 got the second layer
    assert np.isnan(stack[1]).all()
    np.testing.assert_array_equal(stack[2], 0.75)
    index = (folder / fh.FrameStackWriter.INDEX_NAME).read_text().splitlines()
    assert (
        index[0] == "layer,frame,t_s,excluded"
        and index[2].startswith("1,11,")
        and index[2].endswith(",1")
    )
    with pytest.raises(FileExistsError):
        fh.FrameStackWriter(folder, [10], np.array([False]), FPS, SHAPE, tmp_path / "raw")


def test_frame_stack_inside_raw_root_is_refused(tmp_path):
    raw = tmp_path / "raw"
    with pytest.raises(PermissionError):
        fh.FrameStackWriter(raw / "stack", [1], np.array([False]), FPS, SHAPE, raw)
    assert not (raw / "stack").exists()


# ---------------------------------------------------------------------- config


def _write_config(tmp_path, holdup):
    raw = tmp_path / "raw"
    for name in ("meas", "dark", "empty", "packed"):
        (raw / name).mkdir(parents=True, exist_ok=True)
    cfg = {
        "raw_root": str(raw),
        "output_root": str(tmp_path / "processed"),
        "cameras": [1],
        "folders": {"measurement": "meas", "dark": "dark", "empty": "empty", "packed": "packed"},
        "first_valid_frame": 1,
        "block_size": 10,
        "acquisition": {"vroi": {"start_line": 360, "stop_line": 1150}, "framerate_hz": 45},
        "frames": {"start": 1, "stop": None},
        "reference_frames": {"start": 20, "stop": 120},
        "holdup": holdup,
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def _example_holdup():
    return yaml.safe_load((REPO / "configs" / "example_run.yaml").read_text(encoding="utf-8"))[
        "holdup"
    ]


def test_example_holdup_section_is_read(tmp_path):
    h = load_config(_write_config(tmp_path, _example_holdup())).holdup
    assert h.min_contrast == 0.05 and h.intensity_floor == 1.0 and h.exclude_flagged_frames
    assert h.bands == fh.HeightBands(36, 50, 30) and h.save_frames is None


def test_save_frames_is_read(tmp_path):
    folder = tmp_path / "stacks"
    section = {**_example_holdup(), "save_frames": {
        "frames": {"start": 1, "stop": 46}, "folder": str(folder)}}  # fmt: skip
    save = load_config(_write_config(tmp_path, section)).holdup.save_frames
    assert save.folder == folder and save.frames.stop == 46


@pytest.mark.parametrize(
    "save_frames",
    [
        {"frames": {"start": 1, "stop": None}, "folder": "ABS"},  # whole run by default
        {"frames": {"start": 0, "stop": 10}, "folder": "ABS"},  # img_0
        {"frames": {"start": 1, "stop": 10}, "folder": "relative/stack"},
        {"frames": {"start": 1, "stop": 10}, "folder": "RAW"},  # inside raw_root
        {"frames": {"start": 1, "stop": 10}, "folder": "ABS", "format": "tif"},
    ],
)
def test_invalid_save_frames_is_refused(tmp_path, save_frames):
    folder = {"ABS": str(tmp_path / "stacks"), "RAW": str(tmp_path / "raw" / "stacks")}
    save_frames = {
        **save_frames,
        "folder": folder.get(save_frames["folder"], save_frames["folder"]),
    }
    with pytest.raises(ValueError):
        load_config(_write_config(tmp_path, {**_example_holdup(), "save_frames": save_frames}))


@pytest.mark.parametrize(
    "change",
    [
        {"min_contrast": 0},
        {"intensity_floor": -1},
        {"exclude_flagged_frames": "yes"},
        {"bands": {"start": 36, "width": 0, "count": 3}},
        {"bands": {"start": 36, "width": 50, "count": 3, "unit": "px"}},
        {"band_width": 50},
    ],
)
def test_invalid_holdup_section_is_refused(tmp_path, change):
    with pytest.raises((ValueError, TypeError)):
        load_config(_write_config(tmp_path, {**_example_holdup(), **change}))


@pytest.mark.parametrize("expected", [1.0, 0.0])
def test_min_contrast_keeps_air_pixels_out_of_the_bands(expected):
    """Beside the column both references are equal except for noise and drift. With a
    threshold below that difference, air pixels enter the bands and bias them."""
    rng = np.random.default_rng(6)
    shape, bands = (200, 60), fh.HeightBands(start=0, width=60, count=1)
    noise, n_ref, n_frames = 0.02, 700, 50  # relative noise of one frame; frames averaged
    in_bed = np.zeros(shape, bool)
    in_bed[40:160] = True
    empty = np.full(shape, I0)
    packed = np.where(in_bed, I0 * np.exp(-MU_SOLID_L), I0) * 0.997  # drift between sessions

    def noisy(image, n_averaged):
        return image * (1 + noise / np.sqrt(n_averaged) * rng.standard_normal(shape))

    empty_ref, packed_ref = noisy(empty, n_ref), noisy(packed, n_ref)
    frames = np.stack([noisy(empty if expected else packed, 1) for _ in range(n_frames)])

    def run(min_contrast):
        refs = make_references(empty_ref, packed_ref, min_contrast)
        result = fh.accumulate_frame_holdup(
            _blocks(frames, range(1, n_frames + 1), [n_frames]),
            np.zeros(shape, np.float32), refs, None, bands, FLOOR,
        )  # fmt: skip
        return refs.valid, result.band_values

    valid, values = run(0.05)
    np.testing.assert_array_equal(valid, in_bed)
    assert values.mean() == pytest.approx(expected, abs=1e-3)
    assert values.std() < 1e-3
    valid_low, values_low = run(1e-3)
    assert (valid_low & ~in_bed).sum() > 0.9 * (~in_bed).sum()  # air taken as bed
    assert values_low.std() > 10 * values.std()
