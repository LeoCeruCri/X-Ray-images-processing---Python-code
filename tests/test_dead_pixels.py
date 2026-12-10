"""Synthetic tests of the dead-line correction (xrayfb.dead_pixels).

The synthetic images use the real map (configs/detector/dead_pixel_lines.yaml)
and the small-bed geometry: VROI 360-1150, 790 x 1548 px, seam at image row
415 (tests also use a 3-row seam), row 0 at zero, very dark columns 0-12 and
an attenuated column 13.
"""

from pathlib import Path

import numpy as np
import pytest
import yaml

from xrayfb import dead_pixels as dp

REPO = Path(__file__).resolve().parents[1]
MAP_PATH = REPO / "configs" / "detector" / "dead_pixel_lines.yaml"
EXAMPLE_RUN = REPO / "configs" / "example_run.yaml"

START_LINE, STOP_LINE = 360, 1150
SHAPE = (STOP_LINE - START_LINE, 1548)
EXCLUDED = range(14)  # rows, in the tests of seam placement
EXCLUDED_ROWS = range(1)
EXCLUDED_COLUMNS = range(14)
SEAM_HALF_WIDTH = 1
CHECK = dp.CheckSettings(
    max_shift=3, max_line_ratio=0.5, residual_window=9, residual_tolerance=0.02
)
DEAD_FRACTION = 0.03  # dead pixels keep 3 % of the signal ("very low or zero")


@pytest.fixture(scope="module")
def line_map():
    return dp.load_line_map(MAP_PATH)


def _settings(line_map, shifts=None):
    shifts = shifts or {cam: dp.LineShifts() for cam in (1, 2, 3)}
    return dp.DeadPixelSettings(
        line_map=line_map,
        shifts=shifts,
        seam_half_width=SEAM_HALF_WIDTH,
        excluded_rows=EXCLUDED_ROWS,
        excluded_columns=EXCLUDED_COLUMNS,
        check=CHECK,
    )


def _empty_bed_like(shape=SHAPE):
    """Smooth intensity: bright outside the column, dimmer through it, steep plate edge."""
    r, c = np.mgrid[0 : shape[0], 0 : shape[1]].astype(float)
    across = 1.0 - 0.35 * np.exp(-(((r - 420) / 230) ** 2))  # column seen across the rows
    plate = 1.0 - 0.6 / (1.0 + np.exp(-(c - 1450) / 4.0))  # steep edge near the distributor
    return 12000.0 * across * plate * (1.0 + 2e-5 * c)


def _kill(image, layout):
    """Make the lines of ``layout`` dark and the excluded edges dark, as in the raw data."""
    out = image.copy()
    for seg in layout.segments:
        if seg.axis == 1:
            out[seg.span.start : seg.span.stop, seg.first : seg.last + 1] *= DEAD_FRACTION
        else:
            out[seg.first : seg.last + 1, :] *= DEAD_FRACTION
    out[0, :] = 0.0
    out[:, 0:13] *= 0.02
    out[:, 13] *= 0.5
    return out


# ------------------------------------------------------------------------ map


def test_map_matches_3ct_tools_table(line_map):
    # Lengths and a few entries of RikVolger/3ct-tools dead_pixel_lines.yaml.
    lengths = {
        cam: tuple(len(getattr(line_map.cameras[cam], k)) for k in dp.COLUMN_KINDS)
        for cam in (1, 2, 3)
    }
    assert lengths == {1: (22, 23, 2), 2: (22, 20, 2), 3: (20, 20, 2)}
    assert all(line_map.cameras[cam].columns_full == (774, 775) for cam in (1, 2, 3))
    assert 1220 in line_map.cameras[1].columns_top and 695 in line_map.cameras[1].columns_bottom
    assert (line_map.seam_row, line_map.readout_row_offset, line_map.detector_columns) == (
        763,
        12,
        1548,
    )


def test_seam_lands_on_row_415(line_map):
    settings = dp.DeadPixelSettings(
        line_map=line_map,
        shifts={1: dp.LineShifts()},
        seam_half_width=0,
        excluded_rows=EXCLUDED_ROWS,
        excluded_columns=EXCLUDED_COLUMNS,
        check=CHECK,
    )
    layout = settings.layout(1, SHAPE, START_LINE)
    assert dp.first_detector_row(START_LINE, 12) == 348
    assert layout.seam_rows == range(415, 416)
    assert layout.top_rows == range(1, 415)
    assert layout.bottom_rows == range(416, 790)
    # The seam is interpolated in the analysed columns only.
    seam = [seg for seg in layout.segments if seg.axis == 0]
    assert seam[0].span == range(14, 1548)


def test_three_row_seam(line_map):
    layout = _settings(line_map).layout(1, SHAPE, START_LINE)
    assert layout.seam_rows == range(414, 417)


def test_unverified_vroi_offset_is_refused():
    with pytest.raises(ValueError, match="not been verified"):
        dp.first_detector_row(0, 12)


def test_shifts_move_the_lines(line_map):
    s = dp.LineShifts(columns_top=-1, columns_bottom=-2, columns_full=1, seam_row=2)
    layout = _settings(line_map).layout(1, SHAPE, START_LINE, s)
    assert layout.lines["columns_top"][0] == (43,)
    assert layout.lines["columns_bottom"][0] == (42,)
    assert layout.lines["columns_full"] == ((775, 776),)
    assert layout.seam_rows == range(416, 419)


def test_seam_outside_or_across_the_analysed_rows(line_map):
    m = line_map
    above = dp.build_layout(m, 1, (300, 1548), 800, dp.LineShifts(), 1, EXCLUDED)  # seam at row -25
    assert not above.seam_rows and above.bottom_rows == range(14, 300) and not above.top_rows
    below = dp.build_layout(m, 1, (300, 1548), 360, dp.LineShifts(), 1, EXCLUDED)  # seam at 415
    assert not below.seam_rows and below.top_rows == range(14, 300) and not below.bottom_rows
    inside_excluded = dp.build_layout(
        m, 1, (300, 1548), 763, dp.LineShifts(), 1, EXCLUDED
    )  # rows 11-13
    assert not inside_excluded.seam_rows and inside_excluded.bottom_rows == range(14, 300)
    with pytest.raises(ValueError, match="partly inside"):
        dp.build_layout(m, 1, (300, 1548), 761, dp.LineShifts(), 1, EXCLUDED)  # rows 13-15
    with pytest.raises(ValueError, match="partly inside"):
        dp.build_layout(m, 1, (300, 1548), 360 + 116, dp.LineShifts(), 1, EXCLUDED)  # rows 298-300


def test_wrong_image_width_is_refused(line_map):
    with pytest.raises(ValueError, match="columns"):
        _settings(line_map).layout(1, (790, 1500), START_LINE)


# ---------------------------------------------------------------- correction


def test_bilinear_image_is_restored_exactly(line_map):
    # Linear interpolation across each line is exact for an image linear in the row
    # and the column, including the double column, the 3-row seam and their crossings.
    r, c = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]].astype(float)
    truth = 5000.0 + 3.0 * r + 1.5 * c + 0.002 * r * c
    for cam in (1, 2, 3):
        layout = _settings(line_map).layout(cam, SHAPE, START_LINE)
        fixed = dp.correct_dead_lines(_kill(truth, layout), layout)
        analysed = dp.analysis_mask(layout)
        np.testing.assert_allclose(fixed[analysed], truth[analysed], rtol=1e-6)


def test_single_line_takes_the_mean_of_its_neighbours(line_map):
    layout = _settings(line_map).layout(1, SHAPE, START_LINE)
    rng = np.random.default_rng(1)
    img = rng.uniform(1000, 2000, SHAPE)
    fixed = dp.correct_dead_lines(img, layout)
    rows = slice(20, 400)  # top part, away from the seam
    np.testing.assert_allclose(fixed[rows, 44], (img[rows, 43] + img[rows, 45]) / 2, rtol=1e-6)


def test_double_column_is_interpolated_linearly(line_map):
    layout = _settings(line_map).layout(1, SHAPE, START_LINE)
    img = np.ones(SHAPE)
    img[:, 773], img[:, 776] = 100.0, 400.0
    fixed = dp.correct_dead_lines(img, layout)
    np.testing.assert_allclose(fixed[20, 774:776], [200.0, 300.0])


def test_input_is_untouched_and_stack_matches_frames(line_map):
    layout = _settings(line_map).layout(2, SHAPE, START_LINE)
    rng = np.random.default_rng(2)
    stack = rng.uniform(1000, 2000, (3, *SHAPE)).astype(np.float32)
    before = stack.copy()
    fixed = dp.correct_dead_lines(stack, layout)
    np.testing.assert_array_equal(stack, before)
    assert fixed.dtype == np.float32
    for i in range(3):
        np.testing.assert_array_equal(fixed[i], dp.correct_dead_lines(stack[i], layout))


def test_correcting_the_mean_equals_the_mean_of_corrected_frames(line_map):
    layout = _settings(line_map).layout(3, SHAPE, START_LINE)
    rng = np.random.default_rng(3)
    stack = rng.uniform(1000, 2000, (4, *SHAPE))
    np.testing.assert_allclose(
        dp.correct_dead_lines(stack.mean(axis=0), layout),
        dp.correct_dead_lines(stack, layout).mean(axis=0),
        rtol=1e-10,
    )


def test_excluded_edges_are_neither_interpolated_nor_analysed(line_map):
    layout = _settings(line_map).layout(1, SHAPE, START_LINE)
    img = _kill(_empty_bed_like(), layout)
    fixed = dp.correct_dead_lines(img, layout)
    np.testing.assert_array_equal(fixed[:1], img[:1])
    np.testing.assert_array_equal(fixed[:, :14], img[:, :14])
    masked = dp.mask_excluded(fixed, layout)
    assert np.isnan(masked[0]).all() and np.isnan(masked[:, :14]).all()
    assert np.isfinite(masked[1:, 14:]).all()
    # The dark columns do not enter the row profile, nor the column profiles.
    assert np.isnan(dp.column_profile(fixed, layout.top_rows, layout.excluded_columns)[:14]).all()
    assert dp.row_profile(fixed, layout)[400] == pytest.approx(np.median(fixed[400, 14:]))


# -------------------------------------------------------------------- checks


TRUE_SHIFTS = dp.LineShifts(columns_top=-1, columns_bottom=-2, columns_full=0, seam_row=0)


def _campaign_image(line_map, camera, true_shifts=TRUE_SHIFTS, noise=10.0, seed=4):
    layout = _settings(line_map).layout(camera, SHAPE, START_LINE, true_shifts)
    rng = np.random.default_rng(seed)
    return _kill(_empty_bed_like() + rng.normal(0, noise, SHAPE), layout)


@pytest.mark.parametrize("camera", [1, 2, 3])
def test_line_shifts_are_found(line_map, camera):
    img = _campaign_image(line_map, camera)
    checks = dp.check_line_positions(img, _settings(line_map), camera, START_LINE)
    found = {c.kind: c.best_shift for c in checks}
    assert found == {
        "columns_top": -1,
        "columns_bottom": -2,
        "columns_full": 0,
        "seam_row": 0,
    }


def test_matching_shifts_pass_and_wrong_ones_raise(line_map):
    img = _campaign_image(line_map, 1)
    good = _settings(line_map, {cam: TRUE_SHIFTS for cam in (1, 2, 3)})
    assert all(c.ok for c in dp.verify_line_positions(img, good, 1, START_LINE))
    with pytest.raises(dp.DeadPixelMapError, match=r"columns_top\s+configured shift \+0, best -1"):
        dp.verify_line_positions(img, _settings(line_map), 1, START_LINE)


def test_shifted_seam_is_found(line_map):
    true = dp.LineShifts(seam_row=1)
    img = _campaign_image(line_map, 1, true)
    check = dp.check_kind(img, _settings(line_map), 1, START_LINE, dp.SEAM_KIND)
    assert check.best_shift == 1 and not check.ok


def test_mapped_line_that_is_not_dead_is_reported(line_map):
    # Camera 2, column 198 (top part) alive in this campaign: the shift is still
    # found from the other lines, but that line fails the check.
    shifts = dp.LineShifts()
    layout = _settings(line_map).layout(2, SHAPE, START_LINE, shifts)
    img = _empty_bed_like()
    dead = _kill(img, layout)
    dead[14:414, 198] = img[14:414, 198]
    check = dp.check_kind(dead, _settings(line_map), 2, START_LINE, "columns_top")
    assert check.best_shift == 0
    assert check.missing_lines == ["col 198"]
    assert not check.ok


def test_no_residual_minima_after_correction(line_map):
    for cam in (1, 2, 3):
        img = _campaign_image(line_map, cam, dp.LineShifts(), seed=cam)
        layout = _settings(line_map).layout(cam, SHAPE, START_LINE)
        before = dp.residual_minima(img, layout, CHECK)
        assert set(before.columns_top) == dp.mapped_columns(layout, "top")
        assert set(before.columns_bottom) == dp.mapped_columns(layout, "bottom")
        assert set(before.rows) == set(layout.seam_rows)
        after = dp.residual_minima(dp.correct_dead_lines(img, layout), layout, CHECK)
        assert after.ok, after


def test_unmapped_dead_column_is_left_as_a_residual_minimum(line_map):
    layout = _settings(line_map).layout(1, SHAPE, START_LINE)
    img = _kill(_empty_bed_like(), layout)
    img[417:, 900] *= DEAD_FRACTION  # a dead column not in the map, bottom part only
    after = dp.residual_minima(dp.correct_dead_lines(img, layout), layout, CHECK)
    assert list(after.columns_bottom) == [900]
    assert not after.columns_top and not after.rows


def test_steep_monotonic_edge_gives_no_minimum():
    edge = 1.0 - 0.6 / (1.0 + np.exp(-(np.arange(400.0) - 200) / 1.5))
    assert dp.local_minima(edge, window=9, tolerance=0.02) == {}


# -------------------------------------------------------------------- config


def _example_cfg():
    return yaml.safe_load(EXAMPLE_RUN.read_text(encoding="utf-8"))


def test_example_run_settings_are_read():
    s = dp.parse_dead_pixel_settings(_example_cfg(), EXAMPLE_RUN.parent, [1, 2, 3])
    assert s.excluded_rows == range(1)
    assert s.excluded_columns == range(14)
    assert s.line_map.cameras[1].columns_full == (774, 775)
    assert s.line_map.cameras[2].columns_full == (775,)
    assert s.faint == {1: {"columns_full": frozenset({774})}, 3: {"columns_full": frozenset({774})}}
    assert s.seam_half_width == 0
    assert set(s.shifts) == {1, 2, 3}
    assert s.check.max_shift == 3
    # line_map is relative to the folder of the run YAML
    assert s.line_map.seam_row == 763


def test_absent_lines_are_removed_from_the_map(line_map):
    reduced = dp.without_absent_lines(line_map, {1: {"columns_bottom": [485, 695]}})
    assert 485 not in reduced.cameras[1].columns_bottom
    assert 695 not in reduced.cameras[1].columns_bottom
    assert 485 in reduced.cameras[1].columns_top  # other kinds untouched
    assert reduced.cameras[2] == line_map.cameras[2]
    assert len(line_map.cameras[1].columns_bottom) == 23  # original untouched


def test_absent_line_is_neither_checked_nor_interpolated(line_map):
    # Camera 2, column 198 (top part) alive in this campaign and declared absent.
    layout_all = _settings(line_map).layout(2, SHAPE, START_LINE)
    img = _empty_bed_like()
    dead = _kill(img, layout_all)
    dead[14:414, 198] = img[14:414, 198]
    reduced = dp.without_absent_lines(line_map, {2: {"columns_top": [198]}})
    settings = _settings(reduced)
    check = dp.check_kind(dead, settings, 2, START_LINE, "columns_top")
    assert check.ok and "col 198" not in check.ratios
    fixed = dp.correct_dead_lines(dead, settings.layout(2, SHAPE, START_LINE))
    np.testing.assert_array_equal(fixed[14:414, 198], dead[14:414, 198])


@pytest.mark.parametrize(
    ("absent", "error"),
    [
        ({1: {"columns_bottom": [486]}}, ValueError),
        ({1: {"columns_middle": [485]}}, KeyError),
        ({4: {"columns_top": [44]}}, KeyError),
    ],
)
def test_invalid_absent_lines_are_refused(line_map, absent, error):
    with pytest.raises(error):
        dp.without_absent_lines(line_map, absent)


def test_absent_section_is_read():
    s = dp.parse_dead_pixel_settings(_example_cfg(), EXAMPLE_RUN.parent, [1, 2, 3])
    assert 695 not in s.line_map.cameras[1].columns_bottom


def _faint_settings(line_map, faint):
    return dp.DeadPixelSettings(
        line_map=line_map,
        shifts={cam: dp.LineShifts() for cam in (1, 2, 3)},
        seam_half_width=0,
        excluded_rows=EXCLUDED_ROWS,
        excluded_columns=EXCLUDED_COLUMNS,
        check=dp.CheckSettings(
            max_shift=3, max_line_ratio=0.9, residual_window=9, residual_tolerance=0.2
        ),
        faint=faint,
    )


def test_faint_column_is_interpolated_but_not_checked(line_map):
    # As in camera 1 of the small bed: 775 at 0.65, 774 only 8 % darker.
    settings = _faint_settings(line_map, {1: {"columns_full": frozenset({774})}})
    layout = settings.layout(1, SHAPE, START_LINE)
    assert layout.lines["columns_full"] == ((775,),)
    assert layout.corrected["columns_full"] == ((774, 775),)
    img = _empty_bed_like()
    dark = img.copy()
    for seg in layout.segments:  # the other lines dark as usual
        if seg.axis == 1 and seg.first != 774:
            dark[seg.span.start : seg.span.stop, seg.first : seg.last + 1] *= DEAD_FRACTION
    dark[415, :] *= DEAD_FRACTION
    dark[:, 774] *= 0.92
    dark[:, 775] *= 0.65
    check = dp.check_kind(dark, settings, 1, START_LINE, "columns_full")
    assert check.ok and list(check.ratios) == ["col 775"]
    fixed = dp.correct_dead_lines(dark, layout)
    # 774 and 775 interpolated together from 773 and 776: no residual dip.
    profile = dp.column_profile(fixed, layout.top_rows, layout.excluded_columns)
    ratio = profile[772:778] / np.interp(np.arange(772, 778), [772, 777], profile[[772, 777]])
    np.testing.assert_allclose(ratio, 1, atol=2e-3)
    assert 774 in dp.mapped_columns(layout, "top")


def test_faint_column_moves_with_its_kind(line_map):
    settings = _faint_settings(line_map, {1: {"columns_top": frozenset({485})}})
    layout = settings.layout(1, SHAPE, START_LINE, dp.LineShifts(columns_top=-1))
    assert (484,) in layout.corrected["columns_top"]
    assert (484,) not in layout.lines["columns_top"]


def test_faint_section_is_validated():
    cfg = _example_cfg()
    cfg["dead_pixels"]["faint"] = {1: {"columns_full": [773]}}
    with pytest.raises(ValueError, match="no column"):
        dp.parse_dead_pixel_settings(cfg, EXAMPLE_RUN.parent, [1, 2, 3])
    cfg["dead_pixels"]["faint"] = {1: {"columns_full": [774, 775]}}
    with pytest.raises(ValueError, match="no line left"):
        dp.parse_dead_pixel_settings(cfg, EXAMPLE_RUN.parent, [1, 2, 3])


@pytest.mark.parametrize("section", ["dead_pixels", "excluded"])
def test_unknown_keys_in_the_sections_are_refused(section):
    cfg = _example_cfg()
    cfg[section]["fiant"] = {}
    with pytest.raises(KeyError, match="unknown keys"):
        dp.parse_dead_pixel_settings(cfg, EXAMPLE_RUN.parent, [1, 2, 3])


def test_absolute_line_map_path_is_accepted(tmp_path):
    cfg = _example_cfg()
    cfg["dead_pixels"]["line_map"] = str(MAP_PATH)
    s = dp.parse_dead_pixel_settings(cfg, tmp_path, [1, 2, 3])
    assert s.line_map.seam_row == 763


def test_section_is_optional():
    cfg = _example_cfg()
    del cfg["dead_pixels"]
    assert dp.parse_dead_pixel_settings(cfg, EXAMPLE_RUN.parent, [1, 2, 3]) is None


def test_missing_camera_shifts_or_excluded_edges_are_errors():
    cfg = _example_cfg()
    del cfg["dead_pixels"]["shifts"][3]
    with pytest.raises(KeyError, match="camera 3"):
        dp.parse_dead_pixel_settings(cfg, EXAMPLE_RUN.parent, [1, 2, 3])
    cfg = _example_cfg()
    del cfg["excluded"]
    with pytest.raises(KeyError, match="excluded"):
        dp.parse_dead_pixel_settings(cfg, EXAMPLE_RUN.parent, [1, 2, 3])


@pytest.mark.parametrize(
    "bad",
    [{"residual_window": 8}, {"max_line_ratio": 1.2}, {"residual_tolerance": 0}, {"max_shift": -1}],
)
def test_invalid_check_settings_are_refused(bad):
    params = {
        "max_shift": 3,
        "max_line_ratio": 0.5,
        "residual_window": 9,
        "residual_tolerance": 0.02,
    } | bad
    with pytest.raises(ValueError):
        dp.CheckSettings(**params)
