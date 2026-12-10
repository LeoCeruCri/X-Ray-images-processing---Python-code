"""Check the dead-line map against the empty-bed mean image of one session.

Usage (from the repository root):

    .venv\\Scripts\\python.exe scripts/check_dead_pixels.py configs/local/<run>.yaml

For each camera it uses the time-averaged, dark-corrected empty bed
(``reference_frames``) and prints:

1. the position check of each kind of line: configured shift, estimated
   shift and line ratios (I / I_interpolated; ~0 on a dead line, ~1 off it);
2. the local minima of the uncorrected profiles that are NOT on a mapped
   line (dead lines missing from the map);
3. the local minima left after the correction (must be none);
4. the median level of the first and last rows and columns (to locate bands
   without signal at the image edges);
5. with --rows / --columns, the profile values in chosen windows, to inspect
   a line in detail (e.g. --columns 768-781 --rows 408-422).

It writes in ``<output_root>/<empty folder>/camera N/``:

- ``dead_pixel_check.png``: profiles before and after the correction;
- ``empty_corrected.png``: the corrected empty-bed mean, one image pixel per
  PNG pixel, raw orientation (rows = horizontal position, columns = bed
  height), contrast stretched between the 1st and 99th percentiles;
- ``empty_lines_before.png`` / ``empty_lines_after.png``: the empty-bed mean
  divided by its 9 x 9 running median, grey scale from 0.85 to 1.15. Smooth
  intensity becomes uniform grey and 1-2 px lines stand out (dark = lower
  than the surroundings); edges of real structures also show.

Excluded rows and columns are drawn in dark red. Nothing is written in the raw
data. Exit status 1 if any check fails.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from scipy import ndimage

from xrayfb import dead_pixels as dp
from xrayfb import io
from xrayfb.config import load_config
from xrayfb.corrections import subtract_dark
from xrayfb.run_checks import format_report, verify_run

MAX_LISTED = 60  # minima printed per profile
STRETCH_PERCENTILES = (1, 99)  # contrast of empty_corrected.png
DETAIL_WINDOW = 9  # px, running median of the line-enhanced images
DETAIL_RANGE = (0.85, 1.15)  # grey scale of the line-enhanced images
EXCLUDED_COLOUR = "darkred"
EDGE_WIDTH = 16  # rows / columns reported at each image edge
# "Before" thin and grey underneath, "after" in colour on top, so that any dip
# left after the correction is visible.
BEFORE_STYLE = {"color": "0.6", "lw": 0.5, "zorder": 1, "label": "before"}
AFTER_STYLE = {"color": "tab:blue", "lw": 0.9, "zorder": 2, "label": "after"}


def _mean(cfg, folder: Path, camera: int) -> np.ndarray:
    cam = io.camera_folder(folder, camera)
    frames = cfg.reference_frames.resolve(max(io.list_frames(cam)))
    return io.mean_image(cam, frames, cfg.block_size, cfg.first_valid_frame)


def _fmt(minima: dict[int, float]) -> str:
    if not minima:
        return "none"
    items = [f"{k} ({v:.3f})" for k, v in list(minima.items())[:MAX_LISTED]]
    more = len(minima) - MAX_LISTED
    return ", ".join(items) + (f", ... (+{more})" if more > 0 else "")


def _span(r: range) -> str:
    return f"{r.start}-{r.stop - 1}"


def _levels(profile: np.ndarray, index: range) -> str:
    return ", ".join(f"{i}: {profile[i]:.0f}" for i in index if 0 <= i < profile.size)


def _window(text: str) -> range:
    """'768-781' -> range(768, 782)."""
    first, last = (int(v) for v in text.split("-"))
    if last < first:
        raise argparse.ArgumentTypeError(f"empty window {text!r}")
    return range(first, last + 1)


def _plot(path: Path, camera: int, raw, fixed, layout: dp.LineLayout) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), layout="constrained")
    for ax, part, rows in (
        (axes[0], "top", layout.top_rows),
        (axes[1], "bottom", layout.bottom_rows),
    ):
        if not len(rows):
            ax.set_visible(False)
            continue
        ax.plot(dp.column_profile(raw, rows, layout.excluded_columns), **BEFORE_STYLE)
        ax.plot(dp.column_profile(fixed, rows, layout.excluded_columns), **AFTER_STYLE)
        for c in sorted(dp.mapped_columns(layout, part)):
            ax.axvline(c, color="tab:red", lw=0.3, alpha=0.3, zorder=0)
        ax.set(
            xlabel="Column (px)",
            ylabel="Median intensity (counts)",
            title=f"Camera {camera}: column profile, {part} part (rows {rows.start}-{rows.stop - 1})",
        )
        ax.legend()
    ax = axes[2]
    ax.plot(dp.row_profile(raw, layout), **BEFORE_STYLE)
    ax.plot(dp.row_profile(fixed, layout), **AFTER_STYLE)
    for r in layout.seam_rows:
        ax.axvline(r, color="tab:red", lw=0.3, alpha=0.3, zorder=0)
    ax.axvspan(
        layout.excluded_rows.start, layout.excluded_rows.stop - 0.5, color="0.9", label="excluded"
    )
    ax.set(
        xlabel="Row (px)", ylabel="Median intensity (counts)", title=f"Camera {camera}: row profile"
    )
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grey_with_excluded() -> colors.Colormap:
    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad(EXCLUDED_COLOUR)
    return cmap


def line_detail(image: np.ndarray, layout: dp.LineLayout) -> np.ndarray:
    """Image divided by its running median (DETAIL_WINDOW px); NaN in excluded edges.

    The excluded edges are filled with the median of the analysed area before
    filtering so that their low values do not darken the neighbouring pixels.
    """
    valid = dp.analysis_mask(layout)
    filled = np.where(valid, image, np.median(image[valid]))
    baseline = ndimage.median_filter(filled, size=DETAIL_WINDOW, mode="nearest")
    with np.errstate(divide="ignore", invalid="ignore"):
        detail = filled / baseline
    return np.where(valid, detail, np.nan)


def _save_images(folder: Path, raw: np.ndarray, fixed: np.ndarray, layout: dp.LineLayout) -> None:
    """Corrected empty bed and line-enhanced views, one image pixel per PNG pixel."""
    cmap = _grey_with_excluded()
    shown = np.ma.masked_invalid(dp.mask_excluded(fixed, layout))
    lo, hi = np.percentile(shown.compressed(), STRETCH_PERCENTILES)
    plt.imsave(folder / "empty_corrected.png", shown, cmap=cmap, vmin=lo, vmax=hi)
    for name, img in (("before", raw), ("after", fixed)):
        detail = np.ma.masked_invalid(line_detail(img, layout))
        plt.imsave(
            folder / f"empty_lines_{name}.png",
            detail,
            cmap=cmap,
            vmin=DETAIL_RANGE[0],
            vmax=DETAIL_RANGE[1],
        )


def check_camera(
    cfg,
    settings: dp.DeadPixelSettings,
    camera: int,
    inspect_columns: list[range] = (),
    inspect_rows: list[range] = (),
) -> bool:
    dark = _mean(cfg, cfg.dark, camera)
    empty = subtract_dark(_mean(cfg, cfg.empty, camera), dark)
    start_line = cfg.acquisition.start_line

    checks = dp.check_line_positions(empty, settings, camera, start_line)
    print(dp.format_checks(camera, checks))

    layout = settings.layout(camera, empty.shape, start_line)
    before = dp.residual_minima(empty, layout, settings.check)
    unmapped_top = {
        k: v for k, v in before.columns_top.items() if k not in dp.mapped_columns(layout, "top")
    }
    unmapped_bot = {
        k: v
        for k, v in before.columns_bottom.items()
        if k not in dp.mapped_columns(layout, "bottom")
    }
    unmapped_rows = {k: v for k, v in before.rows.items() if k not in layout.seam_rows}
    print("  minima before correction not on a mapped line:")
    print(f"    columns, top part:    {_fmt(unmapped_top)}")
    print(f"    columns, bottom part: {_fmt(unmapped_bot)}")
    print(f"    rows:                 {_fmt(unmapped_rows)}")

    fixed = dp.correct_dead_lines(empty, layout)
    after = dp.residual_minima(fixed, layout, settings.check)
    print(f"  residual minima after correction [{'OK' if after.ok else 'FAIL'}]:")
    print(f"    columns, top part:    {_fmt(after.columns_top)}")
    print(f"    columns, bottom part: {_fmt(after.columns_bottom)}")
    print(f"    rows:                 {_fmt(after.rows)}")

    print(
        "  median level at the image edges (counts; excluded rows "
        f"{_span(layout.excluded_rows)}, columns {_span(layout.excluded_columns)}):"
    )
    rows = np.median(empty, axis=1)
    cols = np.median(empty, axis=0)
    print(f"    first rows:    {_levels(rows, range(EDGE_WIDTH))}")
    print(f"    last rows:     {_levels(rows, range(rows.size - EDGE_WIDTH, rows.size))}")
    print(f"    first columns: {_levels(cols, range(EDGE_WIDTH))}")
    print(f"    last columns:  {_levels(cols, range(cols.size - EDGE_WIDTH, cols.size))}")

    for window in inspect_columns:
        for part, part_rows in (("top", layout.top_rows), ("bottom", layout.bottom_rows)):
            if len(part_rows):
                p = dp.column_profile(empty, part_rows)
                print(f"  columns {_span(window)}, {part} part: {_levels(p, window)}")
    for window in inspect_rows:
        print(f"  rows {_span(window)}: {_levels(rows, window)}")

    folder = cfg.output_root / cfg.empty.relative_to(cfg.raw_root) / f"camera {camera}"
    if folder.resolve().is_relative_to(cfg.raw_root.resolve()):
        raise PermissionError(f"Refusing to write inside the raw-data folder: {folder}")
    _plot(folder / "dead_pixel_check.png", camera, empty, fixed, layout)
    _save_images(folder, empty, fixed, layout)
    print(f"  figures and images: {folder}\n")
    return all(c.ok for c in checks) and after.ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--columns",
        type=_window,
        nargs="*",
        default=[],
        metavar="FIRST-LAST",
        help="column windows whose profile values are printed",
    )
    parser.add_argument(
        "--rows",
        type=_window,
        nargs="*",
        default=[],
        metavar="FIRST-LAST",
        help="row windows whose profile values are printed",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg.dead_pixels is None:
        raise ValueError(f"{args.config}: the dead_pixels and excluded sections are missing")
    settings = cfg.dead_pixels
    print(format_report(verify_run(cfg)))
    print()
    results = {
        camera: check_camera(cfg, settings, camera, args.columns, args.rows)
        for camera in cfg.cameras
    }
    failed = [c for c, ok in results.items() if not ok]
    print("All dead-pixel checks passed." if not failed else f"Checks failed for cameras {failed}.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
