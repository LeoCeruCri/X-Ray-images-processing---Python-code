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
4. the mean level of the excluded rows next to the first analysed row.

It writes ``<output_root>/<empty folder>/camera N/dead_pixel_check.png`` with
the profiles before and after the correction. Nothing is written in the raw
data. Exit status 1 if any check fails.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from xrayfb import dead_pixels as dp
from xrayfb import io
from xrayfb.config import load_config
from xrayfb.corrections import subtract_dark
from xrayfb.run_checks import format_report, verify_run

MAX_LISTED = 20  # minima printed per profile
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


def _plot(path: Path, camera: int, raw, fixed, layout: dp.LineLayout) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), layout="constrained")
    for ax, part, rows in (
        (axes[0], "top", layout.top_rows),
        (axes[1], "bottom", layout.bottom_rows),
    ):
        if not len(rows):
            ax.set_visible(False)
            continue
        ax.plot(dp.column_profile(raw, rows), **BEFORE_STYLE)
        ax.plot(dp.column_profile(fixed, rows), **AFTER_STYLE)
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


def check_camera(cfg, settings: dp.DeadPixelSettings, camera: int) -> bool:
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

    ex = layout.excluded_rows
    levels = ", ".join(f"{r}: {np.median(empty[r]):.0f}" for r in (*ex, ex.stop))
    print(f"  median level of excluded rows and first analysed row (counts): {levels}")

    out = (
        cfg.output_root
        / cfg.empty.relative_to(cfg.raw_root)
        / f"camera {camera}"
        / "dead_pixel_check.png"
    )
    if out.resolve().is_relative_to(cfg.raw_root.resolve()):
        raise PermissionError(f"Refusing to write inside the raw-data folder: {out}")
    _plot(out, camera, empty, fixed, layout)
    print(f"  figure: {out}\n")
    return all(c.ok for c in checks) and after.ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg.dead_pixels is None:
        raise ValueError(f"{args.config}: the dead_pixels and excluded_rows sections are missing")
    settings = cfg.dead_pixels
    print(format_report(verify_run(cfg)))
    print()
    results = {camera: check_camera(cfg, settings, camera) for camera in cfg.cameras}
    failed = [c for c, ok in results.items() if not ok]
    print("All dead-pixel checks passed." if not failed else f"Checks failed for cameras {failed}.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
