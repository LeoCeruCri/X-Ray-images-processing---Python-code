"""Quick check: time-averaged holdup image for each camera of one measurement.

Usage (from the repository root, with the environment active):

    python scripts/quick_holdup.py configs/local/my_run.yaml

This is the holdup of the time-averaged intensity, a quick check only: the
mean of the per-frame holdup (scripts/holdup_frames.py) is the result to use.

Writes ``<output_root>/<measurement>/camera N/mean_holdup.tif`` and a PNG
overview per camera. Dead pixel lines are interpolated and the excluded image
edges set to NaN; the holdup uses the two-point method
without scatter or beam-hardening correction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from xrayfb import dead_pixels as dp
from xrayfb import io
from xrayfb.config import load_config
from xrayfb.corrections import subtract_dark
from xrayfb.holdup import MIN_CONTRAST_LOG_RATIO, two_point_holdup
from xrayfb.run_checks import format_report, require_explicit_stop_if_incomplete, verify_run

# Display range of the overview figure (holdup is dimensionless).
PLOT_VMIN, PLOT_VMAX = -0.1, 1.1


def _mean(cfg, measurement_folder, camera: int, frame_range) -> np.ndarray:
    """Time-averaged image of one camera over ``frame_range``, read in blocks."""
    folder = io.camera_folder(measurement_folder, camera)
    last_frame = max(io.list_frames(folder))
    return io.mean_image(
        folder,
        frame_range.resolve(last_frame),
        block_size=cfg.block_size,
        first_valid_frame=cfg.first_valid_frame,
    )


def process_camera(cfg, dp_settings: dp.DeadPixelSettings, camera: int) -> np.ndarray:
    dark = _mean(cfg, cfg.dark, camera, cfg.reference_frames)
    empty = subtract_dark(_mean(cfg, cfg.empty, camera, cfg.reference_frames), dark)
    packed = subtract_dark(_mean(cfg, cfg.packed, camera, cfg.reference_frames), dark)
    meas = subtract_dark(_mean(cfg, cfg.measurement, camera, cfg.frames), dark)

    # Stop if the dead-line map does not fit this session's empty bed.
    start_line = cfg.acquisition.start_line
    dp.verify_line_positions(empty, dp_settings, camera, start_line)
    layout = dp_settings.layout(camera, empty.shape, start_line)
    # The interpolation is linear, so correcting the time averages equals averaging
    # corrected frames. (Per-frame holdup will need per-frame correction.)
    empty, packed, meas = (dp.correct_dead_lines(img, layout) for img in (empty, packed, meas))

    # Clip at 1 count so that the logarithm is defined; flagged pixels are rare
    # and appear as outliers in the figure.
    # Same minimum contrast as holdup_frames.py when the YAML has a holdup section.
    min_contrast = MIN_CONTRAST_LOG_RATIO if cfg.holdup is None else cfg.holdup.min_contrast
    holdup = two_point_holdup(
        np.maximum(meas, 1), np.maximum(empty, 1), np.maximum(packed, 1), min_contrast
    )
    return dp.mask_excluded(holdup, layout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg.dead_pixels is None:
        raise ValueError(f"{args.config}: the dead_pixels and excluded sections are missing")
    dp_settings = cfg.dead_pixels
    reports = verify_run(cfg)
    print(format_report(reports))
    require_explicit_stop_if_incomplete(cfg, reports)

    out_dir = cfg.output_root / cfg.measurement.relative_to(cfg.raw_root)
    for camera in cfg.cameras:
        holdup = process_camera(cfg, dp_settings, camera)
        cam_dir = out_dir / f"camera {camera}"
        io.write_image(holdup, cam_dir / "mean_holdup.tif", cfg.raw_root)

        fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
        im = ax.imshow(holdup, vmin=PLOT_VMIN, vmax=PLOT_VMAX, cmap="viridis")
        fig.colorbar(im, ax=ax, label="Holdup (-)")
        ax.set_title(f"Camera {camera}: time-averaged holdup")
        fig.savefig(cam_dir / "mean_holdup.png", dpi=150)
        plt.close(fig)
        print(f"Camera {camera}: median holdup {np.nanmedian(holdup):.3f} -> {cam_dir}")


if __name__ == "__main__":
    main()
