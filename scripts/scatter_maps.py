"""Cross-scatter maps of the empty and packed bed and their effect on the holdup.

Usage (from the repository root), with a ``scatter`` section in the YAML:

    .venv\\Scripts\\python.exe scripts\\scatter_maps.py configs\\local\\<run>.yaml

Any run of the campaign serves as YAML: the measurement itself is only used for the
settings checks. For each camera, in ``<output_root>/<empty folder>/scatter/camera N/``:

- ``scatter_empty.tif``, ``scatter_packed.tif``: cross-scatter (counts, dark-subtracted,
  dead lines interpolated);
- ``scatter_maps.png``: both maps, their difference and the predicted holdup error;
- ``scatter_summary.txt``: size of the scatter, share of the signal, drift, and
  predicted holdup error without correction and with one common map.

Statistics use the analysed pixels (minimum contrast) inside the height bands.
Nothing is corrected here: the numbers decide how to subtract the scatter from
the fluidized frames. The per-frame holdup does not use the maps yet.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from xrayfb import dead_pixels as dp
from xrayfb import io, scatter
from xrayfb.config import load_config
from xrayfb.corrections import subtract_dark
from xrayfb.holdup import make_references
from xrayfb.run_checks import format_report, verify_run
from xrayfb.settings import check_detector, check_image_rows, check_same_tubes, read_settings
from xrayfb.validation import bed_region

# Relative holdups at which the predicted error is tabulated; the map shows the middle one.
TEST_HOLDUPS = (0.25, 0.5, 0.75)
MAP_HOLDUP = 0.5
BEDS = ("empty", "packed")


def _frames(cfg, folder: Path) -> list[int]:
    available = io.list_frames(folder)
    selected = cfg.reference_frames.resolve(max(available))
    return io.select_frames(available, selected, cfg.first_valid_frame)


def _reference_mean(cfg, measurement: Path, camera: int) -> np.ndarray:
    folder = io.camera_folder(measurement, camera)
    return io.mean_image(folder, _frames(cfg, folder), cfg.block_size, cfg.first_valid_frame)


def check_scatter_folders(cfg, measurement_settings) -> None:
    """Settings checks of every scatter folder, before any averaging."""
    for bed in BEDS:
        for camera, folder in getattr(cfg.scatter, bed).items():
            name = f"scatter.{bed}, camera {camera}"
            acq = read_settings(folder)
            check_detector(name, acq, cfg.acquisition)
            check_same_tubes(name, acq, measurement_settings)
            scatter.check_scatter_sources(name, acq, camera)
            cam_folder = io.camera_folder(folder, camera)
            frames = _frames(cfg, cam_folder)
            image = io.read_frame(io.list_frames(cam_folder)[frames[0]])
            check_image_rows(name, acq, image.shape)
            print(
                f"  {name}: {acq.timestamp:%Y-%m-%d %H:%M:%S}, {len(frames)} frames, {folder.name}"
            )


def _range(values: np.ndarray, fmt: str) -> str:
    p5, p50, p95 = np.percentile(values, (5, 50, 95))
    return f"median {p50:{fmt}}, 5-95 % {p5:{fmt}} to {p95:{fmt}}"


def _figure(maps, bias: np.ndarray, region: np.ndarray, camera: int, path: Path) -> None:
    empty, packed = maps["empty"].mean, maps["packed"].mean
    diff = packed - empty
    top = float(np.percentile(np.stack([empty, packed])[:, region], 99))
    half_diff = float(np.percentile(np.abs(diff[region]), 99))
    half_bias = float(np.nanpercentile(np.abs(bias), 99))
    panels = [
        (empty, "Scatter, empty bed (counts)", 0.0, top, "viridis"),
        (packed, "Scatter, packed bed (counts)", 0.0, top, "viridis"),
        (diff, "Packed - empty (counts)", -half_diff, half_diff, "RdBu_r"),
        (bias, f"Holdup error at {MAP_HOLDUP:g}, uncorrected (-)", -half_bias, half_bias, "RdBu_r"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout="constrained")
    for ax, (image, title, vmin, vmax, cmap) in zip(axes.flat, panels, strict=True):
        fig.colorbar(ax.imshow(image, vmin=vmin, vmax=vmax, cmap=cmap), ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Column (bed height, distributor on the right)")
        ax.set_ylabel("Row (VROI)")
    fig.suptitle(f"Camera {camera}: cross-scatter")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def process_camera(cfg, camera: int, out_dir: Path) -> str:
    # References exactly as in holdup_frames.py.
    print("  averaging dark, empty and packed...", flush=True)
    dark = _reference_mean(cfg, cfg.dark, camera)
    signal = {
        bed: subtract_dark(_reference_mean(cfg, getattr(cfg, bed), camera), dark) for bed in BEDS
    }
    start_line = cfg.acquisition.start_line
    dp.verify_line_positions(signal["empty"], cfg.dead_pixels, camera, start_line)
    layout = cfg.dead_pixels.layout(camera, dark.shape, start_line)
    signal = {bed: dp.correct_dead_lines(image, layout) for bed, image in signal.items()}
    refs = make_references(
        signal["empty"], signal["packed"], cfg.holdup.min_contrast, dp.analysis_mask(layout)
    )
    region = refs.valid & bed_region(dark.shape, cfg.holdup.bands)
    if not region.any():
        raise ValueError(f"Camera {camera}: no analysed pixel in the band columns")

    cam_dir = out_dir / f"camera {camera}"
    maps = {}
    for bed in BEDS:
        print(f"  averaging the scatter of the {bed} bed...", flush=True)
        folder = io.camera_folder(getattr(cfg.scatter, bed)[camera], camera)
        maps[bed] = scatter.scatter_map(
            folder, _frames(cfg, folder), dark, layout, cfg.block_size, cfg.first_valid_frame
        )
        io.write_image(maps[bed].mean, cam_dir / f"scatter_{bed}.tif", cfg.raw_root)

    lines = [f"Camera {camera}: {int(region.sum())} analysed pixels in the band columns"]
    for bed in BEDS:
        s, i = maps[bed].mean[region], signal[bed][region]
        lines += [
            f"  {bed} bed ({maps[bed].n_frames} frames):",
            f"    signal (counts):        {_range(i, '.0f')}",
            f"    scatter (counts):       {_range(s, '.1f')}",
            f"    scatter / signal (%):   {_range(100 * s / i, '.2f')}",
            f"    drift, 2nd - 1st half:  {_range(maps[bed].drift[region], '+.2f')}",
        ]
    diff = (maps["packed"].mean - maps["empty"].mean)[region]
    lines.append(f"  scatter packed - empty (counts): {_range(diff, '+.1f')}")
    lines.append("  predicted holdup error (uncorrected | common map for the fluidized frames):")
    bias_map, lost = None, 0
    for holdup in TEST_HOLDUPS:
        bias = scatter.holdup_bias(
            signal["empty"], signal["packed"],
            maps["empty"].mean, maps["packed"].mean, region, holdup,
        )  # fmt: skip
        ok = np.isfinite(bias.uncorrected) & np.isfinite(bias.single_map)
        lines.append(
            f"    holdup {holdup:.2f}: {_range(bias.uncorrected[ok], '+.4f')}"
            f" | {_range(bias.single_map[ok], '+.4f')}"
        )
        if holdup == MAP_HOLDUP:
            bias_map = bias.uncorrected
            lost = int(region.sum() - ok.sum())
    lines.append(f"  pixels without primary signal after the subtraction: {lost}")
    _figure(maps, bias_map, region, camera, cam_dir / "scatter_maps.png")
    text = "\n".join(lines)
    (cam_dir / "scatter_summary.txt").write_text(text + "\n", encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    for section in ("dead_pixels", "holdup", "scatter"):
        if getattr(cfg, section) is None:
            raise ValueError(f"{args.config}: the {section} section is missing")
    reports = verify_run(cfg)
    print(format_report(reports))
    print("\nScatter recordings:")
    check_scatter_folders(cfg, reports["measurement"].settings)

    out_dir = cfg.output_root / cfg.empty.relative_to(cfg.raw_root) / "scatter"
    for camera in cfg.cameras:
        print(f"\nCamera {camera} (five averages, about a minute each)...", flush=True)
        print(process_camera(cfg, camera, out_dir))
    print(f"\nResults in {out_dir}")


if __name__ == "__main__":
    main()
