"""Compare the per-frame holdup of a validation run with its known value.

Usage (from the repository root), after scripts/holdup_frames.py on the same YAML:

    .venv\\Scripts\\python.exe scripts\\validate_holdup.py configs\\local\\<validation>.yaml

Validation runs (step 2): ``folders.measurement`` is the empty folder (expected
holdup 1) or the packed folder (expected 0), with ``frames`` disjoint from
``reference_frames``. Nothing is recomputed: the script reads, per camera,
``holdup_frames_mean.tif``, ``holdup_frames_std.tif`` and ``holdup_bands.csv``.

Statistics are taken over the analysed pixels inside the band columns
(``holdup.bands``). Per camera, in the same folder:

- ``validation_deviation.png``: mean holdup minus expected, colour range
  +/- ``validation.display_half_range``;
- ``validation_bands.png``: deviation of every band over time, and its
  time average per band;
- ``validation_summary.txt``.

A table comparing the cameras is printed at the end.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile

from xrayfb import validation as val
from xrayfb.config import load_config


def _deviation_figure(dev: np.ndarray, half: float, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    im = ax.imshow(dev, vmin=-half, vmax=half, cmap="RdBu_r")
    fig.colorbar(im, ax=ax, label="Mean holdup - expected (-)")
    ax.set_title(title)
    ax.set_xlabel("Column (bed height, distributor on the right)")
    ax.set_ylabel("Row (VROI)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _bands_figure(table, bstats, expected, half, path: Path, title: str) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), layout="constrained")
    keep = table["excluded"] == 0
    t = table["t_s"][keep]
    colours = plt.cm.viridis(np.linspace(0, 1, len(bstats.labels)))
    for label, colour in zip(bstats.labels, colours, strict=True):
        ax1.plot(t, table[label][keep] - expected, lw=0.4, color=colour)
    ax1.set_ylim(-half, half)
    ax1.set_xlabel("t (s)")
    ax1.set_ylabel("Band mean - expected (-)")
    ax1.set_title(f"{title} (colour: band, dark = first)")
    centres = [np.mean([int(x) for x in lab.split("_")[1:]]) for lab in bstats.labels]
    ax2.errorbar(centres, bstats.deviation, yerr=bstats.noise, fmt="o", ms=3, capsize=2)
    ax2.axhline(0.0, color="k", lw=0.8)
    ax2.set_xlabel("Band centre column (distributor on the right)")
    ax2.set_ylabel("Time-averaged deviation (-)\n(bars: std over frames)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def validate_camera(cfg, camera: int, cam_dir: Path) -> tuple[val.MapStats, val.BandStats, str]:
    vcfg, bands = cfg.validation, cfg.holdup.bands
    expected = vcfg.expected_holdup
    mean = tifffile.imread(cam_dir / "holdup_frames_mean.tif")
    std = tifffile.imread(cam_dir / "holdup_frames_std.tif")
    table = val.read_band_table(cam_dir / "holdup_bands.csv")
    labels = bands.labels()
    missing = [lab for lab in labels if lab not in table]
    if missing:
        raise ValueError(
            f"{cam_dir / 'holdup_bands.csv'} lacks {missing}: rerun holdup_frames.py"
            " with the current holdup.bands"
        )
    bstats = val.band_stats(table, labels, expected)
    region = val.bed_region(mean.shape, bands)
    mstats = val.map_stats(mean, std, expected, region, bstats.n_frames)

    dev_map = np.where(region, mean - expected, np.nan)
    title = f"Camera {camera}: expected holdup {expected:g}"
    _deviation_figure(dev_map, vcfg.display_half_range, cam_dir / "validation_deviation.png", title)
    _bands_figure(
        table, bstats, expected, vcfg.display_half_range,
        cam_dir / "validation_bands.png", title,
    )  # fmt: skip

    lines = [
        f"Camera {camera}: expected holdup {expected:g}",
        (
            f"  frames used: {bstats.n_frames}; analysed pixels in the band columns"
            f" {bands.start}-{bands.stop - 1}: {mstats.n_pixels}"
        ),
        "  mean holdup - expected:",
        (
            f"    mean {mstats.mean:+.4f}, median {mstats.median:+.4f},"
            f" 5-95 % {mstats.p5:+.4f} to {mstats.p95:+.4f}"
        ),
        f"    spatial spread (1.4826 MAD): {mstats.spatial_std:.4f}",
        (
            f"  single-frame noise per pixel (median std): {mstats.frame_std:.4f};"
            f" expected in the mean if frames were independent: {mstats.mean_std:.5f}"
        ),
        "  bands (time average - expected | std over frames | drift per min):",
    ]
    for lab, d, n, s in zip(
        labels, bstats.deviation, bstats.noise, bstats.drift_per_min, strict=True
    ):
        lines.append(f"    {lab:>14}: {d:+.4f} | {n:.5f} | {s:+.5f}")
    text = "\n".join(lines)
    (cam_dir / "validation_summary.txt").write_text(text + "\n", encoding="utf-8")
    return mstats, bstats, text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    for section in ("holdup", "validation"):
        if getattr(cfg, section) is None:
            raise ValueError(f"{args.config}: the {section} section is missing")
    out_dir = cfg.output_root / cfg.measurement.relative_to(cfg.raw_root)

    rows = []
    for camera in cfg.cameras:
        mstats, bstats, text = validate_camera(cfg, camera, out_dir / f"camera {camera}")
        print(text + "\n")
        rows.append((camera, mstats, bstats))

    print("Cameras compared (deviation from the expected holdup):")
    print(
        "  cam  median     5-95 %              spread  frame noise  max |band dev|  max |drift|/min"
    )
    for camera, m, b in rows:
        print(
            f"  {camera:>3}  {m.median:+.4f}  {m.p5:+.4f} to {m.p95:+.4f}  {m.spatial_std:.4f}"
            f"  {m.frame_std:.4f}       {np.nanmax(np.abs(b.deviation)):.4f}"
            f"          {np.nanmax(np.abs(b.drift_per_min)):.5f}"
        )


if __name__ == "__main__":
    main()
