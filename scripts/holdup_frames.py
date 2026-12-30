"""Per-frame gas holdup of one measurement: mean and standard-deviation maps and
the holdup per height band over time.

Usage (from the repository root):

    .venv\\Scripts\\python.exe scripts\\holdup_frames.py configs\\local\\<run>.yaml

For each camera, in ``<output_root>/<measurement>/camera N/``:

- ``holdup_frames_mean.tif`` / ``.png``: time average of the per-frame holdup;
- ``holdup_frames_std.tif`` / ``.png``: its standard deviation over the frames;
- ``holdup_bands.csv``: one row per selected frame (frame, t = n / f, excluded
  flag, mean holdup of each height band; NaN in excluded frames);
- ``holdup_frames_summary.txt``: frames used and excluded, parameters and the
  difference to the holdup of the mean intensity (quick_holdup.py).

Processing per frame (xrayfb.frame_holdup): dark, dead pixel lines, two-point
holdup against the empty and packed references, NaN in the excluded edges and
below the minimum contrast. Frames listed in ``flagged_frames.csv``
(scripts/artifact_indicators.py) are excluded from every camera.

Cross-scatter (only with a ``scatter`` section in the YAML): the time-averaged
maps of both beds are recomputed here (about two minutes per camera); the
empty reference gets the empty-bed map, the packed reference the packed-bed map
and every measured frame the ``scatter.measurement_map``. Without the section
nothing is subtracted. No beam-hardening or dynamic-bias correction yet.

Optionally (``holdup.save_frames``) the per-frame holdup of a range of frames is
written as float16 to ``<folder>/<measurement>/camera N/holdup_frames.npy``
(2.4 MB per small-bed frame; ~19 GB per camera for a whole run).

Validation runs (empty against empty, packed against packed): set
``folders.measurement`` to the reference folder and choose ``frames`` disjoint
from ``reference_frames``; the script refuses overlapping frames.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from xrayfb import dead_pixels as dp
from xrayfb import frame_holdup as fh
from xrayfb import io, scatter
from xrayfb.artifacts import write_indicators_csv
from xrayfb.config import load_config
from xrayfb.corrections import subtract_dark
from xrayfb.holdup import HoldupReferences, make_references
from xrayfb.run_checks import format_report, require_explicit_stop_if_incomplete, verify_run

# Display range of the figures (holdup is dimensionless).
MEAN_VMIN, MEAN_VMAX = -0.1, 1.1
STD_VMAX_PERCENTILE = 99.5
PROGRESS_SECONDS = 30.0


def _frames(cfg, folder: Path, frame_range) -> list[int]:
    available = io.list_frames(folder)
    return io.select_frames(available, frame_range.resolve(max(available)), cfg.first_valid_frame)


def _mean(cfg, measurement_folder: Path, camera: int, frame_range) -> np.ndarray:
    folder = io.camera_folder(measurement_folder, camera)
    return io.mean_image(
        folder, _frames(cfg, folder, frame_range), cfg.block_size, cfg.first_valid_frame
    )


def _flagged_frames(cfg, out_dir: Path) -> np.ndarray:
    if not cfg.holdup.exclude_flagged_frames:
        print("WARNING: holdup.exclude_flagged_frames is false; no frame is excluded.")
        return np.array([], dtype=int)
    path = out_dir / "flagged_frames.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found: run scripts/artifact_indicators.py on this measurement first"
            " (or set holdup.exclude_flagged_frames: false)"
        )
    return fh.read_flagged_frames(path)


def _figure(image, path: Path, title: str, label: str, vmin, vmax, cmap) -> None:
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    im = ax.imshow(image, vmin=vmin, vmax=vmax, cmap=cmap)
    fig.colorbar(im, ax=ax, label=label)
    ax.set_title(title)
    ax.set_xlabel("Column (bed height, distributor on the right)")
    ax.set_ylabel("Row (VROI)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


@dataclass
class CameraSetup:
    """References of one camera, prepared before the long per-frame loop."""

    camera: int
    folder: Path
    selected: list[int]
    dark: np.ndarray
    refs: HoldupReferences
    layout: dp.LineLayout
    reference_frames: list[int]
    # Map subtracted from every measured frame; None without a scatter section.
    scatter: np.ndarray | None = None
    scatter_note: str = "none"


def prepare_camera(cfg, camera: int, out_dir: Path) -> CameraSetup:
    """Checks and references of one camera (a few minutes at most).

    Run for every camera before any per-frame processing, so that a problem in
    camera 3 does not appear after camera 1 has been processed.
    """
    hcfg = cfg.holdup
    folder = io.camera_folder(cfg.measurement, camera)
    selected = _frames(cfg, folder, cfg.frames)
    fh.check_disjoint_from_references(
        cfg.measurement,
        selected,
        {
            name: (ref, _frames(cfg, io.camera_folder(ref, camera), cfg.reference_frames))
            for name, ref in (("empty", cfg.empty), ("packed", cfg.packed))
        },
    )

    # References: time averages, dark-subtracted and with the dead lines interpolated
    # (linear, so correcting the average equals averaging corrected frames).
    ref_frames = _frames(cfg, io.camera_folder(cfg.empty, camera), cfg.reference_frames)
    dark = _mean(cfg, cfg.dark, camera, cfg.reference_frames)
    empty = subtract_dark(_mean(cfg, cfg.empty, camera, cfg.reference_frames), dark)
    packed = subtract_dark(_mean(cfg, cfg.packed, camera, cfg.reference_frames), dark)
    start_line = cfg.acquisition.start_line
    dp.verify_line_positions(empty, cfg.dead_pixels, camera, start_line)
    layout = cfg.dead_pixels.layout(camera, empty.shape, start_line)
    empty, packed = (dp.correct_dead_lines(img, layout) for img in (empty, packed))
    scatter_map, scatter_note = None, "none"
    if cfg.scatter is not None:
        print("  averaging the scatter maps of both beds...", flush=True)
        maps = scatter.camera_maps(cfg, camera, dark, layout)
        empty, packed = empty - maps["empty"].mean, packed - maps["packed"].mean
        scatter_map = maps[cfg.scatter.measurement_map].mean
        median = {bed: float(np.median(m.mean)) for bed, m in maps.items()}
        scatter_note = (
            f"empty ref - empty map (median {median['empty']:.0f} counts), packed ref -"
            f" packed map ({median['packed']:.0f}), frames - {cfg.scatter.measurement_map} map"
        )
        print(f"  scatter: {scatter_note}")
    refs = make_references(empty, packed, hcfg.min_contrast, dp.analysis_mask(layout))
    hcfg.bands.check_fits(empty.shape, layout.analysed_columns)
    n_valid = hcfg.bands.valid_pixels(refs.valid)
    empty_bands = [lab for lab, n in zip(hcfg.bands.labels(), n_valid) if n == 0]
    if empty_bands:
        print(f"  WARNING camera {camera}: bands without analysed pixels: {empty_bands}")
    cam_dir = out_dir / f"camera {camera}"
    n_no_signal = int(refs.no_signal.sum())
    print(
        f"  references: {len(ref_frames)} frames ({ref_frames[0]}-{ref_frames[-1]});"
        f" analysed pixels {int(refs.valid.sum())} of {refs.valid.size};"
        f" pixels without signal in a reference (left out): {n_no_signal}"
    )
    if n_no_signal:
        _no_signal_figure(empty, refs.no_signal, cam_dir / "reference_no_signal.png", camera)
        print(f"  map of those pixels: {cam_dir / 'reference_no_signal.png'}")
    return CameraSetup(
        camera, folder, selected, dark, refs, layout, ref_frames, scatter_map, scatter_note
    )


def _no_signal_figure(empty: np.ndarray, no_signal: np.ndarray, path: Path, camera: int) -> None:
    """Empty reference in grey with the pixels without signal in red."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.imshow(empty, cmap="gray", vmin=0, vmax=float(np.percentile(empty, 99.5)))
    rows, cols = np.nonzero(no_signal)
    ax.scatter(cols, rows, s=2, c="red", marker="s", linewidths=0)
    ax.set_title(f"Camera {camera}: {rows.size} pixels without signal (red)")
    ax.set_xlabel("Column (bed height, distributor on the right)")
    ax.set_ylabel("Row (VROI)")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def process_camera(cfg, setup: CameraSetup, flagged: np.ndarray, out_dir: Path) -> str:
    hcfg = cfg.holdup
    camera, folder, selected = setup.camera, setup.folder, setup.selected
    dark, refs, layout = setup.dark, setup.refs, setup.layout

    keep, excluded = fh.split_excluded(selected, flagged)

    cam_dir = out_dir / f"camera {camera}"
    stack = None
    if hcfg.save_frames is not None:
        to_save = list(hcfg.save_frames.frames.resolve(max(selected)))
        outside = sorted(set(to_save) - set(selected))
        if outside:
            raise ValueError(
                f"holdup.save_frames.frames must lie within frames; {len(outside)} frame(s)"
                f" outside (first {outside[0]})"
            )
        stack_dir = (
            hcfg.save_frames.folder / cfg.measurement.relative_to(cfg.raw_root) / cam_dir.name
        )
        size_gb = fh.FrameStackWriter.size_bytes(len(to_save), dark.shape) / 1e9
        print(f"  Saving {len(to_save)} frames ({size_gb:.2f} GB) to {stack_dir}")
        stack = fh.FrameStackWriter(
            stack_dir,
            to_save,
            np.isin(to_save, flagged),
            cfg.acquisition.framerate_hz,
            dark.shape,
            cfg.raw_root,
        )

    blocks = io.iter_blocks(folder, keep, cfg.block_size, cfg.first_valid_frame)
    blocks = io.with_progress(blocks, f"camera {camera}", len(keep), PROGRESS_SECONDS)
    try:
        result = fh.accumulate_frame_holdup(
            blocks, dark, refs, layout, hcfg.bands, hcfg.intensity_floor, stack, setup.scatter
        )
    finally:
        if stack is not None:
            stack.close()

    io.write_image(result.mean, cam_dir / "holdup_frames_mean.tif", cfg.raw_root)
    io.write_image(result.std, cam_dir / "holdup_frames_std.tif", cfg.raw_root)
    _figure(
        result.mean, cam_dir / "holdup_frames_mean.png",
        f"Camera {camera}: mean of per-frame holdup", "Holdup (-)",
        MEAN_VMIN, MEAN_VMAX, "viridis",
    )  # fmt: skip
    std_vmax = float(np.nanpercentile(result.std, STD_VMAX_PERCENTILE))
    _figure(
        result.std, cam_dir / "holdup_frames_std.png",
        f"Camera {camera}: standard deviation of per-frame holdup", "Holdup std (-)",
        0.0, std_vmax, "magma",
    )  # fmt: skip
    table = fh.band_table(selected, excluded, result, hcfg.bands, cfg.acquisition.framerate_hz)
    write_indicators_csv(cam_dir / "holdup_bands.csv", table, raw_root=cfg.raw_root)

    valid = refs.valid
    diff = (result.mean - result.holdup_of_mean)[valid]
    lines = [
        f"Camera {camera}",
        f"  measurement: {cfg.measurement}",
        (
            f"  frames selected: {len(selected)} ({selected[0]}-{selected[-1]},"
            f" step {cfg.frames.step}); used: {result.frames.size};"
            f" excluded as artefacts: {int(excluded.sum())}"
        ),
        (
            f"  reference frames: {len(setup.reference_frames)}"
            f" ({setup.reference_frames[0]}-{setup.reference_frames[-1]})"
        ),
        f"  min_contrast: {hcfg.min_contrast:g}; intensity_floor: {hcfg.intensity_floor:g}",
        f"  cross-scatter subtracted: {setup.scatter_note}",
        (
            f"  analysed pixels: {int(valid.sum())} of {valid.size};"
            f" without signal in a reference (left out): {int(refs.no_signal.sum())}"
        ),
        (
            f"  pixel values raised to the floor: {result.n_floored}"
            f" ({result.n_floored / (valid.sum() * result.frames.size):.2e} of analysed values)"
        ),
        f"  mean holdup: median {np.nanmedian(result.mean[valid]):.4f}",
        f"  std over frames: median {np.nanmedian(result.std[valid]):.4f}",
        (
            f"  mean holdup - holdup of mean intensity: median {np.median(diff):.4f},"
            f" 5-95 % {np.percentile(diff, 5):.4f} to {np.percentile(diff, 95):.4f}"
        ),
    ]
    text = "\n".join(lines)
    (cam_dir / "holdup_frames_summary.txt").write_text(text + "\n", encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    for section in ("dead_pixels", "holdup"):
        if getattr(cfg, section) is None:
            raise ValueError(f"{args.config}: the {section} section is missing")
    reports = verify_run(cfg)
    print(format_report(reports))
    require_explicit_stop_if_incomplete(cfg, reports)
    if cfg.scatter is not None:
        print("\nScatter recordings:")
        print("\n".join(scatter.check_recordings(cfg, reports["measurement"].settings)))
    else:
        print("\nNo scatter section: cross-scatter is not subtracted.")

    out_dir = cfg.output_root / cfg.measurement.relative_to(cfg.raw_root)
    flagged = _flagged_frames(cfg, out_dir)
    print(f"\nFrames flagged as artefacts (excluded in every camera): {flagged.size}")
    setups = []
    for camera in cfg.cameras:
        print(f"\nCamera {camera}: checks and references...", flush=True)
        setups.append(prepare_camera(cfg, camera, out_dir))
    for setup in setups:
        print(f"\nCamera {setup.camera}: per-frame holdup...", flush=True)
        print(process_camera(cfg, setup, flagged, out_dir))


if __name__ == "__main__":
    main()
