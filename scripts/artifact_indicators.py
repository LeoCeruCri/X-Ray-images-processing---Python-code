"""Per-frame artefact indicators of one run and the frame where the valid part ends.

Usage (from the repository root):

    .venv\\Scripts\\python.exe scripts\\artifact_indicators.py configs\\local\\<run>.yaml

For each camera it writes ``<output_root>/<measurement>/camera N/frame_indicators.csv``
and, for the run, ``flagged_frames.csv`` (frames flagged in any camera)
(one row per frame: indicators, robust z-scores and flags; ~1 MB for 8100
frames) and prints a summary. In a complete run the flagged frames are
excluded one by one; in a run with lost frames it prints the exclusive stop
frame of the part valid in every camera (decision of 2026-12-09) and a cross-camera lag check of the
mean-intensity series (lag 0 in every window is expected while all cameras
are complete).

The run is first checked as in quick_holdup.py (settings files, VROI, fps,
tubes, image height); frames.stop: null is allowed here, since this script is
what finds the end of the valid part.

The thresholds in the YAML ``artifacts`` section are provisional: run this on
complete runs first and use the largest |z| and excess printed there to set them.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Iterator
from itertools import combinations
from pathlib import Path

import numpy as np

from xrayfb import artifacts, io
from xrayfb.config import load_config
from xrayfb.run_checks import format_report, verify_run


def thresholds_from_config(art) -> artifacts.ArtifactThresholds:
    return artifacts.ArtifactThresholds(
        saturation_level=art.saturation_level,
        baseline_frames=range(
            art.baseline_frames.start, art.baseline_frames.stop, art.baseline_frames.step
        ),
        max_abs_robust_z=art.max_abs_robust_z,
        max_excess_fraction=art.max_excess_fraction,
        max_abs_row_z=art.max_abs_row_z,
        min_row_change_ratio=art.min_row_change_ratio,
        margin_frames=art.margin_frames,
    )


# Longest list of flagged runs printed per camera; the CSV holds every frame.
MAX_RANGES_PRINTED = 40


def with_progress(
    blocks: Iterator[io.FrameBlock], label: str, n_frames: int, interval_s: float
) -> Iterator[io.FrameBlock]:
    """Pass blocks through, printing frames done, elapsed time and an estimate
    of the time left at most every ``interval_s`` seconds (and at the end)."""
    start = last_print = time.perf_counter()
    done = 0
    for block in blocks:
        yield block
        done += block.frames.size
        now = time.perf_counter()
        if now - last_print >= interval_s or done == n_frames:
            elapsed = now - start
            left = elapsed / done * (n_frames - done)
            print(
                f"  {label}: {done}/{n_frames} frames, {elapsed / 60:.1f} min elapsed,"
                f" ~{left / 60:.1f} min left",
                flush=True,
            )
            last_print = now


def analyse_camera(cfg, camera: int, thresholds, progress_s: float) -> tuple[dict, dict]:
    folder = io.camera_folder(cfg.measurement, camera)
    if cfg.frames.step != 1:
        raise ValueError("Artefact indicators need frames.step = 1")
    frames = cfg.frames.resolve(max(io.list_frames(folder)))
    blocks = io.iter_blocks(folder, frames, cfg.block_size, cfg.first_valid_frame)
    blocks = with_progress(blocks, f"camera {camera}", len(frames), progress_s)
    indicators = artifacts.run_indicators(blocks, thresholds.saturation_level)
    flags = artifacts.flag_frames(indicators, thresholds)
    return indicators, flags


def print_camera_summary(camera: int, indicators: dict, flags: dict, thresholds) -> int | None:
    frames = indicators["frame"]
    print(f"\nCamera {camera}: frames {frames[0]}-{frames[-1]} ({frames.size} read)")
    in_base = np.isin(frames, np.asarray(thresholds.baseline_frames))
    for name in artifacts.CONTINUOUS_INDICATORS:
        z = np.abs(flags[f"{name}_z"])
        print(
            f"  {name:<18} max|z| baseline {np.nanmax(z[in_base]):8.2f}"
            f"   whole run {np.nanmax(z):8.2f}   flagged frames {int(flags[name].sum())}"
        )
    seam = flags["row_seam_z"]
    print(
        f"  {'row_seam':<18} max row|z| baseline {np.nanmax(seam[in_base]):6.2f}"
        f"   whole run {np.nanmax(seam):8.2f}   flagged frames {int(flags['row_seam'].sum())}"
    )
    ratio = flags["row_change_ratio"]
    print(
        f"  {'row_change':<18} min ratio baseline {np.nanmin(ratio[in_base]):6.3f}"
        f"   whole run {np.nanmin(ratio):8.3f}   flagged frames {int(flags['row_change'].sum())}"
    )
    for name in artifacts.FRACTION_INDICATORS:
        excess = indicators[name] - np.median(indicators[name][in_base])
        note = "" if name in artifacts.FLAGGING_INDICATORS else "   (reported only)"
        print(
            f"  {name:<18} max excess {np.max(excess):.2e}"
            f"   flagged frames {int(flags[name].sum())}{note}"
        )
    first = artifacts.first_flagged_frame(frames, flags["any"])
    ranges = artifacts.flagged_ranges(frames, flags["any"])
    if not ranges:
        print("  no frame flagged")
        return first
    print(f"  flagged frames: {int(flags['any'].sum())} in {len(ranges)} run(s)")
    for a, b in ranges[:MAX_RANGES_PRINTED]:
        idx = np.flatnonzero((frames >= a) & (frames <= b))
        which = [n for n in artifacts.FLAGGING_INDICATORS if flags[n][idx].any()]
        span = f"{a}" if a == b else f"{a}-{b}"
        print(f"    {span:<12} ({', '.join(which)})")
    if len(ranges) > MAX_RANGES_PRINTED:
        print(f"    ... {len(ranges) - MAX_RANGES_PRINTED} more runs (see the CSV)")
    return first


def print_lag_check(
    means: dict[int, np.ndarray], first_frame: int, window: int, max_lag: int
) -> None:
    print(f"\nCross-camera lag of the mean intensity (windows of {window} frames):")
    print("  first frame of window:lag (correlation)")
    for cam_a, cam_b in combinations(sorted(means), 2):
        n = min(means[cam_a].size, means[cam_b].size)
        rows = artifacts.windowed_lag(means[cam_a][:n], means[cam_b][:n], window, max_lag)
        text = "  ".join(
            f"{first_frame + start}:{'const' if lag is None else f'{lag:+d}'}({r:.2f})"
            for start, lag, r in rows
        )
        print(f"  cameras {cam_a}-{cam_b}  {text}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--progress-seconds",
        type=float,
        default=30.0,
        help="Seconds between progress lines (default 30).",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg.artifacts is None:
        raise SystemExit("The YAML has no 'artifacts' section")
    thresholds = thresholds_from_config(cfg.artifacts)
    # Same checks as before any processing; an incomplete measurement is
    # expected here (this script finds where its valid part ends).
    reports = verify_run(cfg)
    print(format_report(reports))
    complete = all(reports["measurement"].complete.values())
    print(
        "\nComputing indicators (reads every frame of every camera; on an external"
        " disk this takes several minutes per camera)...",
        flush=True,
    )

    out_dir = cfg.output_root / cfg.measurement.relative_to(cfg.raw_root)

    first_flagged, means, flagged = [], {}, {}
    for camera in cfg.cameras:
        indicators, flags = analyse_camera(cfg, camera, thresholds, args.progress_seconds)
        artifacts.write_indicators_csv(
            out_dir / f"camera {camera}" / "frame_indicators.csv",
            {k: v for k, v in {**indicators, **flags}.items() if np.ndim(v) == 1},
            raw_root=cfg.raw_root,
        )
        first_flagged.append(print_camera_summary(camera, indicators, flags, thresholds))
        means[camera] = indicators["mean"]
        flagged[camera] = indicators["frame"][flags["any"]]

    table = artifacts.flagged_table(flagged)
    artifacts.write_indicators_csv(out_dir / "flagged_frames.csv", table, raw_root=cfg.raw_root)
    if complete:
        # Complete run: no frame was lost, so the index-based synchronisation
        # holds everywhere; artefacts are isolated and excluded one by one.
        print(
            f"\nComplete run: no truncation. {table['frame'].size} frame(s) flagged in any"
            " camera, to be excluded (flagged_frames.csv)."
        )
    else:
        # Lost frames: the cameras drift apart after the first failure.
        stop = artifacts.valid_stop(first_flagged, thresholds.margin_frames)
        print(
            "\nIncomplete run. Valid in every camera:",
            "whole run" if stop is None else f"frames < {stop}",
        )
    print_lag_check(
        means, cfg.frames.start, cfg.artifacts.lag_window_frames, cfg.artifacts.max_lag_frames
    )


if __name__ == "__main__":
    main()
