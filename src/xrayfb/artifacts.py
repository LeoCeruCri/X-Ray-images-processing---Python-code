"""Per-frame indicators of acquisition artefacts and the valid part of a run.

In runs with acquisition failures (e.g. Plate7_30Lmin) the images are correct
up to the failure, and the failure shows up as artefacts in the images. There
are no per-frame timestamps, so the cameras and the pressure signal are
synchronised by frame index (t = n / f): the valid part of a run ends before
the first frame with artefacts in *any* of the three cameras.

Indicators computed for every frame (all cheap, one pass over the run):

- ``mean``: mean intensity (counts).
- ``mean_abs_diff``: mean absolute difference to the previous frame (counts);
  ~0 for a frozen (repeated) frame, large for a jump.
- ``max_row_jump`` / ``max_col_jump``: largest change of a row / column mean
  with respect to the previous frame (counts); sensitive to bands, shifted or
  torn lines and partial frames.
- ``row_seam`` (profile, one value per pair of adjacent rows): mean over the
  columns of |I(r+1) - I(r)| in the same frame. Bubbles are continuous from
  one row to the next, so a band of rows taken from another frame shows up
  as a seam at its edges, whether the foreign content is older or newer.
- ``row_change`` (profile, one value per row): mean over the columns of
  |I_t(r) - I_{t-1}(r)|. A band copied from the previous frame gives ~0,
  which detector noise rules out in a healthy row. Scored as a ratio, not a
  z-score: the smallest row_change / (baseline median of that row) over the
  rows (``row_change_ratio``); flagged below ``min_row_change_ratio``.
  Each row (or row pair) is compared with its own behaviour in the baseline,
  so permanent dead rows (zero baseline) do not raise alarms. The row_seam
  score is the largest |robust z| over the row pairs (``row_seam_z``).
- ``zero_fraction`` / ``saturated_fraction``: fraction of pixels at 0 counts or
  at or above the saturation level. The saturated fraction is reported but
  does not flag frames (see ``FLAGGING_INDICATORS``).

Detection compares each indicator with a baseline window of the same run that
is known to be free of failures (robust z-score with median and MAD for the
continuous indicators, excess over the baseline median for the fractions).
All thresholds come from the run YAML and are provisional until calibrated on
complete runs.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from xrayfb.io import FrameBlock

CONTINUOUS_INDICATORS = ("mean", "mean_abs_diff", "max_row_jump", "max_col_jump")
FRACTION_INDICATORS = ("zero_fraction", "saturated_fraction")
INDICATORS = CONTINUOUS_INDICATORS + FRACTION_INDICATORS
# Indicators that can flag a frame. The saturated fraction is reported only:
# the air beside the column may saturate by design (tube settings were tuned
# for the column before the runs), so it does not mark acquisition failures.
# Row-profile indicators (2D: frames x rows), scored per row against the
# baseline; they flag frames with their own threshold (max_abs_row_z).
PROFILE_INDICATORS = ("row_seam", "row_change")
FLAGGING_INDICATORS = CONTINUOUS_INDICATORS + ("zero_fraction",) + PROFILE_INDICATORS
# Scale factor that makes the MAD a consistent estimator of the standard
# deviation for normally distributed data.
MAD_TO_STD = 1.4826


@dataclass(frozen=True)
class ArtifactThresholds:
    """Detection parameters (all from the run YAML).

    Attributes:
        saturation_level: Counts at which a pixel is taken as saturated.
        baseline_frames: Frame numbers assumed free of failures.
        max_abs_robust_z: Largest |robust z-score| accepted for the
            continuous indicators.
        max_excess_fraction: Largest increase of the zero / saturated pixel
            fraction over its baseline median.
        max_abs_row_z: Largest |robust z| accepted for any row pair of
            ``row_seam``.
        min_row_change_ratio: Smallest accepted ratio of a row's change to
            its baseline median (``row_change``; a copied row gives ~0).
        margin_frames: Frames removed before the first flagged frame.
    """

    saturation_level: float
    baseline_frames: range
    max_abs_robust_z: float
    max_excess_fraction: float
    max_abs_row_z: float
    min_row_change_ratio: float
    margin_frames: int


def block_indicators(
    block: np.ndarray, previous: np.ndarray | None, saturation_level: float
) -> dict[str, np.ndarray]:
    """Indicators of every frame of a block (n_frames, rows, cols).

    Differences are computed one frame at a time, so the extra memory is a
    couple of frames, not a block.

    Args:
        block: Images of consecutive frames.
        previous: Last frame of the previous block, or None at the start of
            the run (the difference indicators of the first frame are NaN).
        saturation_level: Counts at which a pixel is taken as saturated.
    """
    n_frames = block.shape[0]
    n_pixels = block.shape[1] * block.shape[2]
    n_rows = block.shape[1]
    out = {name: np.full(n_frames, np.nan) for name in INDICATORS}
    out["row_seam"] = np.full((n_frames, n_rows - 1), np.nan)
    out["row_change"] = np.full((n_frames, n_rows), np.nan)
    if previous is not None:
        prev_rows = previous.mean(axis=1, dtype=np.float64)
        prev_cols = previous.mean(axis=0, dtype=np.float64)
    for i, frame in enumerate(block):
        row_means = frame.mean(axis=1, dtype=np.float64)
        col_means = frame.mean(axis=0, dtype=np.float64)
        out["mean"][i] = frame.mean(dtype=np.float64)
        out["zero_fraction"][i] = np.count_nonzero(frame <= 0) / n_pixels
        out["saturated_fraction"][i] = np.count_nonzero(frame >= saturation_level) / n_pixels
        out["row_seam"][i] = np.abs(np.diff(frame, axis=0)).mean(axis=1, dtype=np.float64)
        if previous is not None:
            change = np.abs(frame - previous)
            out["mean_abs_diff"][i] = change.mean(dtype=np.float64)
            out["row_change"][i] = change.mean(axis=1, dtype=np.float64)
            out["max_row_jump"][i] = np.abs(row_means - prev_rows).max()
            out["max_col_jump"][i] = np.abs(col_means - prev_cols).max()
        previous, prev_rows, prev_cols = frame, row_means, col_means
    return out


def run_indicators(blocks: Iterable[FrameBlock], saturation_level: float) -> dict[str, np.ndarray]:
    """Indicators of every frame of a run, read block by block.

    The selected frames must be consecutive: the difference indicators
    compare each frame with the one read before it.

    Returns:
        Dict with ``frame`` (frame numbers) and one array per indicator.
    """
    parts: dict[str, list[np.ndarray]] = {"frame": []}
    previous = None
    last_frame = None
    for block in blocks:
        frames = block.frames
        expected_first = None if last_frame is None else last_frame + 1
        if np.any(np.diff(frames) != 1) or (
            expected_first is not None and frames[0] != expected_first
        ):
            raise ValueError("Artefact indicators need consecutive frames (step 1)")
        for name, values in block_indicators(block.data, previous, saturation_level).items():
            parts.setdefault(name, []).append(values)
        parts["frame"].append(frames)
        previous = block.data[-1]
        last_frame = int(frames[-1])
    if not parts["frame"]:
        raise ValueError("No frames")
    return {name: np.concatenate(values) for name, values in parts.items()}


def robust_z(values: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """(values - median) / (1.4826 MAD), with median and MAD of ``baseline``.

    NaN in either input is ignored in the statistics and kept in the output.
    A baseline with zero spread gives 0 where the value equals the median and
    +/-inf elsewhere.
    """
    median = np.nanmedian(baseline)
    spread = MAD_TO_STD * np.nanmedian(np.abs(baseline - median))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (values - median) / spread
    return np.where(values == median, 0.0, z)


def profile_score(profiles: np.ndarray, in_baseline: np.ndarray) -> np.ndarray:
    """Largest |robust z| over the rows of each frame.

    Each column of ``profiles`` (one row, or row pair, of the image) is scored
    against its own median and MAD over the baseline frames. Rows with no
    spread in the baseline (e.g. permanently dead rows) are ignored. Frames
    whose profile is all NaN (the first frame for ``row_change``) score NaN.
    """
    base = profiles[in_baseline]
    median = np.nanmedian(base, axis=0)
    spread = MAD_TO_STD * np.nanmedian(np.abs(base - median), axis=0)
    usable = spread > 0
    z = np.abs(profiles[:, usable] - median[usable]) / spread[usable]
    score = np.full(profiles.shape[0], np.nan)
    has_data = ~np.isnan(z).all(axis=1)
    score[has_data] = np.nanmax(z[has_data], axis=1)
    return score


def profile_min_ratio(profiles: np.ndarray, in_baseline: np.ndarray) -> np.ndarray:
    """Smallest value / (baseline median) over the rows of each frame.

    Rows whose baseline median is not positive (dead rows) are ignored.
    Frames whose profile is all NaN score NaN.
    """
    median = np.nanmedian(profiles[in_baseline], axis=0)
    usable = median > 0
    ratio = profiles[:, usable] / median[usable]
    score = np.full(profiles.shape[0], np.nan)
    has_data = ~np.isnan(ratio).all(axis=1)
    score[has_data] = np.nanmin(ratio[has_data], axis=1)
    return score


def flag_frames(
    indicators: Mapping[str, np.ndarray], thresholds: ArtifactThresholds
) -> dict[str, np.ndarray]:
    """Boolean flag per frame and per indicator (True = artefact suspected).

    Also returns ``any`` (True if any flagging indicator fires) and
    ``<name>_z`` with the robust z-scores of the continuous indicators,
    ``row_seam_z`` and ``row_change_ratio`` (per-frame row-profile scores).
    """
    frames = indicators["frame"]
    in_baseline = np.isin(frames, np.asarray(thresholds.baseline_frames))
    if not in_baseline.any():
        raise ValueError("No frame of the run lies in the baseline window")
    result: dict[str, np.ndarray] = {}
    for name in CONTINUOUS_INDICATORS:
        z = robust_z(indicators[name], indicators[name][in_baseline])
        result[f"{name}_z"] = z
        result[name] = np.abs(z) > thresholds.max_abs_robust_z  # NaN -> False
    for name in FRACTION_INDICATORS:
        excess = indicators[name] - np.median(indicators[name][in_baseline])
        result[name] = excess > thresholds.max_excess_fraction
    seam = profile_score(indicators["row_seam"], in_baseline)
    result["row_seam_z"] = seam
    result["row_seam"] = seam > thresholds.max_abs_row_z  # NaN -> False
    change = profile_min_ratio(indicators["row_change"], in_baseline)
    result["row_change_ratio"] = change
    result["row_change"] = change < thresholds.min_row_change_ratio  # NaN -> False
    result["any"] = np.logical_or.reduce([result[name] for name in FLAGGING_INDICATORS])
    return result


def flagged_ranges(frames: np.ndarray, flags: np.ndarray) -> list[tuple[int, int]]:
    """Runs of consecutive flagged frames as (first, last) frame numbers."""
    hits = frames[np.flatnonzero(flags)]
    if hits.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(hits) != 1)
    starts = np.concatenate([hits[:1], hits[breaks + 1]])
    ends = np.concatenate([hits[breaks], hits[-1:]])
    return [(int(a), int(b)) for a, b in zip(starts, ends, strict=True)]


def first_flagged_frame(frames: np.ndarray, flags: np.ndarray) -> int | None:
    """Frame number of the first flagged frame, or None if none is flagged."""
    hits = np.flatnonzero(flags)
    return None if hits.size == 0 else int(frames[hits[0]])


def valid_stop(first_flagged: Sequence[int | None], margin_frames: int) -> int | None:
    """Exclusive stop frame of the part of the run that is valid in every camera.

    Used for runs with lost frames only (decision of 2026-12-09): in complete
    runs the flagged frames are excluded one by one instead.

    Args:
        first_flagged: First flagged frame of each camera (None = no artefact).
        margin_frames: Frames removed before the earliest flagged frame.

    Returns:
        None if no camera has artefacts; otherwise ``min(first) - margin``.
    """
    if margin_frames < 0:
        raise ValueError("margin_frames must be >= 0")
    flagged = [f for f in first_flagged if f is not None]
    return None if not flagged else min(flagged) - margin_frames


def flagged_table(flagged: Mapping[int, np.ndarray]) -> dict[str, np.ndarray]:
    """Frames flagged in any camera, with one 0/1 column per camera.

    Args:
        flagged: camera -> frame numbers flagged in that camera.

    Returns:
        Columns ``frame`` (sorted union) and ``camera_<n>`` (1 if flagged there).
    """
    union = np.unique(np.concatenate([np.asarray(f, dtype=int) for f in flagged.values()]))
    table = {"frame": union}
    for camera, frames in flagged.items():
        table[f"camera_{camera}"] = np.isin(union, frames).astype(int)
    return table


def estimate_lag(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[int | None, float]:
    """Lag (frames) that maximises the correlation of ``b`` shifted against ``a``.

    A positive lag means that ``b`` lags behind ``a``: b[n + lag] ~ a[n].
    Both series are standardised first.

    Returns:
        (lag, correlation coefficient at that lag), or (None, NaN) if either
        series is constant (e.g. a frozen camera), where no lag is defined.
    """
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a and b must be 1D series of equal length")
    if not 0 <= max_lag < a.size // 2:
        raise ValueError("max_lag must be >= 0 and below half the series length")
    if a.std() == 0 or b.std() == 0:
        return None, float("nan")
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    best = (0, -np.inf)
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            r = np.mean(a[: a.size - lag] * b[lag:])
        else:
            r = np.mean(a[-lag:] * b[: b.size + lag])
        if r > best[1]:
            best = (lag, float(r))
    return best


def windowed_lag(
    a: np.ndarray, b: np.ndarray, window: int, max_lag: int
) -> list[tuple[int, int | None, float]]:
    """``estimate_lag`` in consecutive non-overlapping windows.

    Returns:
        List of (window start index, lag, correlation). A lag that departs
        from 0 after some window points to lost frames in one camera.
    """
    n = min(a.size, b.size)
    return [
        (start, *estimate_lag(a[start : start + window], b[start : start + window], max_lag))
        for start in range(0, n - window + 1, window)
    ]


def write_indicators_csv(path: Path, columns: Mapping[str, np.ndarray], raw_root: Path) -> None:
    """Write per-frame indicator columns (equal length) to a CSV file.

    Refuses any destination inside ``raw_root``.
    """
    if Path(path).resolve().is_relative_to(Path(raw_root).resolve()):
        raise PermissionError(f"Refusing to write inside the raw-data folder: {path}")
    names = list(columns)
    length = {len(columns[n]) for n in names}
    if len(length) != 1:
        raise ValueError("All columns must have the same length")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(names)
        for row in zip(*(columns[n] for n in names), strict=True):
            writer.writerow([_fmt(v) for v in row])


def _fmt(value) -> str:
    if isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.6g}"
