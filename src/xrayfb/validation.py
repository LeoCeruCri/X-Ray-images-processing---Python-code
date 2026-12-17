"""Checks of the per-frame holdup against runs of known holdup.

Validation runs (step 2): the empty bed measured against itself (holdup = 1)
and the packed bed against itself (holdup = 0), with the reference and the
measurement taken from disjoint frames of the same folder. The functions read
nothing from disk; ``scripts/validate_holdup.py`` loads the outputs of
``scripts/holdup_frames.py`` and passes them here.

All statistics are restricted to the analysed pixels (finite holdup) inside the
columns covered by the height bands, i.e. the bed region chosen in the YAML.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xrayfb.frame_holdup import HeightBands

# Scale factor of the median absolute deviation to the standard deviation of a
# normal distribution.
MAD_TO_STD = 1.4826


@dataclass(frozen=True)
class MapStats:
    """Deviation of the time-averaged holdup from its expected value.

    Attributes:
        n_pixels: Analysed pixels in the band columns.
        mean, median: Of (mean holdup - expected) over those pixels.
        p5, p95: 5th and 95th percentiles of the same deviation.
        spatial_std: Robust spread of the deviation (1.4826 x MAD).
        frame_std: Median over the pixels of the standard deviation over frames
            (single-frame noise of one pixel).
        mean_std: ``frame_std / sqrt(n_frames)``: noise expected in the mean map
            if the frames were independent.
    """

    n_pixels: int
    mean: float
    median: float
    p5: float
    p95: float
    spatial_std: float
    frame_std: float
    mean_std: float


def bed_region(shape: tuple[int, int], bands: HeightBands) -> np.ndarray:
    """Boolean image, True in the columns covered by the bands."""
    region = np.zeros(shape, bool)
    region[:, bands.start : bands.stop] = True
    return region


def map_stats(
    mean: np.ndarray, std: np.ndarray, expected: float, region: np.ndarray, n_frames: int
) -> MapStats:
    """Statistics of the mean and standard-deviation maps inside ``region``."""
    if n_frames < 1:
        raise ValueError("n_frames must be positive")
    use = region & np.isfinite(mean)
    if not use.any():
        raise ValueError("No analysed pixel in the band columns")
    dev = mean[use].astype(np.float64) - expected
    median = float(np.median(dev))
    frame_std = float(np.nanmedian(std[use]))
    return MapStats(
        n_pixels=int(use.sum()),
        mean=float(dev.mean()),
        median=median,
        p5=float(np.percentile(dev, 5)),
        p95=float(np.percentile(dev, 95)),
        spatial_std=MAD_TO_STD * float(np.median(np.abs(dev - median))),
        frame_std=frame_std,
        mean_std=frame_std / np.sqrt(n_frames),
    )


@dataclass(frozen=True)
class BandStats:
    """Per-band behaviour over time, from ``holdup_bands.csv``.

    Attributes:
        labels: Band column names.
        deviation: Time average of (band mean - expected), per band.
        noise: Standard deviation of the band mean over frames, per band
            (includes any drift: a linear drift D over a run of length T adds
            (D T)^2 / 12 to the variance).
        drift_per_min: Slope of a straight line fitted to band mean vs time,
            per band (holdup units per minute).
        n_frames: Frames used (not excluded and finite).
    """

    labels: list[str]
    deviation: np.ndarray
    noise: np.ndarray
    drift_per_min: np.ndarray
    n_frames: int


def band_stats(table: dict[str, np.ndarray], labels: list[str], expected: float) -> BandStats:
    """Deviation, noise and linear drift of every band.

    Frames flagged as excluded are ignored; bands without data give NaN.
    """
    t = np.asarray(table["t_s"], dtype=np.float64)
    keep = np.asarray(table["excluded"]) == 0
    dev, noise, drift = [], [], []
    for label in labels:
        y = np.asarray(table[label], dtype=np.float64)
        ok = keep & np.isfinite(y)
        if ok.sum() < 3:
            dev.append(np.nan)
            noise.append(np.nan)
            drift.append(np.nan)
            continue
        dev.append(y[ok].mean() - expected)
        noise.append(y[ok].std(ddof=1))
        slope = np.polyfit(t[ok] / 60.0, y[ok], 1)[0]
        drift.append(slope)
    return BandStats(
        labels=list(labels),
        deviation=np.array(dev),
        noise=np.array(noise),
        drift_per_min=np.array(drift),
        n_frames=int(keep.sum()),
    )


def read_band_table(path) -> dict[str, np.ndarray]:
    """Read ``holdup_bands.csv`` into named float columns."""
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=np.float64, encoding="utf-8")
    if data.ndim == 0:
        data = data.reshape(1)
    return {name: np.asarray(data[name]) for name in data.dtype.names}
