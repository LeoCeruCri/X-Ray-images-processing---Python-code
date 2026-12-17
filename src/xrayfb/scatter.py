"""Cross-scatter maps of the empty and packed bed, and their weight in the holdup.

With the three sources on, each detector also receives photons of the two other
sources scattered by the column and the bed. The campaign has one recording per
detector and reference bed with only the two non-facing sources on (folders
``..._S23D1``: sources 2 and 3 on, detector 1). Its time average, minus the dark,
is the cross-scatter S of that detector, in counts, to be subtracted from the
dark-corrected intensity. No scaling is needed: both sources are on together.

This module computes the maps and estimates what they change; it does not
correct anything yet. Scatter from the facing source itself (forward scatter) is
not in these recordings and stays uncorrected.

Pixel-wise subtraction of the time-averaged scatter follows S. den Hartog (MEP
thesis, TU Delft, 2025, section 5.1.2). The maps are not smoothed: scatter and
signal share the gain of each pixel.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from xrayfb import dead_pixels as dp
from xrayfb import io
from xrayfb.settings import AcquisitionSettings


@dataclass(frozen=True)
class ScatterConfig:
    """Scatter recordings of each reference bed (``scatter`` section of the YAML).

    Attributes:
        empty, packed: Camera number -> measurement folder in which only the two
            sources that do not face that camera were on.
    """

    empty: dict[int, Path]
    packed: dict[int, Path]


def check_scatter_sources(name: str, settings: AcquisitionSettings, camera: int) -> None:
    """Raise unless only the two sources not facing ``camera`` were on.

    Source N faces detector N.
    """
    expected = tuple(tube != camera for tube in range(1, len(settings.tube_on) + 1))
    if settings.tube_on != expected:
        on = [i for i, state in enumerate(settings.tube_on, start=1) if state]
        raise ValueError(
            f"{name}: tubes on {on}; a scatter recording of camera {camera} needs every tube"
            f" on except {camera}"
        )
    if not settings.camera_on[camera - 1]:
        raise ValueError(f"{name}: camera {camera} was off")


@dataclass(frozen=True)
class ScatterMap:
    """Cross-scatter of one camera and bed.

    Attributes:
        mean: Time-averaged scatter (counts, dark-subtracted, dead lines
            interpolated). Negative values are kept, so that a dark that does
            not fit stays visible.
        drift: Mean of the second half of the frames minus the first half (counts).
        n_frames: Frames averaged.
    """

    mean: np.ndarray
    drift: np.ndarray
    n_frames: int


def scatter_map(
    folder: Path,
    frames: Sequence[int],
    dark: np.ndarray,
    layout: dp.LineLayout,
    block_size: int,
    first_valid_frame: int,
) -> ScatterMap:
    """Average the frames of one scatter recording (``<folder>`` = camera folder)."""
    half = len(frames) // 2
    if half == 0:
        raise ValueError("A scatter map needs at least two frames")
    first, second = (
        io.mean_image(folder, part, block_size, first_valid_frame).astype(np.float64)
        for part in (frames[:half], frames[half:])
    )
    mean = (first * half + second * (len(frames) - half)) / len(frames)
    if dark.shape != mean.shape:
        raise ValueError(f"Dark shape {dark.shape} does not match {mean.shape}")
    return ScatterMap(
        mean=dp.correct_dead_lines(mean - dark, layout),
        drift=dp.correct_dead_lines(second - first, layout),
        n_frames=len(frames),
    )


@dataclass(frozen=True)
class HoldupBias:
    """Effect of the scatter on the two-point holdup at one relative holdup.

    Attributes:
        uncorrected: (holdup without scatter correction) - (true holdup).
        single_map: Error left if the references are corrected with their own map
            but the fluidized frames with the mean of both maps.
    """

    uncorrected: np.ndarray
    single_map: np.ndarray


def holdup_bias(
    empty: np.ndarray,
    packed: np.ndarray,
    scatter_empty: np.ndarray,
    scatter_packed: np.ndarray,
    valid: np.ndarray,
    holdup: float,
) -> HoldupBias:
    """Predicted holdup error for a bed of relative holdup ``holdup``.

    Model: the primary beam (intensity minus scatter) follows Beer-Lambert and the
    scatter varies linearly with the holdup between the packed (0) and the empty
    (1) maps. Pixels outside ``valid``, or without primary signal in a reference,
    are NaN. The uncorrected error is 0 at holdup 0 and 1: the two references fix
    the ends, and the scatter only bends the scale in between.
    """
    primary_empty, primary_packed = empty - scatter_empty, packed - scatter_packed
    ok = valid & (primary_packed > 0) & (primary_empty > primary_packed)
    pe, pp, e, p, se, sp = (
        np.where(ok, image, np.nan).astype(np.float64)
        for image in (primary_empty, primary_packed, empty, packed, scatter_empty, scatter_packed)
    )
    primary = pe**holdup * pp ** (1 - holdup)
    measured = primary + sp + holdup * (se - sp)
    with np.errstate(invalid="ignore", divide="ignore"):
        uncorrected = np.log(measured / p) / np.log(e / p) - holdup
        corrected = measured - 0.5 * (se + sp)
        single = np.log(np.where(corrected > 0, corrected, np.nan) / pp) / np.log(pe / pp) - holdup
    return HoldupBias(uncorrected=uncorrected, single_map=single)
