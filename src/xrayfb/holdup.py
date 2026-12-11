"""Gas holdup from attenuation, using empty-bed and packed-bed references.

Two-point method (Beer-Lambert, monochromatic approximation)::

    holdup = ln(I / I_packed) / ln(I_empty / I_packed)

holdup = 0 in the packed (fixed) bed and 1 in the empty bed. It is the gas
fraction *relative to the packed bed*; converting to absolute voidage needs
the packed-bed porosity. Beam hardening makes ln(I) non-linear in path
length, so this result is the uncorrected baseline.

``two_point_holdup`` works on whole arrays (e.g. time averages);
``make_references`` and ``holdup_from_intensity`` do the same per frame,
with the references prepared once and the frames processed in place.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Default of two_point_holdup only: pixels where empty and packed references
# differ by less than this log-ratio carry no attenuation contrast (e.g. outside
# the column) and are returned as NaN. The per-frame processing takes the value
# from the run YAML (holdup.min_contrast).
MIN_CONTRAST_LOG_RATIO = 1e-3


def two_point_holdup(
    meas: np.ndarray,
    empty: np.ndarray,
    packed: np.ndarray,
    min_contrast: float = MIN_CONTRAST_LOG_RATIO,
    clip: bool = False,
) -> np.ndarray:
    """Holdup per pixel from dark-corrected intensities.

    Args:
        meas: Measurement image or stack (..., rows, cols), dark-corrected.
        empty: Empty-bed reference (rows, cols), dark-corrected.
        packed: Packed-bed reference (rows, cols), dark-corrected.
        min_contrast: Minimum ln(empty/packed); pixels below it become NaN.
        clip: If True, clip to [0, 1]. Off by default so that out-of-range
            values (noise, calibration errors) stay visible during validation.

    Returns:
        New float array with the shape of ``meas``. Inputs are not modified.
    """
    if empty.shape != packed.shape or meas.shape[-2:] != empty.shape:
        raise ValueError("meas, empty and packed must share the image shape")
    for name, arr in (("meas", meas), ("empty", empty), ("packed", packed)):
        if np.any(arr <= 0):
            raise ValueError(f"{name} has non-positive intensities; check dark correction")

    denominator = np.log(empty / packed)
    valid = denominator > min_contrast
    with np.errstate(invalid="ignore", divide="ignore"):
        holdup = np.where(valid, np.log(meas / packed) / denominator, np.nan)
    if clip:
        holdup = np.clip(holdup, 0.0, 1.0)
    return holdup


# ------------------------------------------------------------ per-frame holdup


@dataclass(frozen=True)
class HoldupReferences:
    """Logarithmic form of the empty and packed references, for per-frame use.

    Attributes:
        log_packed: ln(I_packed), float32; NaN outside ``valid``.
        inv_log_contrast: 1 / ln(I_empty / I_packed), float32; NaN outside
            ``valid``, so the holdup is NaN there with no extra masking.
        valid: Analysed pixels: inside the analysis mask (excluded edges left
            out), with a positive signal in both references and with
            ln(I_empty / I_packed) above the minimum contrast.
        no_signal: Pixels inside the analysis mask where the empty or the
            packed reference is not positive after dark subtraction (left out).
    """

    log_packed: np.ndarray
    inv_log_contrast: np.ndarray
    valid: np.ndarray
    no_signal: np.ndarray


def make_references(
    empty: np.ndarray,
    packed: np.ndarray,
    min_contrast: float,
    analysis_mask: np.ndarray | None = None,
) -> HoldupReferences:
    """Prepare dark-corrected empty and packed references for ``holdup_from_intensity``.

    Args:
        empty, packed: Dark-subtracted, dead-line-corrected time averages.
        min_contrast: Minimum ln(I_empty / I_packed) of an analysed pixel. It
            also removes the edges without bed (no contrast), where the
            detector may saturate.
        analysis_mask: Boolean image, False in the excluded edges (whose
            intensities may be 0); None to analyse every pixel.

    Pixels where a reference is not positive are left out (``no_signal``)
    instead of raising, so that a few unexposed pixels do not stop a run.
    """
    if empty.shape != packed.shape:
        raise ValueError("empty and packed must share the image shape")
    if min_contrast <= 0:
        raise ValueError("min_contrast must be positive")
    mask = np.ones(empty.shape, bool) if analysis_mask is None else analysis_mask
    if mask.shape != empty.shape:
        raise ValueError("analysis_mask must have the image shape")
    # A reference at or below 0 counts after dark subtraction carries no transmitted
    # signal: the holdup is undefined there. Such pixels are left out and reported;
    # a large number of them points to a wrong dark or an unshielded region.
    no_signal = mask & ((empty <= 0) | (packed <= 0))
    usable = mask & ~no_signal

    with np.errstate(invalid="ignore", divide="ignore"):
        log_packed = np.where(usable, np.log(np.where(usable, packed, 1.0)), np.nan)
        log_empty = np.where(usable, np.log(np.where(usable, empty, 1.0)), np.nan)
    contrast = log_empty - log_packed
    valid = usable & (contrast > min_contrast)
    with np.errstate(invalid="ignore", divide="ignore"):
        inv = np.where(valid, 1.0 / contrast, np.nan)
    return HoldupReferences(
        log_packed=np.where(valid, log_packed, np.nan).astype(np.float32),
        inv_log_contrast=inv.astype(np.float32),
        valid=valid,
        no_signal=no_signal,
    )


def holdup_from_intensity(
    intensity: np.ndarray,
    refs: HoldupReferences,
    intensity_floor: float,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Two-point holdup of one image or a stack, NaN outside ``refs.valid``.

    Same result as ``two_point_holdup`` on the analysed pixels, computed with
    the references in logarithmic form and, with ``out``, in place (a block of
    frames is not copied).

    Args:
        intensity: Dark-corrected intensities (..., rows, cols).
        refs: From ``make_references``.
        intensity_floor: Intensities below it are raised to it first, so that
            the logarithm is defined.
        out: Optional float array of the same shape to write into (may be
            ``intensity`` itself).
    """
    if intensity.shape[-2:] != refs.valid.shape:
        raise ValueError("intensity does not match the reference shape")
    if intensity_floor <= 0:
        raise ValueError("intensity_floor must be positive")
    result = np.maximum(intensity, intensity_floor, out=out)
    np.log(result, out=result)
    result -= refs.log_packed
    result *= refs.inv_log_contrast
    return result
