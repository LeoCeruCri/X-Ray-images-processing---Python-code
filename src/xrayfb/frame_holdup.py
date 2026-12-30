"""Per-frame gas holdup of one camera, accumulated over a run.

The time-averaged holdup is the mean of the per-frame holdup, not the holdup
of the time-averaged intensity: the logarithm is non-linear, so the two differ
wherever the intensity fluctuates (bubbles passing). ``scripts/quick_holdup.py``
computes the latter as a quick check only.

Processing of each frame, in this order:

1. dark subtraction (time-averaged dark of the same session);
2. interpolation of the dead pixel lines (``xrayfb.dead_pixels``);
3. subtraction of the time-averaged cross-scatter map, pixel by pixel, when the
   YAML has a ``scatter`` section (``xrayfb.scatter``);
4. intensities below ``intensity_floor`` raised to it, so that the logarithm
   is defined (the number of such pixels is counted and reported);
5. two-point holdup against the empty and packed references
   (``xrayfb.holdup``), NaN outside the analysed pixels (excluded edges and
   pixels below the minimum contrast).

Frames flagged by ``scripts/artifact_indicators.py`` are never read; their
rows in the height-band table hold NaN, so that the table keeps one row per
frame and t = n / f stays valid for the synchronisation with the pressure.

Memory: one block of frames is held twice (the dead-line correction returns a
copy), plus a few full-size float64 maps. Every reduction is accumulated in
float64. Raw data are never modified.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from xrayfb import dead_pixels as dp
from xrayfb.holdup import HoldupReferences, holdup_from_intensity
from xrayfb.io import ACCUMULATOR_DTYPE, FrameBlock

# Type of the optional per-frame holdup stack on disk (decision 2026-12-03:
# 16 bits). float16 resolves ~5e-4 near holdup = 1, below the noise of one frame.
STACK_DTYPE = np.float16


# ----------------------------------------------------------------- height bands


@dataclass(frozen=True)
class HeightBands:
    """Contiguous bands of image columns (bed height, raw orientation).

    Band k covers columns ``start + k * width`` to ``start + (k + 1) * width``
    (exclusive). Columns grow towards the distributor (decision 2026-12-09),
    so band 0 is the highest one when ``start`` is small.
    """

    start: int
    width: int
    count: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.width < 1 or self.count < 1:
            raise ValueError(f"bands need start >= 0, width >= 1 and count >= 1, got {self}")

    @property
    def stop(self) -> int:
        return self.start + self.width * self.count

    def edges(self) -> list[tuple[int, int]]:
        """(first column, stop column) of every band."""
        return [
            (self.start + k * self.width, self.start + (k + 1) * self.width)
            for k in range(self.count)
        ]

    def labels(self) -> list[str]:
        """Column names of the band table, e.g. ``col_36_86``."""
        return [f"col_{a}_{b}" for a, b in self.edges()]

    def check_fits(self, shape: tuple[int, int], analysed_columns: range) -> None:
        """Refuse bands outside the image or inside the excluded columns."""
        if self.start < analysed_columns.start or self.stop > shape[1]:
            raise ValueError(
                f"bands cover columns {self.start}-{self.stop - 1}; they must lie within"
                f" the analysed columns {analysed_columns.start}-{shape[1] - 1}"
            )

    def valid_pixels(self, valid: np.ndarray) -> np.ndarray:
        """Number of analysed pixels in each band, from a boolean (rows, cols) mask."""
        region = valid[:, self.start : self.stop]
        return region.reshape(valid.shape[0], self.count, self.width).sum(axis=(0, 2))

    def means(self, alpha: np.ndarray, valid: np.ndarray, n_valid: np.ndarray) -> np.ndarray:
        """Mean holdup over the valid pixels of each band, for one frame (rows, cols).

        Bands without valid pixels give NaN.
        """
        region = np.where(valid, alpha, 0.0)[:, self.start : self.stop]
        sums = region.reshape(alpha.shape[0], self.count, self.width).sum(
            axis=(0, 2), dtype=ACCUMULATOR_DTYPE
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n_valid > 0, sums / n_valid, np.nan)


# ------------------------------------------------------------- running moments


class RunningMoments:
    """Per-pixel mean and standard deviation of a sequence of images.

    Welford's update, frame by frame, in float64: numerically stable for long
    runs and without any full-size float64 copy of a block.
    """

    def __init__(self, shape: tuple[int, int]) -> None:
        self.count = 0
        self._mean = np.zeros(shape, dtype=ACCUMULATOR_DTYPE)
        self._m2 = np.zeros(shape, dtype=ACCUMULATOR_DTYPE)

    def add(self, image: np.ndarray) -> None:
        if image.shape != self._mean.shape:
            raise ValueError(f"image shape {image.shape}, expected {self._mean.shape}")
        self.count += 1
        delta = image - self._mean
        self._mean += delta / self.count
        self._m2 += delta * (image - self._mean)

    @property
    def mean(self) -> np.ndarray:
        if self.count == 0:
            raise ValueError("No frames accumulated")
        return self._mean.copy()

    def std(self, ddof: int = 1) -> np.ndarray:
        """Standard deviation over the frames (sample, ddof = 1, by default)."""
        if self.count <= ddof:
            return np.full(self._mean.shape, np.nan)
        return np.sqrt(self._m2 / (self.count - ddof))


# ------------------------------------------------------------ flagged frames


def read_flagged_frames(path: Path) -> np.ndarray:
    """Frame numbers in the ``frame`` column of ``flagged_frames.csv``.

    The file is written by ``scripts/artifact_indicators.py`` and lists the
    frames flagged in any camera; they are excluded from every camera, so that
    the three cameras keep the same set of instants.
    """
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "frame" not in reader.fieldnames:
            raise ValueError(f"{path}: no 'frame' column")
        return np.array(sorted({int(row["frame"]) for row in reader}), dtype=int)


def split_excluded(selected: Sequence[int], flagged: Iterable[int]) -> tuple[list[int], np.ndarray]:
    """Frames to read, and a mask over ``selected`` (True = excluded)."""
    excluded = np.isin(np.asarray(selected, dtype=int), np.asarray(list(flagged), dtype=int))
    keep = [f for f, ex in zip(selected, excluded, strict=True) if not ex]
    if not keep:
        raise ValueError("Every selected frame is flagged; nothing to process")
    return keep, excluded


def check_disjoint_from_references(
    measurement: Path,
    frames: Sequence[int],
    references: dict[str, tuple[Path, Sequence[int]]],
) -> None:
    """Refuse a measurement that reuses the frames of one of its references.

    In the validation runs (empty against empty, packed against packed) the
    measurement folder is a reference folder; the frames averaged into the
    reference would otherwise also be measured, which biases the result
    towards perfect agreement.
    """
    for name, (folder, ref_frames) in references.items():
        if Path(folder).resolve() == Path(measurement).resolve():
            shared = sorted(set(frames) & set(ref_frames))
            if shared:
                raise ValueError(
                    f"The measurement is the {name} folder and shares {len(shared)} frame(s)"
                    f" with reference_frames (first {shared[0]}): choose disjoint frames"
                )


# --------------------------------------------------------------- frame stack


class FrameStackWriter:
    """Per-frame holdup of a range of frames, written to disk as float16.

    Files (never overwritten):

    - ``holdup_frames.npy``: array (n_frames, rows, cols), ``STACK_DTYPE``,
      memory-mapped, so blocks are written as they are computed. Frames
      excluded as artefacts are left as NaN.
    - ``holdup_frames_index.csv``: frame number, time (s) and excluded flag of
      each layer.
    """

    ARRAY_NAME = "holdup_frames.npy"
    INDEX_NAME = "holdup_frames_index.csv"

    def __init__(
        self,
        folder: Path,
        frames: Sequence[int],
        excluded: np.ndarray,
        framerate_hz: float,
        shape: tuple[int, int],
        raw_root: Path,
    ) -> None:
        folder = Path(folder)
        if folder.resolve().is_relative_to(Path(raw_root).resolve()):
            raise PermissionError(f"Refusing to write inside the raw-data folder: {folder}")
        if len(frames) == 0:
            raise ValueError("No frames to save")
        array_path, index_path = folder / self.ARRAY_NAME, folder / self.INDEX_NAME
        for path in (array_path, index_path):
            if path.exists():
                raise FileExistsError(f"{path} exists; move or delete it first")
        folder.mkdir(parents=True, exist_ok=True)
        self.path = array_path
        self._row = {int(f): i for i, f in enumerate(frames)}
        self._stack = np.lib.format.open_memmap(
            array_path, mode="w+", dtype=STACK_DTYPE, shape=(len(frames), *shape)
        )
        self._stack[:] = np.nan
        with open(index_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["layer", "frame", "t_s", "excluded"])
            for i, (f, ex) in enumerate(zip(frames, excluded, strict=True)):
                writer.writerow([i, int(f), f"{f / framerate_hz:.6f}", int(ex)])

    @staticmethod
    def size_bytes(n_frames: int, shape: tuple[int, int]) -> int:
        return n_frames * shape[0] * shape[1] * np.dtype(STACK_DTYPE).itemsize

    def write(self, frames: np.ndarray, alpha: np.ndarray) -> None:
        """Store the layers of ``frames`` that belong to the saved range."""
        for f, layer in zip(frames, alpha, strict=True):
            row = self._row.get(int(f))
            if row is not None:
                self._stack[row] = layer.astype(STACK_DTYPE)

    def close(self) -> None:
        self._stack.flush()
        del self._stack


# ------------------------------------------------------------------ pipeline


@dataclass
class FrameHoldupResult:
    """What ``accumulate_frame_holdup`` returns for one camera.

    Attributes:
        mean: Time average of the per-frame holdup (rows, cols), float32.
        std: Its standard deviation over the frames (ddof = 1), float32.
        holdup_of_mean: Holdup of the time-averaged intensity, for comparison
            with ``mean`` (the difference shows the effect of the logarithm).
        frames: Frame numbers processed (flagged frames excluded).
        band_values: Mean holdup per height band, shape (len(frames), n_bands).
        n_floored: Analysed pixels raised to ``intensity_floor``, over all frames.
    """

    mean: np.ndarray
    std: np.ndarray
    holdup_of_mean: np.ndarray
    frames: np.ndarray
    band_values: np.ndarray
    n_floored: int


def correct_block(
    block: FrameBlock,
    dark: np.ndarray,
    layout: dp.LineLayout | None,
    scatter: np.ndarray | None = None,
) -> np.ndarray:
    """Dark-subtracted (clipped at 0), dead-line-corrected and scatter-subtracted
    intensities of a block.

    ``scatter`` is a time-averaged map (dark already subtracted, dead lines
    interpolated), subtracted pixel by pixel from every frame. Values may become
    negative; ``intensity_floor`` handles them later and they are counted.
    ``block.data`` is a fresh array read from disk; it is modified in place.
    """
    if dark.shape != block.data.shape[-2:]:
        raise ValueError(f"Dark shape {dark.shape} does not match {block.data.shape[-2:]}")
    if scatter is not None and scatter.shape != dark.shape:
        raise ValueError(f"Scatter shape {scatter.shape} does not match {dark.shape}")
    data = block.data
    data -= dark
    np.maximum(data, 0.0, out=data)
    if layout is not None:
        data = dp.correct_dead_lines(data, layout)
    if scatter is not None:
        data -= scatter
    return data


def accumulate_frame_holdup(
    blocks: Iterable[FrameBlock],
    dark: np.ndarray,
    refs: HoldupReferences,
    layout: dp.LineLayout | None,
    bands: HeightBands,
    intensity_floor: float,
    stack: FrameStackWriter | None = None,
    scatter: np.ndarray | None = None,
) -> FrameHoldupResult:
    """Per-frame holdup of every block, reduced to maps and a height-band table.

    Args:
        blocks: Frames of one camera (``io.iter_blocks``), flagged frames left out.
        dark: Time-averaged dark image of the same session.
        refs: Empty and packed references (``holdup.make_references``), built
            from dark-subtracted, dead-line-corrected time averages.
        layout: Dead-line layout of this camera, or None to skip the correction.
        bands: Height bands of the table.
        intensity_floor: Lowest intensity (counts) passed to the logarithm.
        stack: Optional writer of the per-frame holdup.
        scatter: Optional cross-scatter map subtracted from every frame.
    """
    if intensity_floor <= 0:
        raise ValueError("intensity_floor must be positive")
    shape = refs.valid.shape
    if layout is not None:
        bands.check_fits(shape, layout.analysed_columns)
    else:
        bands.check_fits(shape, range(shape[1]))
    n_valid = bands.valid_pixels(refs.valid)

    alpha_moments = RunningMoments(shape)
    intensity_moments = RunningMoments(shape)
    frames, band_rows, n_floored = [], [], 0
    for block in blocks:
        intensity = correct_block(block, dark, layout, scatter)
        for image in intensity:
            intensity_moments.add(image)
        n_floored += int(np.count_nonzero((intensity < intensity_floor) & refs.valid))
        alpha = holdup_from_intensity(intensity, refs, intensity_floor, out=intensity)
        for image in alpha:
            alpha_moments.add(image)
            band_rows.append(bands.means(image, refs.valid, n_valid))
        if stack is not None:
            stack.write(block.frames, alpha)
        frames.extend(int(f) for f in block.frames)

    if not frames:
        raise ValueError("No frames to process")
    mean_intensity = intensity_moments.mean
    holdup_of_mean = holdup_from_intensity(mean_intensity, refs, intensity_floor)
    return FrameHoldupResult(
        mean=alpha_moments.mean.astype(np.float32),
        std=alpha_moments.std().astype(np.float32),
        holdup_of_mean=holdup_of_mean.astype(np.float32),
        frames=np.asarray(frames, dtype=int),
        band_values=np.asarray(band_rows, dtype=ACCUMULATOR_DTYPE).reshape(
            len(frames), bands.count
        ),
        n_floored=n_floored,
    )


def band_table(
    selected: Sequence[int],
    excluded: np.ndarray,
    result: FrameHoldupResult,
    bands: HeightBands,
    framerate_hz: float,
) -> dict[str, np.ndarray]:
    """One row per selected frame: frame, t = n / f, excluded flag, band means.

    Excluded frames keep their row with NaN in the bands.
    """
    selected = np.asarray(selected, dtype=int)
    values = np.full((selected.size, bands.count), np.nan)
    row = {int(f): i for i, f in enumerate(selected)}
    try:
        index = [row[int(f)] for f in result.frames]
    except KeyError as err:
        raise ValueError(f"Processed frame {err} is not in the selection") from None
    values[index] = result.band_values
    table = {
        "frame": selected,
        "t_s": selected / framerate_hz,
        "excluded": np.asarray(excluded, dtype=int),
    }
    table.update({label: values[:, k] for k, label in enumerate(bands.labels())})
    return table
