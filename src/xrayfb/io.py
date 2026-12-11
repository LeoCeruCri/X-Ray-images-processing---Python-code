"""Reading and writing of TIFF images.

Folder layout produced by the TU Delft acquisition software::

    <measurement>/camera 1/img_0.tif, img_1.tif, ...
    <measurement>/camera 2/...
    <measurement>/camera 3/...

Rules enforced here:
- Raw data are only ever read. Images are returned as new float32 arrays.
- Frames below ``first_valid_frame`` are never read (``img_0`` holds what the
  detector captured during the previous acquisition).
- Long acquisitions are read in blocks of frames, so memory use is set by the
  block size and not by the length of the run.
- Writing is refused anywhere inside the raw-data root.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

FRAME_PATTERN = re.compile(r"^img_(\d+)\.tiff?$", re.IGNORECASE)
CAMERA_FOLDER = "camera {camera}"
# Working type of the images. uint16 values (<= 65535) are exact in float32,
# whose 24-bit mantissa represents every integer up to 2**24.
WORK_DTYPE = np.float32
# Type of running sums (time averages). A float32 sum of ~8000 frames of
# ~1e4 counts exceeds 2**24 and would lose the least significant counts.
ACCUMULATOR_DTYPE = np.float64


@dataclass(frozen=True)
class FrameBlock:
    """A block of consecutive selected frames of one camera.

    Attributes:
        frames: Frame numbers (the ``n`` of ``img_<n>.tif``), shape (n_frames,).
        data: Images, shape (n_frames, rows, cols), dtype ``WORK_DTYPE``.
    """

    frames: np.ndarray
    data: np.ndarray


def camera_folder(measurement: Path, camera: int) -> Path:
    """Return the folder of one camera inside a measurement folder."""
    folder = Path(measurement) / CAMERA_FOLDER.format(camera=camera)
    if not folder.is_dir():
        raise FileNotFoundError(f"Camera folder not found: {folder}")
    return folder


def list_frames(folder: Path) -> dict[int, Path]:
    """Map frame number -> file for every img_<n>.tif in ``folder``, sorted by frame.

    Only file names are listed; no image is opened.
    """
    frames = {}
    for path in Path(folder).iterdir():
        match = FRAME_PATTERN.match(path.name)
        if match:
            frames[int(match.group(1))] = path
    if not frames:
        raise FileNotFoundError(f"No img_<n>.tif files in {folder}")
    return dict(sorted(frames.items()))


def select_frames(
    available: Iterable[int],
    frames: Sequence[int] | None,
    first_valid_frame: int,
) -> list[int]:
    """Check a frame selection against the files present and the first valid frame.

    Args:
        available: Frame numbers present in the folder.
        frames: Requested frame numbers, or None for every available frame from
            ``first_valid_frame`` on.
        first_valid_frame: Lowest frame number that may be read.

    Raises:
        ValueError: If the selection is empty or contains a frame below
            ``first_valid_frame``.
        KeyError: If a requested frame has no file.
    """
    available_set = set(available)
    if frames is None:
        selected = sorted(f for f in available_set if f >= first_valid_frame)
    else:
        selected = list(frames)
        invalid = [f for f in selected if f < first_valid_frame]
        if invalid:
            raise ValueError(
                f"Frames below first_valid_frame={first_valid_frame} requested: {invalid[:10]}"
            )
        missing = [f for f in selected if f not in available_set]
        if missing:
            raise KeyError(f"Frames not found: {missing[:10]}")
    if not selected:
        raise ValueError("Empty frame selection")
    return selected


def read_frame(path: Path) -> np.ndarray:
    """Read one TIFF as a ``WORK_DTYPE`` array.

    The stored values must be unsigned integers; they are converted to float
    directly, with no intermediate cast to a narrower integer type, so no
    value can wrap around.
    """
    raw = tifffile.imread(path)
    if raw.ndim != 2:
        raise ValueError(f"Expected a 2D image in {path}, got shape {raw.shape}")
    if raw.dtype.kind != "u":
        raise TypeError(f"Expected unsigned-integer pixels in {path}, got {raw.dtype}")
    return raw.astype(WORK_DTYPE)


def iter_blocks(
    folder: Path,
    frames: Sequence[int] | None,
    block_size: int,
    first_valid_frame: int,
) -> Iterator[FrameBlock]:
    """Yield the selected frames of one camera in blocks of ``block_size`` frames.

    The last block holds the remaining frames and may be shorter. Only one
    block is in memory at a time, plus whatever the caller keeps.

    Args:
        folder: Camera folder (``<measurement>/camera N``).
        frames: Frame numbers to read, or None for all from ``first_valid_frame``.
        block_size: Number of frames per block (from the run YAML).
        first_valid_frame: Lowest frame number that may be read.
    """
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    available = list_frames(folder)
    selected = select_frames(available, frames, first_valid_frame)
    shape = None
    for start in range(0, len(selected), block_size):
        numbers = selected[start : start + block_size]
        images = []
        for n in numbers:
            img = read_frame(available[n])
            if shape is None:
                shape = img.shape
            elif img.shape != shape:
                raise ValueError(f"{available[n].name}: shape {img.shape}, expected {shape}")
            images.append(img)
        yield FrameBlock(frames=np.asarray(numbers), data=np.stack(images))


def read_stack(folder: Path, frames: Sequence[int], first_valid_frame: int) -> np.ndarray:
    """Read the requested frames of one camera at once, shape (n_frames, rows, cols).

    Intended for short selections only; use ``iter_blocks`` for whole runs.
    """
    blocks = iter_blocks(folder, frames, len(frames), first_valid_frame)
    return next(blocks).data


def mean_of_blocks(blocks: Iterable[np.ndarray]) -> np.ndarray:
    """Time average of a sequence of image blocks (n_frames, rows, cols).

    Sums in ``ACCUMULATOR_DTYPE`` and returns ``WORK_DTYPE``.
    """
    total = None
    count = 0
    for block in blocks:
        partial = block.sum(axis=0, dtype=ACCUMULATOR_DTYPE)
        total = partial if total is None else total + partial
        count += block.shape[0]
    if total is None:
        raise ValueError("No frames to average")
    return (total / count).astype(WORK_DTYPE)


def mean_image(
    folder: Path,
    frames: Sequence[int] | None,
    block_size: int,
    first_valid_frame: int,
) -> np.ndarray:
    """Time-averaged image of one camera, read block by block."""
    blocks = iter_blocks(folder, frames, block_size, first_valid_frame)
    return mean_of_blocks(b.data for b in blocks)


def with_progress(
    blocks: Iterator[FrameBlock], label: str, n_frames: int, interval_s: float
) -> Iterator[FrameBlock]:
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


def block_memory_bytes(image_shape: tuple[int, int], block_size: int) -> int:
    """Memory taken by one block of ``WORK_DTYPE`` images, in bytes."""
    rows, cols = image_shape
    return rows * cols * block_size * np.dtype(WORK_DTYPE).itemsize


def _is_inside(path: Path, root: Path) -> bool:
    return Path(path).resolve().is_relative_to(Path(root).resolve())


def write_image(image: np.ndarray, path: Path, raw_root: Path) -> None:
    """Write a float32 TIFF, refusing any destination inside ``raw_root``."""
    if _is_inside(path, raw_root):
        raise PermissionError(f"Refusing to write inside the raw-data folder: {path}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, np.asarray(image, dtype=np.float32))
