import hashlib

import numpy as np
import pytest
import tifffile
from conftest import FIRST_VALID_FRAME, N_VALID_FRAMES

from xrayfb import io
from xrayfb.corrections import interpolate_dead_pixels, subtract_dark

VALID = range(FIRST_VALID_FRAME, FIRST_VALID_FRAME + N_VALID_FRAMES)
FVF = {"first_valid_frame": FIRST_VALID_FRAME}


def _hash_folder(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


def test_reading_keeps_values_above_int16(raw_measurement):
    _, cam = raw_measurement
    original = tifffile.imread(cam / "img_1.tif")
    frame = io.read_frame(cam / "img_1.tif")
    assert frame.dtype == np.float32
    np.testing.assert_array_equal(frame, original.astype(np.float64))
    assert frame.min() >= 30000


def test_uint16_maximum_is_exact_in_float32(tmp_path):
    img = np.array([[0, 1, 32767, 32768, 65534, 65535]], dtype=np.uint16)
    tifffile.imwrite(tmp_path / "img_1.tif", img)
    np.testing.assert_array_equal(io.read_frame(tmp_path / "img_1.tif"), img.astype(np.float64))


def test_signed_pixels_are_rejected(tmp_path):
    tifffile.imwrite(tmp_path / "img_1.tif", np.zeros((2, 2), dtype=np.int16))
    with pytest.raises(TypeError, match="unsigned"):
        io.read_frame(tmp_path / "img_1.tif")


def test_reading_does_not_touch_raw_files(raw_measurement):
    _, cam = raw_measurement
    before = _hash_folder(cam)
    io.read_stack(cam, VALID, **FVF)
    io.mean_image(cam, None, block_size=2, **FVF)
    list(io.iter_blocks(cam, None, block_size=3, **FVF))
    assert _hash_folder(cam) == before


def test_blocks_cover_every_frame_once_in_order(raw_measurement):
    _, cam = raw_measurement
    blocks = list(io.iter_blocks(cam, None, block_size=2, **FVF))
    assert [len(b.frames) for b in blocks] == [2, 2, 1]  # last block shorter
    np.testing.assert_array_equal(np.concatenate([b.frames for b in blocks]), list(VALID))
    stacked = np.concatenate([b.data for b in blocks])
    assert stacked.dtype == np.float32
    np.testing.assert_array_equal(stacked, io.read_stack(cam, VALID, **FVF))


def test_block_size_does_not_change_the_mean(raw_measurement):
    _, cam = raw_measurement
    means = [io.mean_image(cam, None, block_size=b, **FVF) for b in (1, 2, N_VALID_FRAMES, 100)]
    for m in means[1:]:
        np.testing.assert_array_equal(m, means[0])


def test_img_0_is_never_read(raw_measurement):
    _, cam = raw_measurement
    # img_0 is not a valid TIFF in the fixture: these calls succeed only if it is skipped.
    io.mean_image(cam, None, block_size=2, **FVF)
    with pytest.raises(ValueError, match="first_valid_frame"):
        io.read_stack(cam, range(3), **FVF)


def test_mean_image_matches_numpy(raw_measurement):
    _, cam = raw_measurement
    expected = io.read_stack(cam, VALID, **FVF).astype(np.float64).mean(axis=0)
    np.testing.assert_allclose(io.mean_image(cam, VALID, block_size=2, **FVF), expected, rtol=1e-7)


def test_long_average_keeps_full_precision():
    # 8100 frames of 15000 counts with a 1-count alternation: the float32 running sum
    # (~1.2e8 > 2**24) would drop the odd counts; the float64 accumulator must not.
    n_frames, value = 8100, 15000.0
    block_size = 100
    frame_values = value + (np.arange(n_frames) % 2)
    stack = np.repeat(frame_values[:, None, None], 4, axis=2).reshape(n_frames, 2, 2)
    blocks = (stack[i : i + block_size].astype(np.float32) for i in range(0, n_frames, block_size))
    np.testing.assert_allclose(io.mean_of_blocks(blocks), frame_values.mean(), rtol=0, atol=1e-3)


def test_missing_frames_raise(raw_measurement):
    _, cam = raw_measurement
    with pytest.raises(KeyError):
        io.read_stack(cam, range(1, 10), **FVF)


def test_invalid_block_size_raises(raw_measurement):
    _, cam = raw_measurement
    with pytest.raises(ValueError, match="block_size"):
        list(io.iter_blocks(cam, None, block_size=0, **FVF))


def test_inconsistent_frame_shape_raises(raw_measurement):
    _, cam = raw_measurement
    tifffile.imwrite(cam / "img_6.tif", np.zeros((3, 3), dtype=np.uint16))
    with pytest.raises(ValueError, match="shape"):
        list(io.iter_blocks(cam, None, block_size=10, **FVF))


def test_block_memory_of_a_small_bed_block():
    # 790 x 1548 px float32, 100 frames: ~489 MB, which fits the 8 GB laptop.
    assert io.block_memory_bytes((790, 1548), 100) == 790 * 1548 * 4 * 100


def test_write_inside_raw_is_refused(raw_measurement, tmp_path):
    raw_root, cam = raw_measurement
    with pytest.raises(PermissionError):
        io.write_image(np.zeros((2, 2)), cam / "average.tif", raw_root)
    io.write_image(np.zeros((2, 2)), tmp_path / "out" / "a.tif", raw_root)
    assert (tmp_path / "out" / "a.tif").exists()


def test_subtract_dark_clips_and_checks_shape():
    img = np.array([[5.0, 50.0]])
    dark = np.array([[10.0, 10.0]])
    np.testing.assert_array_equal(subtract_dark(img, dark), [[0.0, 40.0]])
    with pytest.raises(ValueError):
        subtract_dark(img, np.zeros((2, 2)))


def test_dead_line_is_interpolated_from_a_smooth_image():
    # A linear ramp is reproduced exactly by neighbour averaging across a dead column.
    rows = np.mgrid[0:20, 0:20][0]
    image = 100.0 + 3.0 * rows
    mask = np.zeros_like(image, dtype=bool)
    mask[:, 7:9] = True  # two-pixel-wide dead column
    corrupted = image.copy()
    corrupted[mask] = 0.0
    fixed = interpolate_dead_pixels(corrupted, mask)
    np.testing.assert_allclose(fixed[1:-1, 7:9], image[1:-1, 7:9], rtol=1e-12)
    np.testing.assert_array_equal(corrupted[mask], 0.0)  # input untouched
