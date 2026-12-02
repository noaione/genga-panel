from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from genga_panel import gpu, levels, peaks, posterize


@pytest.fixture(scope="module")
def device() -> gpu.Device:
    if not gpu.is_built():
        pytest.skip("requires a Vulkan-enabled wheel")
    return gpu.Device()


def test_cpu_build_reports_vulkan_status() -> None:
    if gpu.is_built():
        return
    with pytest.raises(RuntimeError, match="built without the vulkan feature"):
        gpu.Device()


@pytest.mark.parametrize("channels", [None, 1, 3])
@pytest.mark.parametrize("depth", [8, 10, 16])
def test_integer_chain(device: gpu.Device, channels: int | None, depth: int) -> None:
    shape = (7, 13) if channels is None else (7, 13, channels)
    dtype = np.uint8 if depth == 8 else np.uint16
    source = np.random.default_rng(0).integers(0, 1 << depth, size=shape, dtype=dtype)[:, ::-1]
    depth_arg = None if depth == 8 else depth
    original = device.upload(source, bit_depth=depth_arg)
    assert original.bit_depth == depth
    leveled = levels.apply(original, black=12, white=(1 << depth) - 8, gamma=1.3)
    reduced = posterize.apply(leveled, bits=4, method=posterize.Method.EVENLY_SPACED)

    expected = levels.apply(source, bit_depth=depth_arg, black=12, white=(1 << depth) - 8, gamma=1.3)
    expected = posterize.apply(expected, bit_depth=depth_arg, bits=4)
    actual = device.download(reduced)
    assert isinstance(actual, memoryview)
    assert actual.shape == shape
    assert actual.format == ("B" if depth == 8 else "H")
    np.testing.assert_array_equal(device.download(original), source)
    np.testing.assert_array_equal(actual, expected)


def test_subsampled_yuv_and_peak_levels(device: gpu.Device) -> None:
    y = np.tile(np.array([12, 12, 36, 128, 235], dtype=np.uint8), (3, 1))
    u = np.arange(6, dtype=np.uint8).reshape((2, 3)) * 30
    v = 255 - u
    source = (y, u, v)
    stats = peaks.analyze(source, options=peaks.PeakOptions(median_filter=False))
    original = device.upload(source)
    leveled = levels.apply(original, stats=stats, auto_gamma=True, peak_offset=2)
    expected = levels.apply(source, stats=stats, auto_gamma=True, peak_offset=2)
    actual = device.download(leveled)
    assert isinstance(expected, tuple)
    assert isinstance(actual, tuple)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got, want)


def test_device_rejects_invalid_operations(device: gpu.Device) -> None:
    source = device.upload(np.zeros((1, 1), dtype=np.uint8))
    with pytest.raises(ValueError, match="different Vulkan device"):
        gpu.Device().download(source)
    with pytest.raises(ValueError, match="bit_depth"):
        levels.apply(source, bit_depth=10)
    with pytest.raises(ValueError, match="evenly spaced"):
        posterize.apply(source, bits=2, method=posterize.Method.LLOYD_MAX)


def test_shared_device_submissions(device: gpu.Device) -> None:
    source = np.arange(91, dtype=np.uint8).reshape((7, 13))
    frame = device.upload(source)
    shared = levels.apply(frame, black=5)
    expected = levels.apply(source, black=5)

    def mapped(black: int) -> None:
        np.testing.assert_array_equal(device.download(shared), expected)
        actual = device.download(levels.apply(frame, black=black))
        np.testing.assert_array_equal(actual, levels.apply(source, black=black))

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(mapped, range(8)))
