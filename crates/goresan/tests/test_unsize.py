from __future__ import annotations

import numpy as np
import pytest

from goresan import unsize


def _page(width: int, height: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    page = rng.random((height, width), dtype=np.float32)
    for _ in range(3):
        page = (page + np.roll(page, 1, 0) + np.roll(page, -1, 0) + np.roll(page, 1, 1) + np.roll(page, -1, 1)) / 5
    page = (page - page.min()) / (page.max() - page.min())
    ys, xs = np.mgrid[0:height, 0:width]
    for _ in range(25):
        cx, cy, r = rng.integers(0, width), rng.integers(0, height), rng.integers(6, 40)
        page[(xs - cx) ** 2 + (ys - cy) ** 2 < r * r] = rng.random()
    return page


def _resize(page: np.ndarray, width: int, height: int) -> np.ndarray:
    """Linear resampling of each axis, enough to leave the spectral mirror."""
    rows = np.linspace(0, page.shape[0] - 1, height)
    cols = np.linspace(0, page.shape[1] - 1, width)
    tall = np.stack([np.interp(rows, np.arange(page.shape[0]), column) for column in page.T], axis=1)
    return np.stack([np.interp(cols, np.arange(page.shape[1]), row) for row in tall]).astype(np.float32)


@pytest.fixture(scope="module")
def upscaled() -> np.ndarray:
    return np.clip(_resize(_page(200, 260), 320, 416), 0, 1)


def test_finds_the_source_size(upscaled: np.ndarray) -> None:
    found = unsize.detect(upscaled)
    assert (found.widths[0].size, found.heights[0].size) == (200, 260)
    assert found.widths[0].confidence > 0.7
    assert found.heights[0].confidence > 0.7
    # the given size is always listed, last, with confidence -1
    assert (found.widths[-1].size, found.widths[-1].confidence) == (320, -1.0)
    assert (found.heights[-1].size, found.heights[-1].confidence) == (416, -1.0)


def test_native_page_has_no_strong_candidate() -> None:
    found = unsize.detect(_page(200, 260))
    assert found.widths[0].confidence < 0.7
    assert found.heights[0].confidence < 0.7


def test_threshold_and_range(upscaled: np.ndarray) -> None:
    strict = unsize.detect(upscaled, threshold=0.7)
    assert [r.size for r in strict.widths] == [200, 320]
    assert [r.size for r in strict.heights] == [260, 416]
    everything = unsize.detect(upscaled, threshold=0.0, range=8)
    # candidates run from range to size - range - 1, plus the given size
    assert len(everything.widths) == 320 - 2 * 8 + 1
    assert len(everything.heights) == 416 - 2 * 8 + 1


def test_method_names_and_enum(upscaled: np.ndarray) -> None:
    for method in unsize.Method:
        by_enum = unsize.detect(upscaled, method=method)
        by_name = unsize.detect(upscaled, method=method.value)
        assert [(r.size, r.confidence) for r in by_enum.widths] == [(r.size, r.confidence) for r in by_name.widths]
    with pytest.raises(ValueError, match="unknown method"):
        unsize.detect(upscaled, method="nope")


def test_magnitude_finds_the_source_size(upscaled: np.ndarray) -> None:
    found = unsize.detect(upscaled, method=unsize.Method.MAGNITUDE)
    assert (found.widths[0].size, found.heights[0].size) == (200, 260)
    assert found.widths[0].confidence > 0.5
    assert found.heights[0].confidence > 0.5


def test_threads_do_not_change_results(upscaled: np.ndarray) -> None:
    single = unsize.detect(upscaled, threads=1)
    many = unsize.detect(upscaled, threads=4)
    assert [(r.size, r.confidence) for r in single.widths] == [(r.size, r.confidence) for r in many.widths]
    assert [(r.size, r.confidence) for r in single.heights] == [(r.size, r.confidence) for r in many.heights]


@pytest.mark.parametrize("layout", ["uint8", "uint16", "rgb", "yuv"])
def test_sample_formats(upscaled: np.ndarray, layout: str) -> None:
    gray = np.round(upscaled * 255).astype(np.uint8)
    if layout == "uint8":
        found = unsize.detect(gray)
    elif layout == "uint16":
        found = unsize.detect(gray.astype(np.uint16) * 4, bit_depth=10)
    elif layout == "rgb":
        found = unsize.detect(np.dstack([gray] * 3))
    else:
        chroma = np.full((gray.shape[0] // 2, gray.shape[1] // 2), 128, dtype=np.uint8)
        found = unsize.detect((gray, chroma, chroma))
    assert (found.widths[0].size, found.heights[0].size) == (200, 260)


def test_rejects_bad_input(upscaled: np.ndarray) -> None:
    with pytest.raises(ValueError, match="range"):
        unsize.detect(upscaled, range=0)
    with pytest.raises(ValueError, match="threshold"):
        unsize.detect(upscaled, threshold=1.5)
    with pytest.raises(ValueError, match="threshold"):
        unsize.detect(upscaled, threshold=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        unsize.detect(np.full((8, 8), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="bit_depth"):
        unsize.detect(np.zeros((8, 8), dtype=np.uint16))
    with pytest.raises(ValueError, match="channels"):
        unsize.detect(np.zeros((8, 8, 2), dtype=np.uint8))
