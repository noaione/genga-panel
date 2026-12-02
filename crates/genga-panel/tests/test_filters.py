import numpy as np
import pytest

from genga_panel import deblur, gray_shades, levels, peaks, posterize


def test_book_correction_returns_new_stats() -> None:
    originals = [peaks.analyze(np.full((7, 9), sample, dtype=np.uint8)) for sample in (12, 12, 12, 45, 255)]
    corrected = peaks.resolve_book(iter(originals))
    assert originals[3].black == 45
    assert originals[3].darkest_gray == 45
    assert originals[3].level_eligible is None
    assert corrected[3].black == 12
    assert corrected[3].book_peak_used
    assert corrected[3].level_eligible is True
    assert corrected[4].level_eligible is False
    assert not corrected[4].book_peak_used
    assert [s.black for s in peaks.resolve_book(corrected)] == [s.black for s in corrected]


def test_composition_uses_typed_stats() -> None:
    image = np.tile(np.array([12, 12, 12, 48, 200, 240, 240], dtype=np.uint8), (5, 1))
    stats = peaks.analyze(image, options=peaks.PeakOptions(median_filter=False))
    assert stats.black == 12
    adjusted = levels.apply(image, stats=stats, auto_gamma=True, peak_offset=1)
    fixed = levels.apply(image, black=stats.black, white=stats.white, auto_gamma=True, peak_offset=1)
    np.testing.assert_array_equal(adjusted, fixed)

    shades = gray_shades.analyze(image)
    assert 1 < len(shades) < 9
    bits = (len(shades) - 1).bit_length()
    for method in posterize.Method:
        np.testing.assert_array_equal(
            posterize.apply(image, shades=shades, method=method),
            posterize.apply(image, bits=bits, method=method),
        )


def test_posterize_method_enum_accepts_legacy_codes() -> None:
    image = np.tile(np.array([24, 24, 80, 100, 130, 235], dtype=np.uint8), (6, 1))
    np.testing.assert_array_equal(
        posterize.apply(image, bits=2, method=posterize.Method.EVENLY_SPACED),
        posterize.apply(image, bits=2, method=0),
    )
    np.testing.assert_array_equal(
        posterize.apply(image, bits=2, method=posterize.Method.LLOYD_MAX),
        posterize.apply(image, bits=2, method=1),
    )


def test_wide_strided_rgb_and_yuv() -> None:
    y = (np.arange(48, dtype=np.uint16).reshape(6, 8) * 20)[:, ::-1]
    u = np.full((3, 4), 240, dtype=np.uint16)
    v = np.full_like(u, 780)
    yuv = (y, u, v)
    rgb = np.repeat(y[..., None], 3, axis=2)
    with pytest.raises(ValueError, match="bit_depth"):
        peaks.analyze(yuv)
    planar = peaks.analyze(yuv, bit_depth=10)
    packed = peaks.analyze(rgb, bit_depth=10)
    assert (planar.black, planar.white) == (packed.black, packed.white)

    for mapped in (
        levels.apply(yuv, bit_depth=10, black=16, white=900),
        posterize.apply(yuv, bit_depth=10, bits=2),
    ):
        assert isinstance(mapped, tuple)
        assert [plane.shape for plane in mapped] == [y.shape, u.shape, v.shape]
        assert all(plane.format == "H" for plane in mapped)
        assert np.any(np.asarray(mapped[1]) != u)

    restored = deblur.apply(yuv, bit_depth=10, method=1, iterations=-1)
    assert isinstance(restored, tuple)
    np.testing.assert_array_equal(restored[1], u)
    np.testing.assert_array_equal(restored[2], v)


def test_float_buffers_keep_shape_and_type() -> None:
    gray = np.linspace(0, 1, 48, dtype=np.float32).reshape(6, 8, 1)
    adjusted = levels.apply(gray, black=15.5, white=235.0)
    assert isinstance(adjusted, memoryview)
    assert adjusted.readonly
    assert adjusted.format == "f"
    assert adjusted.shape == gray.shape

    with pytest.raises(TypeError, match="uint8 or uint16"):
        posterize.apply(gray, bits=2)
    restored = deblur.apply(gray, method=0, iterations=0)
    assert isinstance(restored, memoryview)
    np.testing.assert_allclose(np.asarray(restored), gray, atol=1e-6)
