from pathlib import Path
from typing import Any

import numpy as np
import pytest

from goresan import deblur, gpu, gray_shades, levels, peaks, posterize, spreads

gambaran = pytest.importorskip("gambaran")

HEIGHT, WIDTH = 64, 48
XYZ_PROFILE = Path("/System/Library/ColorSync/Profiles/Generic XYZ Profile.icc")


def samples(channels, depth=8):
    """Distinct per-channel ramps, so a swapped or filtered alpha shows."""
    ramp = np.arange(HEIGHT * WIDTH * channels).reshape(HEIGHT, WIDTH, channels) * 7
    if depth == 32:
        data = (ramp % 256).astype(np.float32) / 255
    else:
        data = (ramp % (1 << depth)).astype(np.uint8 if depth == 8 else np.uint16)
    return data[..., 0] if channels == 1 else data


def page(mode="L", depth=8):
    channels = {"L": 1, "F": 1, "LA": 2, "RGB": 3, "RGBA": 4}[mode]
    return gambaran.from_array(samples(channels, depth), mode, bit_depth=depth)


def arrays(image):
    return [np.asarray(plane) for plane in image.planes]


def assert_same(actual, expected):
    assert (actual.mode, actual.bit_depth, actual.subsampling) == (
        expected.mode,
        expected.bit_depth,
        expected.subsampling,
    )
    for a, b in zip(arrays(actual), arrays(expected), strict=True):
        np.testing.assert_array_equal(a, b)


def operations(depth):
    """Filters that run on every layout at this depth."""
    fixed: dict[str, Any] = {"black": 20, "white": 230} if depth in {8, 32} else {"black": 20, "white": 900}
    yield lambda image, **kw: levels.apply(image, **fixed, **kw)
    yield lambda image, **kw: deblur.apply(image, **kw)
    if depth != 32:
        yield lambda image, **kw: posterize.apply(image, bits=2, **kw)
        yield lambda image, **kw: posterize.apply(image, bits=2, method=posterize.Method.LLOYD_MAX, **kw)


@pytest.mark.parametrize("depth", [8, 10, 16, 32])
@pytest.mark.parametrize("mode", ["L", "RGB", "LA", "RGBA"])
def test_filters_match_the_colour_samples_and_keep_alpha(mode, depth):
    mode = "F" if mode == "L" and depth == 32 else mode
    image = page(mode, depth).with_profile("gray" if mode in {"L", "F", "LA"} else "srgb")
    full = np.asarray(image).reshape(HEIGHT, WIDTH, -1)
    alpha = mode in {"LA", "RGBA"}
    colour = full[..., :-1] if alpha else full
    explicit = None if depth in {8, 32} else depth
    for apply in operations(depth):
        result = apply(image)
        assert (result.mode, result.bit_depth, result.icc_profile) == (mode, depth, image.icc_profile)
        got = np.asarray(result).reshape(full.shape)
        expected = np.asarray(apply(np.ascontiguousarray(colour), bit_depth=explicit))
        np.testing.assert_array_equal(got[..., : colour.shape[2]], expected.reshape(colour.shape))
        if alpha:
            np.testing.assert_array_equal(got[..., -1], full[..., -1])


@pytest.mark.parametrize("depth", [10, 16])
def test_deep_images_match_plain_buffers(depth):
    image = page("RGB", depth)
    array = np.asarray(image)
    for result, expected in (
        (levels.apply(image, black=20, white=900), levels.apply(array, black=20, white=900, bit_depth=depth)),
        (posterize.apply(image, bits=2), posterize.apply(array, bits=2, bit_depth=depth)),
        (deblur.apply(image), deblur.apply(array, bit_depth=depth)),
    ):
        np.testing.assert_array_equal(np.asarray(result), np.asarray(expected))
    assert peaks.analyze(image).black == peaks.analyze(array, bit_depth=depth).black


@pytest.mark.parametrize("mode", ["CMYK", "CMYKA", "XYZ"])
def test_other_colour_spaces_are_filtered_as_rgb(mode):
    base = page("RGBA" if mode.endswith("A") else "RGB", 16 if mode == "XYZ" else 8)
    rgb = "RGBA" if mode.endswith("A") else "RGB"
    if mode.startswith("CMYK"):
        image = base.convert(mode)
        converted = image.convert(rgb)
    else:
        image = base.icc_transform(_xyz_profile())
        converted = image.icc_transform("srgb")
    assert converted.mode == rgb
    depth = converted.bit_depth
    for apply in operations(depth):
        assert_same(apply(image), apply(converted))
    assert peaks.analyze(image).black == peaks.analyze(converted).black
    assert len(gray_shades.analyze(image)) == len(gray_shades.analyze(converted))


def _xyz_profile():
    if not XYZ_PROFILE.exists():
        pytest.skip("no XYZ profile")
    return XYZ_PROFILE.read_bytes()


def palette_page(tmp_path, transparent):
    from PIL import Image

    path = tmp_path / "page.png"
    source = Image.fromarray(samples(3)).quantize(32)
    if transparent:
        source.info["transparency"] = 0
    source.save(path, dpi=(300, 300))
    image = gambaran.open(path)
    assert image.mode == "P"
    assert image.convert().mode == ("RGBA" if transparent else "RGB")
    return image


@pytest.mark.parametrize("transparent", [False, True])
def test_palette_levels_and_posterize_edit_the_colours(tmp_path, transparent):
    image = palette_page(tmp_path, transparent)
    expanded = image.convert()
    stats = peaks.analyze(image)
    assert stats.black == peaks.analyze(expanded).black
    for apply in (*operations(8), lambda page: levels.apply(page, stats=stats, auto_gamma=True)):
        result = apply(image)
        if result.mode != "P":
            # deblur makes new colours, so it cannot stay a palette.
            assert_same(result, apply(expanded))
            continue
        assert result.dpi == image.dpi
        np.testing.assert_array_equal(np.asarray(result), np.asarray(image))
        assert_same(result.convert(), apply(expanded))


@pytest.mark.parametrize("depth", [8, 10, 16, 32])
@pytest.mark.parametrize("mode", ["LAB", "LABA"])
def test_lab_filters_change_only_lightness(mode, depth):
    data = samples(len(mode), depth)
    image = gambaran.from_array(data, mode, bit_depth=depth).with_profile("lab")
    lightness = gambaran.from_array(np.ascontiguousarray(data[..., 0]), bit_depth=depth)
    applied = list(operations(depth))
    if depth == 32:
        stats = peaks.analyze(image)
        assert stats.bit_depth == 16
        applied += [
            lambda page: posterize.apply(page, bits=2),
            lambda page: levels.apply(page, stats=stats),
        ]
    for apply in applied:
        result = apply(image)
        assert (result.mode, result.bit_depth, result.icc_profile) == (mode, depth, image.icc_profile)
        got = np.asarray(result)
        np.testing.assert_array_equal(got[..., 0], np.asarray(apply(lightness)))
        np.testing.assert_array_equal(got[..., 1:], data[..., 1:])
    assert peaks.analyze(image).black == peaks.analyze(lightness).black
    assert len(gray_shades.analyze(image)) == len(gray_shades.analyze(lightness))


def test_detectors_read_lab_without_a_profile_as_lab():
    image = gambaran.from_array(samples(3), "LAB")
    converted = image.icc_transform("srgb", input_profile="lab")
    assert spreads.edge_features(image).left == spreads.edge_features(np.asarray(converted)).left


def test_xyz_without_a_profile_is_refused():
    image = gambaran.from_array(np.zeros((8, 8, 3), np.uint16), "XYZ")
    with pytest.raises(gambaran.DecodeError, match="profile"):
        posterize.apply(image, bits=2)


@pytest.mark.parametrize("full_range", [True, False])
@pytest.mark.parametrize("depth", [8, 10])
@pytest.mark.parametrize("mode", ["YUV", "YUVA"])
def test_yuv_filters_work_on_full_range_luma(mode, depth, full_range):
    source = page("RGBA" if mode == "YUVA" else "RGB")
    image = source.convert(mode, subsampling="4:2:0", bit_depth=depth, full_range=full_range)
    full = image if full_range else image.convert(mode, full_range=True)
    planes = arrays(full)
    explicit = None if depth == 8 else depth
    for apply in operations(depth):
        result = apply(image)
        assert (result.mode, result.bit_depth, result.subsampling, result.cicp) == (
            mode,
            depth,
            "4:2:0",
            full.cicp,
        )
        got = arrays(result)
        # Chroma and alpha are untouched.
        for index in range(1, len(planes)):
            np.testing.assert_array_equal(got[index], planes[index])
        gray = gambaran.from_array(planes[0], bit_depth=depth)
        np.testing.assert_array_equal(got[0], np.asarray(apply(gray)))
    assert peaks.analyze(image).black == peaks.analyze(planes[0], bit_depth=explicit).black


def test_plane_tuples_still_map_every_plane():
    y, u, v = arrays(page("RGB").convert("YUV", subsampling="4:2:0"))
    result = levels.apply((y, u, v), black=20, white=230)
    assert not np.array_equal(np.asarray(result[1]), u)


@pytest.mark.parametrize("mode", ["F", "RGB", "LA", "RGBA"])
def test_float_analysis_and_posterize_run_at_16_bits(mode):
    image = page(mode, 32).with_profile("gray" if mode in {"F", "LA"} else "srgb")
    wide = image.convert("L" if mode == "F" else mode, bit_depth=16)
    stats = peaks.analyze(image)
    shades = gray_shades.analyze(image)
    assert (stats.bit_depth, shades.bit_depth) == (16, 16)
    assert stats.black == peaks.analyze(wide).black
    for result, expected in (
        (posterize.apply(image, bits=2), posterize.apply(wide, bits=2)),
        (levels.apply(image, stats=stats), levels.apply(wide, stats=stats)),
    ):
        assert (result.mode, result.bit_depth, result.icc_profile) == (mode, 32, image.icc_profile)
        assert_same(result, expected.convert(mode, bit_depth=32))


def test_metadata_is_kept(tmp_path):
    from PIL import Image

    path = tmp_path / "page.png"
    Image.new("L", (16, 8), 100).save(path, dpi=(300, 300))
    image = gambaran.open(path)
    assert image.dpi is not None
    assert posterize.apply(image, bits=2).dpi == image.dpi


def every_image():
    for mode in ("L", "LA", "RGB", "RGBA"):
        for depth in (8, 10, 16, 32):
            yield page("F" if mode == "L" and depth == 32 else mode, depth)
    yield page("RGB").quantize()
    for mode in ("CMYK", "CMYKA", "YUV", "YUVA"):
        yield page("RGBA" if mode.endswith("A") else "RGB").convert(mode)
    yield page("RGB").icc_transform("lab")
    if XYZ_PROFILE.exists():
        yield page("RGB", 16).icc_transform(_xyz_profile())


def test_detectors_take_every_image(color_models):
    for image in every_image():
        eight_bit = image if image.mode.startswith("YUV") else _gray_or_rgb(image)
        alpha = eight_bit.mode.endswith("A")
        mode = "RGBA" if alpha else "L" if eight_bit.mode in {"L", "F"} else "RGB"
        reference = eight_bit.convert(mode, bit_depth=8)
        assert spreads.edge_features(image).left == spreads.edge_features(np.asarray(reference)).left
        for model in color_models.values():
            expected = model.detect(np.asarray(eight_bit.convert("RGB", bit_depth=8)))
            assert model.detect(image).score == expected.score


def _gray_or_rgb(image):
    if image.mode == "P":
        return image.convert()
    if image.mode.startswith("CMYK"):
        return image.convert("RGBA" if image.mode == "CMYKA" else "RGB")
    if image.mode.startswith(("LAB", "XYZ")):
        return image.icc_transform("srgb")
    return image


def test_every_image_runs_every_filter():
    for image in every_image():
        levels.apply(image)
        posterize.apply(image, bits=2)
        deblur.apply(image)
        peaks.analyze(image)
        gray_shades.analyze(image)


def test_conflicting_bit_depth_is_refused():
    for call in (levels.apply, peaks.analyze):
        with pytest.raises(ValueError, match="does not match"):
            call(page("L", 10), bit_depth=12)


def test_vulkan_matches_the_cpu_for_every_image():
    if not gpu.is_built():
        pytest.skip("built without vulkan")
    try:
        device = gpu.Device()
    except RuntimeError as error:
        pytest.skip(str(error))
    for image in every_image():
        resident = device.upload(image)
        if resident.bit_depth == 32:
            restored = device.download(deblur.apply(resident))
            np.testing.assert_allclose(np.asarray(restored), np.asarray(deblur.apply(image)), atol=1e-6)
            continue
        for apply in (lambda page: posterize.apply(page, bits=2), levels.apply):
            expected = apply(image)
            # A frame holds pixels, so a palette comes back expanded.
            expected = expected.convert() if expected.mode == "P" else expected
            assert_same(device.download(apply(resident)), expected)
        assert peaks.analyze(resident).black == peaks.analyze(image).black
