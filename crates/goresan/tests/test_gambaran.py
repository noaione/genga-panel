import numpy as np
import pytest

from goresan import deblur, gpu, gray_shades, levels, peaks, posterize, spreads

gambaran = pytest.importorskip("gambaran")


def page(mode="L", depth=8):
    gray = np.arange(64 * 48).reshape(64, 48) % (1 << depth)
    samples = gray if mode == "L" else np.stack([gray] * 3, axis=2)
    samples = samples.astype(np.uint8 if depth == 8 else np.uint16)
    return gambaran.from_array(samples, mode, bit_depth=depth)


@pytest.mark.parametrize(("mode", "depth"), [("L", 8), ("RGB", 8), ("L", 10), ("RGB", 16)])
def test_filters_return_images_matching_the_buffer_path(mode, depth):
    image = page(mode, depth).with_profile("gray" if mode == "L" else "srgb")
    array = np.asarray(image)
    explicit = None if depth == 8 else depth
    for result, expected in (
        (levels.apply(image, black=1, white=200), levels.apply(array, black=1, white=200, bit_depth=explicit)),
        (posterize.apply(image, bits=2), posterize.apply(array, bits=2, bit_depth=explicit)),
        (deblur.apply(image), deblur.apply(array, bit_depth=explicit)),
    ):
        assert isinstance(result, gambaran.Image)
        assert (result.mode, result.bit_depth, result.icc_profile) == (mode, depth, image.icc_profile)
        np.testing.assert_array_equal(np.asarray(result), np.asarray(expected))
    assert peaks.analyze(image).bit_depth == depth


def test_float_image_stays_float():
    image = gambaran.from_array(np.zeros((8, 8), np.float32))
    result = levels.apply(image, black=0, white=128)
    assert (result.mode, result.bit_depth) == ("F", 32)


@pytest.mark.parametrize("depth", [8, 10])
@pytest.mark.parametrize("subsampling", ["4:2:0", "4:4:4"])
def test_yuv_images_stay_yuv(subsampling, depth):
    image = page("RGB").convert("YUV", subsampling=subsampling, bit_depth=depth)
    y, u, v = (np.asarray(plane) for plane in image.planes)
    planes = (y, u, v)
    explicit = None if depth == 8 else depth
    for result, expected in (
        (levels.apply(image, black=1, white=200), levels.apply(planes, black=1, white=200, bit_depth=explicit)),
        (posterize.apply(image, bits=2), posterize.apply(planes, bits=2, bit_depth=explicit)),
        (deblur.apply(image), deblur.apply(planes, bit_depth=explicit)),
    ):
        assert (result.mode, result.bit_depth, result.subsampling, result.cicp) == (
            "YUV",
            depth,
            subsampling,
            image.cicp,
        )
        for actual, plane in zip(result.planes, expected, strict=True):
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(plane))
    assert len(gray_shades.analyze(image)) == len(gray_shades.analyze(planes[0], bit_depth=explicit))


def test_metadata_is_kept(tmp_path):
    from PIL import Image

    path = tmp_path / "page.png"
    Image.new("L", (16, 8), 100).save(path, dpi=(300, 300))
    image = gambaran.open(path)
    assert image.dpi is not None
    assert posterize.apply(image, bits=2).dpi == image.dpi


def test_yuva_is_analysis_only():
    image = page("RGB").convert("YUVA")
    peaks.analyze(image)
    with pytest.raises(ValueError, match="convert"):
        levels.apply(image)


@pytest.mark.parametrize("mode", ["P", "CMYK"])
def test_non_rgb_samples_are_refused(mode):
    image = page("RGB")
    image = image.quantize() if mode == "P" else image.convert("CMYK")
    for call in (peaks.analyze, spreads.edge_features):
        with pytest.raises(ValueError, match="convert"):
            call(image)


def test_conflicting_bit_depth_is_refused():
    with pytest.raises(ValueError, match="does not match"):
        levels.apply(page("L", 10), bit_depth=12)


@pytest.mark.parametrize("mode", ["RGB", "YUV"])
def test_vulkan_download_returns_an_image(mode):
    if not gpu.is_built():
        pytest.skip("built without vulkan")
    try:
        device = gpu.Device()
    except RuntimeError as error:
        pytest.skip(str(error))
    image = page("RGB")
    if mode == "YUV":
        image = image.convert("YUV", subsampling="4:2:0")
    result = device.download(posterize.apply(device.upload(image), bits=2))
    assert isinstance(result, gambaran.Image)
    assert result.mode == mode
    for actual, expected in zip(result.planes, posterize.apply(image, bits=2).planes, strict=True):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
