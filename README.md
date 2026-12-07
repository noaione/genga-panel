# goresan

![rust powered](https://img.shields.io/badge/_-rust_powered-%23F74C00?logo=rust&labelColor=%23000)
![python minimum](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fnoaione%2Fgoresan-python%2Frefs%2Fheads%2Fmaster%2Fcrates%2Fgoresan%2Fpyproject.toml)
![version](https://img.shields.io/endpoint?url=https%3A%2F%2Fpypi.serik.at%2Fapi%2Fbadges%2Fversion%2Fgoresan)
[![License](https://img.shields.io/github/license/noaione/goresan-python)](https://github.com/noaione/goresan-python/blob/master/LICENSE)
[![CI](https://github.com/noaione/goresan-python/actions/workflows/ci.yml/badge.svg)](https://github.com/noaione/goresan-python/actions/workflows/ci.yml)

Tools for processing manga pages. The Python distribution and import are both `goresan`.

```python
from goresan import color, spreads

matches = spreads.detect_spreads({1: first_page, 2: second_page}, rtl=True)
model = color.load_model("ogsov-v1.mclrpack")
prediction = model.detect(first_page)
```

Pass decoded `uint8` buffers, such as NumPy arrays. Spread detection accepts
grayscale, RGB, or RGBA pages. Color detection accepts RGB and RGBA and ignores
alpha. Load an OGSOV or OGSOX `.mclrpack` file explicitly with
`color.load_model()`. See the [model packing pattern](crates/mangacolor/MODELS.md)
for source files, repacking, and the binary layout.

Use `spreads.edge_features` and `spreads.detect_from_features` to process large
books without retaining every page's pixels. To read pickled features or a
page-keyed cache from the original `mangaspreads`, pass the open binary file to
`spreads.load_features`.

## Image analysis and filters

```python
from goresan import deblur, gray_shades, levels, peaks, posterize

stats = peaks.analyze(page)
leveled = levels.apply(page, stats=stats, auto_gamma=True)
shades = gray_shades.analyze(leveled)
reduced = posterize.apply(leveled, shades=shades, method=posterize.Method.LLOYD_MAX)
sharp = deblur.apply(leveled, method=deblur.Method.EDGE_SHARPEN)
```

Pass a Gray buffer shaped `(height, width)` or `(height, width, 1)`, an RGB
buffer shaped `(height, width, 3)`, or a tuple of three YUV plane buffers.
`uint8` implies 8-bit samples. Pass `bit_depth=9` through `bit_depth=16` for
`uint16` buffers. Levels also supports float32 Gray and RGB, and deblur
supports float32 in all three layouts. Filters return read-only memoryviews
with the input shape and sample type, or a tuple of views for YUV.

Use `peaks.resolve_book(stats)` on per-page `peaks.analyze` results for
book-wide fallback. Each corrected copy reports
`book_peak_used` and `level_eligible`. Apply levels only to eligible pages
when using book fallback. Pass `bits=4` to `posterize.apply` for fixed depth,
or pass gray shades to infer the depth. `posterize.Method.EVENLY_SPACED`
uses fixed spacing and `posterize.Method.LLOYD_MAX` fits levels to the input
histogram.

## gambaran images

Pass a `gambaran.Image` wherever a buffer is accepted. Its bit depth is read
from the image, and filters return a new `gambaran.Image` with the same mode,
bit depth, and ICC profile. EXIF and DPI are not carried over.

```python
page = gambaran.open("page.png")
stats = peaks.analyze(page)
leveled = levels.apply(page, stats=stats, auto_gamma=True)  # a gambaran.Image
```

Palette, CMYK, Lab, and XYZ images are refused; call `convert()` first. Peaks
and gray shades read the luma plane of a YUV image, but filters and uploads
need `convert()` or `image.planes`. `Device.download()` also returns a
`gambaran.Image` for a frame uploaded from one. gambaran is not installed as
a dependency of goresan.

## Vulkan filters

Build the wheel with the opt-in Vulkan feature.

```sh
maturin build --release --locked --features vulkan \
  --manifest-path crates/goresan/Cargo.toml
```

```python
from goresan import deblur, gpu, gray_shades, levels, peaks, posterize

device = gpu.Device()
resident = device.upload(page)
stats = peaks.analyze(resident)
leveled = levels.apply(resident, stats=stats, auto_gamma=True)
sharp = deblur.apply(leveled, method=deblur.Method.EDGE_SHARPEN)
shades = gray_shades.analyze(sharp)
reduced = posterize.apply(sharp, shades=shades, method=posterize.Method.LLOYD_MAX)
output = device.download(reduced)
```

Use `gpu.is_built()` to check whether the wheel includes Vulkan. Opening a
device requires a Vulkan 1.1 compute driver and the system Vulkan loader.
Upload accepts Gray, RGB, and planar YUV. Integer levels, both posterize
methods, peaks, and gray shades support 8- to 16-bit samples. Both deblur
methods also support float32, which reports a frame bit depth of 32. Pass
`bit_depth` when uploading `uint16` and omit it for float32. Filtered frames
stay on the device. Peak and gray shade analysis read back the histogram and
return the same typed results as the CPU API. Lloyd–Max also uses the
histogram to fit its levels before mapping the frame on the device.

Color detection also accepts device frames. Upload an 8-bit RGB or RGBA
buffer and pass the result to the loaded model's `detect()` method. Vulkan
collects the color statistics and the existing CPU classifiers score them.
RGBA upload preserves alpha, which the classifiers ignore.
