# genga-panel

![rust powered](https://img.shields.io/badge/_-rust_powered-%23F74C00?logo=rust&labelColor=%23000)
![python minimum](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fnoaione%2Fgenga-python%2Frefs%2Fheads%2Fmaster%2Fcrates%2Fgenga-panel%2Fpyproject.toml)
![version](https://img.shields.io/endpoint?url=https%3A%2F%2Fpypi.serik.at%2Fapi%2Fbadges%2Fversion%2Fgenga-panel)
[![License](https://img.shields.io/github/license/noaione/genga-python)](https://github.com/noaione/genga-python/blob/master/LICENSE)
[![CI](https://github.com/noaione/genga-python/actions/workflows/ci.yml/badge.svg)](https://github.com/noaione/genga-python/actions/workflows/ci.yml)

Tools for processing manga pages. The Python distribution is `genga-panel` and the import is `genga_panel`.

```python
from genga_panel import color, spreads

matches = spreads.detect_spreads({1: first_page, 2: second_page}, rtl=True)
prediction = color.detect_ogsov(first_page)
```

Pass decoded `uint8` buffers, such as NumPy arrays. Spread detection accepts
grayscale, RGB, or RGBA pages. Color detection accepts RGB and RGBA and ignores
alpha. Use `color.ogsov_available()` and `color.ogsox_available()` to check
whether the build includes the models.

Use `spreads.edge_features` and `spreads.detect_from_features` to process large
books without retaining every page's pixels. To read pickled features or a
page-keyed cache from the original `mangaspreads`, pass the open binary file to
`spreads.load_features`.
