# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/), and the
project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Detect spreads and score seams from decoded pages with `genga_panel.spreads`.
  Reuse cached edge features, including caches from `mangaspreads`.
- Classify decoded RGB and RGBA pages with OGSOV and OGSOX through
  `genga_panel.color`.
- Find page and book peaks with `genga_panel.peaks` and analyze gray shades with
  `genga_panel.gray_shades`.
- Adjust levels, posterize, and deblur decoded pages with `genga_panel.levels`,
  `genga_panel.posterize`, and `genga_panel.deblur`.
- Chain integer levels and evenly spaced posterization on a Vulkan device
  in builds with the `vulkan` feature.
- Select posterization with `posterize.Method.EVENLY_SPACED` or
  `posterize.Method.LLOYD_MAX`.
