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
