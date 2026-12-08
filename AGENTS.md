# goresan

## Project and references

- The Python distribution and binding crate are `goresan`. Import
  `goresan`. The wheel contains one PyO3 extension,
  `goresan._goresan`, built from `crates/goresan`.
- Keep `mangaspreads`, `mangacolor`, and the pinned `nimages` independently
  usable from Rust. Put Python buffer handling, exception mapping, and stubs
  in the binding crate.
- Use `../mangaspreads` for the original Rust and Python spread APIs, reference
  implementation, and binding tests. Use `../vs-nimages` for the pure Rust
  `crates/nimages` algorithms, VapourSynth filter contracts, and golden fixtures.
  The dependency revision is pinned in the workspace manifest.
- Work on decoded buffers. Keep image decoding and file handling in callers
  and keep the workspace free of the `image` crate.
- `gambaran.Image` inputs are handled in `crates/goresan/src/gambaran.rs`
  without a build or install dependency. Convert unsupported modes through
  gambaran. Unlike plane tuples, a YUV image has only its luma mapped.
  Lab likewise changes only L, and `levels` and `posterize` edit palettes.
- Use the workspace `thiserror` dependency for Rust error types maintained
  here. Preserve public variants and messages when refactoring. Handle errors
  from the pinned `nimages` crate at the binding boundary.

## Changelog and commits

- Use `CHANGELOG.md` for changes that affect end users, such as shipped
  features, behavioral fixes, and compatibility changes to a public release.
  The 0.0.1 release used the name `genga-panel`. Pre-release renames,
  internal refactors, and benchmark-only changes belong in commit history.
- Commit completed, verified work automatically. Stage only files belonging
  to the task and preserve user edits.
- Use a Linux-style subject such as `mangaspreads: remove pulp usage`. Use a
  short imperative summary and limit every line to 72 characters. Add a brief
  body only when it gives necessary context.

## Integration plan

Expose functions through `goresan.spreads`, `goresan.color`,
`goresan.peaks`, `goresan.gray_shades`, `goresan.levels`,
`goresan.posterize`, and `goresan.deblur`. Copy validated Python
buffers into owned storage before detaching for computation. Ship stubs and
verify the installed wheel on regular and free-threaded CPython. Build the
`abi3-py312` and `abi3t-py315` wheels separately and use a version-specific
build for CPython 3.14t.

### Spread detection

- Port the original PyO3 bindings and stubs. Expose `edge_features`,
  `compute_features`, `score_seam`, `detect_spreads`, and
  `detect_from_features` along with `DetectionParams`, `EdgeFeatures`,
  `SeamScore`, `SpreadResult`, `EDGE_BAND`, and `WORK_H`.
- Accept strided `uint8` buffers shaped `(H, W)` or `(H, W, 1|3|4)`.
  Preserve page numbers, threshold defaults, RTL, forced pairs, threads,
  and skipping unavailable features represented by `None`. Preserve
  the little-endian float32 edge-band format and support loading existing
  pickled `EdgeFeatures` through the old module path using
  `goresan.spreads.load_features`.
- Keep the `std::arch` seam reducer with ARM64 NEON, runtime x86-64 AVX2,
  and a scalar fallback. Preserve the order of float32 lane and tail
  reductions because rounding can change which trim or shift wins. Preserve
  Pillow resize pass order and rounding and the spread detector's mirrored
  Gaussian blur. Keep `pulp` out of the dependency tree.
- Verify exact edge bands, reference scores at their existing tolerances,
  and exact decisions. Run the original binding tests against the goresan
  wheel. The replacement was benchmarked on an Apple M4 and cross-checked
  on x86-64. Run Criterion on native x86-64 before release.

### Color detection

- Load OGSOV and OGSOX explicitly from `.mclrpack` files through one entry
  point. Expose scores, labels, confidence, the fast-gray flag, and OGSOV's
  per-classifier probabilities. Keep the model files separate from wheels.
- Use `../vs-mangacolor` as the reference for Vulkan feature extraction.
  Keep scoring shared with the CPU and preserve OGSOX's eight ordered
  float32 accumulators per tile. Accept device-resident uint8 RGB and RGBA
  and return the same predictions as the decoded-buffer APIs.
- Use only the existing generated RGB inputs for color benchmarks. Generate
  buffers outside timed loops and keep the synthetic cases for both models.
  See `crates/mangacolor/BENCHMARKS.md` for sizes and weights.

### Image analysis and filters

- Reuse the pinned `nimages` algorithms. Move host-independent filter logic
  still in the VapourSynth adapter into shared Rust code. Pass typed results
  between Python operations in place of VapourSynth frame properties.
- Port `PeakStats` with its height and prominence thresholds, white-peak
  controls, median filtering, and book-wide fallback with eligibility flags.
  Resolve book-wide peaks from existing `PeakStats` and return corrected copies.
  Port `PeakGrayShades` with values and percentages. Preserve native sample
  units and the source's luma conversion and median behavior.
- Port `Levels` with fixed or peak-derived endpoints, peak offset, and
  automatic gamma from the raw peak. Port `Posterize` with evenly spaced
  and Lloyd-Max levels and explicit or shade-derived depth. Apply both
  mappings to all sample planes.
- Port both `Deblur` methods and their parameters. Preserve YUV chroma and
  apply the same gamut-limited offset to all RGB channels. Support the
  source's 8–16-bit Gray, RGB, and planar YUV formats, with explicit bit
  depth for `uint16` buffers. Support float32 Gray and RGB for levels and
  float32 Gray, RGB, and YUV for deblur.
- Extract a portable Vulkan backend for the five filters after CPU parity.
  `crates/goresan-vulkan` owns the runtime. Keep it opt-in through the
  `vulkan` Cargo feature and expose transfers through `goresan.gpu`.
  Keep filtered frames resident and read back only histogram counters for
  peaks, gray shades, and Lloyd–Max fitting. Resolve book stats on the host.
  Preserve the upstream GPU format limits and expose execution settings and
  diagnostics through the Python API.
- Replay the upstream golden fixtures through the installed wheel. Cover
  variable dimensions, subsampled YUV, both composition paths, book
  eligibility, and CPU/GPU parity on a Vulkan-capable host.

## Local verification

Set `PYO3_PYTHON` to a supported interpreter for workspace checks. Follow the
model weight setup in `crates/mangacolor/BENCHMARKS.md` when verifying both models.

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo bench --locked -p mangaspreads --bench detect
MANGACOLOR_BENCH_MODELS=/path/to/models MANGACOLOR_BENCH_SIZES=64 \
  cargo bench --locked -p mangacolor --bench detect -- --test
```
