# mangacolor — validation and benchmarks

The CPU port of the two `vs-mangacolor` models.

Pack both models using the steps in [MODELS.md](MODELS.md) before benchmarking.
The two payloads match the upstream `assets/{ogsov,ogsox}.bin` byte for byte.

## Parity with the references

`examples/parity.rs` classifies a raw interleaved RGB file:

```sh
cargo run --release -p mangacolor --example parity -- \
  /path/to/models/ogsov-v1.mclrpack page.rgb 1025 777
```

The Python references in `../vs-mangacolor/tests/references/` take the same
pixels in BGR.  On the synthetic fixtures used when the port landed (near-gray,
spot colour, gradient, noise, and a 1025x777 gradient that exercises OGSOX
tiling):

* labels matched on every fixture for both models;
* OGSOV confidence agreed with the reference within float32 accumulation noise
  (≤ 1e-5 absolute);
* OGSOX's signed score agreed with both the full ONNX graph and the
  fast-feature reference within 1e-5 (the port follows the graph's own
  eight-lane reduction, so it lands on one or the other depending on the tile).

## Benchmarks

```sh
MANGACOLOR_BENCH_MODELS=/path/to/models MANGACOLOR_BENCH_SIZES=1024,2048 \
  cargo bench -p mangacolor --bench detect
```

Both models run on generated RGB canvases. The benchmark measures the one-pass
de-interleave into reusable planes (NEON structure loads on aarch64) plus the
model's own kernels.  That is the cost yosh pays per decoded page.

### Port vs the superseded `ogsov` crate

Apple M4, 2048x2048 synthetic canvases, release profile, criterion means:

| canvas | old `ogsov` (planar input) | this port (RGBA-ready) | speed-up |
| --- | ---: | ---: | ---: |
| solid gray | 1.13 ms | 0.45 ms | 2.5x |
| near gray | 13.85 ms | 8.56 ms | 1.6x |
| color gradient | 13.77 ms | 8.14 ms | 1.7x |
| manga spot colour | 10.74 ms | 6.94 ms | 1.5x |
| color noise | 12.43 ms | 5.01 ms | 2.5x |

The old crate had no SIMD per-pixel kernels and took interleaved RGB directly;
the port adds the NEON/AVX2/AVX-512 mask test, the vectorised dense kernels,
the bounded-histogram order statistics, and a NEON de-interleave (so the new
numbers include work the old ones did not).

OGSOX on the same canvases is 1.6–2.1 ms (512² tiling, five attention heads).

The per-pixel SIMD kernels are selected at compile time, as in
`vs-mangacolor`: on aarch64 NEON is part of the baseline, while on x86-64 the
AVX2/AVX-512 kernels exist only when the build enables those target features.
The Windows x64 release and artifact builds pass `-C target-feature=+avx2` (with
`+crt-static`), so those binaries use the AVX2 kernels and require an AVX2 CPU
(2013+).  AVX-512 is deliberately not enabled: consumer CPUs since Alder Lake
ship without it.  The Linux x64 build keeps the baseline and therefore takes the
scalar kernels; the same flag there enables them.  Runtime CPU dispatch would
give x86 the vector paths without raising the baseline.


## Tests

```sh
cargo test -p mangacolor
```

The crate's tests cover: the SIMD/scalar differential checks (per-pixel scans,
dense kernels, de-interleave), the histogram-reuse invariants, the ONNX-derived
tile geometry, and the ported reference tests.
