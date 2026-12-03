# Mangacolor model packs

Each `.mclrpack` holds one model. The two current packs are
`ogsov-v1.mclrpack` and `ogsox-v1.mclrpack`. Load either file explicitly
through the same entry point. The header identifies the model even if you
rename the file.

```python
from genga_panel import color

model = color.load_model("ogsox-v1.mclrpack")
prediction = model.detect(decoded_rgb)
```

Keep the loaded model to classify more pages. `model.family` is `OGSOV` or
`OGSOX` and `model.revision` identifies its revision. `detect()` returns an
`OgsovPrediction` or `OgsoxPrediction` accordingly. Rust callers use
`mangacolor::Model::from_file()` and match the `Prediction` enum returned by
`Model::detect()`.

## Repack source weights

```sh
uv run --python 3.13 --script crates/mangacolor/tools/repack.py \
  --weights /path/to/source-weights --output /path/to/models
```

The input directory contains `ogsov_weights.npz` (or `ogsov.npz`) and
`ogsox_classifier_optimized.onnx`. OGSOX uses `ogsox_lookup_table.npz` when
present and otherwise takes the lookup from the OGSOV NPZ. When packing both
models with a separate OGSOX lookup, the script verifies that both sources
agree. Use `--model ogsov` or `--model ogsox` to pack an individual model.

## File layout

Integers use little-endian byte order. The 20-byte header uses the layout
`<4s4sIII` and is followed by a UTF-8 JSON manifest and the binary payload.

| Offset | Field | Value |
| --- | --- | --- |
| 0 | Container magic | `MCLR` |
| 4 | Model family tag | `OGSV` or `OGSX` |
| 8 | Container version | `1` |
| 12 | Model revision | `1` for each current model |
| 16 | Manifest length | Byte count, up to 1 MiB |
| 20 | Manifest | UTF-8 JSON |
| 20 + manifest length | Payload | Model parameters and lookup |

The manifest records the payload format and SHA-256 digest, the source file
names and digests, and each tensor's name, shape, byte length and offset.
Tensor offsets are relative to the start of the payload. Parameters are
little-endian float32 in C order, with OGSOX `Wa1` shaped `(16, 64)` in
input-major order. The manifest also describes the run-length lookup,
including its offsets, shape and axis order. Read `run_count` little-endian
`u32` lengths at `runs_offset`, alternating false and true from the first run,
and reshape the resulting values to `(256, 256, 256)` in blue, green, red order.

The loader uses the fixed header for dispatch and validates the payload's
magic, format version, sizes, finite parameters and lookup runs. The manifest
offsets and digests are available to tools that inspect or unpack the file.

The container version describes how the file is framed. The model revision
identifies the inference implementation, and the payload format version
describes the binary representation of the parameters and lookup. The current
OGSOX uses model revision `1` with an `OGSX` format-version `2` payload.
OGSOXv2 can use the same `OGSX` family tag with model revision `2` and ship as
`ogsox-v2.mclrpack`. Adding it requires a repacker and runtime implementation
for its model revision.
