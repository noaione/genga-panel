#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "onnx>=1.17"]
# ///
"""Repack OGSOV and OGSOX source weights into portable runtime model files."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import onnx
from google.protobuf.message import DecodeError
from onnx import numpy_helper

LOOKUP_SHAPE = (256, 256, 256)
OGSOV_LAYERS = ((0, 512, 32), (3, 512, 512), (6, 1, 512))
OGSOX_SHAPES = {
    "W1": (256, 9),
    "b1": (256,),
    "ln1g": (128,),
    "ln1b": (128,),
    "W2": (16, 128),
    "b2": (16,),
    "ln2g": (16,),
    "ln2b": (16,),
    "Wa1": (16, 64),
    "ba1": (64,),
    "Wa2": (64,),
    "Wc1": (64, 16),
    "bc1": (64,),
    "Wc2": (2, 64),
    "bc2": (2,),
}


def read_mask(source: Path) -> np.ndarray:
    with np.load(source, allow_pickle=False) as arrays:
        mask = arrays["mask_lookup"]
    if mask.shape != LOOKUP_SHAPE or mask.dtype.kind not in "biu" or mask.itemsize != 1:
        raise ValueError(f"{source}: mask_lookup must have shape {LOOKUP_SHAPE} and bool, int8 or uint8 dtype")
    return np.ascontiguousarray(mask, dtype=bool)


def encode_lookup(mask: np.ndarray) -> tuple[int, bytes]:
    flat = mask.ravel()
    edges = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    # An extra zero boundary starts the stream with a false run when needed.
    start = [0, 0] if flat[0] else [0]
    runs = np.diff(np.concatenate((start, edges, [flat.size]))).astype("<u4")

    channels = np.arange(256)
    gr_max = np.maximum.outer(channels, channels)
    gr_min = np.minimum.outer(channels, channels)
    min_spread = 256
    for blue, selected in enumerate(mask):
        if selected.any():
            spread = np.maximum(gr_max, blue) - np.minimum(gr_min, blue)
            min_spread = min(min_spread, int(spread[selected].min()))
    return min_spread, struct.pack("<I", runs.size) + runs.tobytes()


def read_tensor(array: np.ndarray, shape: tuple[int, ...], label: str, *, item_sizes: tuple[int, ...]) -> np.ndarray:
    if array.shape != shape or array.dtype.kind != "f" or array.itemsize not in item_sizes:
        raise ValueError(f"{label}: expected shape {shape} and float dtype, got {array.shape} {array.dtype}")
    with np.errstate(over="ignore"):
        values = np.ascontiguousarray(array, dtype="<f4")
    if not np.isfinite(values).all():
        raise ValueError(f"{label}: parameters must be finite in float32")
    return values


def read_ogsov(source: Path) -> dict[str, np.ndarray]:
    tensors = {}
    with np.load(source, allow_pickle=False) as arrays:
        for classifier in range(5):
            for layer, rows, columns in OGSOV_LAYERS:
                for suffix, shape in (("weight", (rows, columns)), ("bias", (rows,))):
                    name = f"{classifier}.{layer}.{suffix}"
                    tensors[name] = read_tensor(arrays[name], shape, f"{source}: {name}", item_sizes=(4, 8))
    return tensors


def read_ogsox(source: Path) -> dict[str, np.ndarray]:
    graph = onnx.load(source, load_external_data=False).graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    tensors = {}
    for head, value in enumerate((93, 128, 162, 196, 230)):
        for index, (name, shape) in enumerate(OGSOX_SHAPES.items()):
            initializer = {
                "Wa1": f"val_{value}",
                "Wa2": f"val_{value + 2}",
            }.get(name, f"lifted_tensor_{1 + 15 * head + index}")
            tensor = initializers[initializer]
            label = f"{source}: head {head} {name} ({initializer})"
            if tensor.data_location == onnx.TensorProto.EXTERNAL:
                raise ValueError(f"{label}: expected inline data")
            source_shape = (*shape, 1) if name == "Wa2" else shape
            values = read_tensor(numpy_helper.to_array(tensor), source_shape, label, item_sizes=(4,))
            # Wa1 is stored input-major. Wa2's only column is the stored vector.
            tensors[f"{head}.{name}"] = values.reshape(shape)
    return tensors


def pack_model(
    family: str,
    magic: bytes,
    format_version: int,
    tensors: dict[str, np.ndarray],
    mask: np.ndarray,
    sources: dict[str, Path],
    *,
    revision: int,
) -> tuple[str, bytes]:
    min_spread, lookup = encode_lookup(mask)
    payload = bytearray(struct.pack("<4sII", magic, format_version, min_spread))
    entries = []
    for name, values in tensors.items():
        entries.append({"name": name, "shape": list(values.shape), "offset": len(payload), "bytes": values.nbytes})
        payload.extend(values.tobytes(order="C"))

    lookup_offset = len(payload)
    payload.extend(lookup)
    source_metadata = {}
    for role, path in sources.items():
        with path.open("rb") as source:
            source_metadata[role] = {"file": path.name, "sha256": hashlib.file_digest(source, "sha256").hexdigest()}
    manifest = {
        "schema_version": 1,
        "model": {"family": family, "revision": revision},
        "payload": {
            "magic": magic.decode("ascii"),
            "format_version": format_version,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
        "parameters": {"dtype": "<f4", "order": "C", "tensors": entries},
        "lookup": {
            "shape": LOOKUP_SHAPE,
            "axes": ["blue", "green", "red"],
            "order": "C",
            "encoding": "alternating-false-true-rle",
            "dtype": "<u4",
            "run_count_offset": lookup_offset,
            "runs_offset": lookup_offset + 4,
            "run_count": (len(lookup) - 4) // 4,
            "min_spread": min_spread,
        },
        "sources": source_metadata,
    }
    metadata = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    header = struct.pack("<4s4sIII", b"MCLR", magic, 1, revision, len(metadata))
    return f"{family}-v{revision}.mclrpack", header + metadata + payload


def write_pack(path: Path, packed: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as temporary:
        temporary.write(packed)
        # Close the handle before replacing the destination on Windows.
        temporary.close()
        Path(temporary.name).replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, required=True, help="directory containing the source NPZ and ONNX files"
    )
    parser.add_argument("--output", type=Path, required=True, help="root of the packed model directory")
    parser.add_argument("--model", choices=("all", "ogsov", "ogsox"), default="all")
    args = parser.parse_args()

    ogsov = args.weights / "ogsov_weights.npz"
    if not ogsov.is_file():
        ogsov = args.weights / "ogsov.npz"
    ogsox = args.weights / "ogsox_classifier_optimized.onnx"
    lookup = args.weights / "ogsox_lookup_table.npz"
    packages = []
    try:
        ogsov_mask = read_mask(ogsov) if args.model != "ogsox" else None
        if ogsov_mask is not None:
            packages.append(
                pack_model("ogsov", b"OGSV", 1, read_ogsov(ogsov), ogsov_mask, {"weights": ogsov}, revision=1)
            )
        if args.model != "ogsov":
            lookup_source = lookup if lookup.is_file() else ogsov
            ogsox_mask = ogsov_mask if lookup_source == ogsov and ogsov_mask is not None else read_mask(lookup_source)
            if ogsov_mask is not None and not np.array_equal(ogsov_mask, ogsox_mask):
                raise ValueError(f"{ogsov} and {lookup} have different mask_lookup tables")
            packages.append(
                pack_model(
                    "ogsox",
                    b"OGSX",
                    2,
                    read_ogsox(ogsox),
                    ogsox_mask,
                    {"weights": ogsox, "lookup": lookup_source},
                    revision=1,
                )
            )

        args.output.mkdir(parents=True, exist_ok=True)
        for name, packed in packages:
            path = args.output / name
            write_pack(path, packed)
            print(f"{path} ({len(packed)} bytes)")
    except (OSError, KeyError, ValueError, DecodeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
