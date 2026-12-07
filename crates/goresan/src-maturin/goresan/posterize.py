"""Reduce the number of levels in decoded integer samples."""

from __future__ import annotations

from enum import IntEnum
from typing import Literal, overload

from ._frame import FilteredFrame, Frame, GambaranImage
from ._goresan import apply_posterize
from .gpu import GpuFrame
from .gray_shades import GrayShades

__all__ = ["Method", "apply"]


class Method(IntEnum):
    """How posterization picks its output levels."""

    EVENLY_SPACED = 0
    LLOYD_MAX = 1


type _Method = Method | Literal[0, 1]


@overload
def apply[T: GambaranImage](
    image: T,
    *,
    bits: int | None = None,
    method: _Method = Method.EVENLY_SPACED,
    shades: GrayShades | None = None,
    bit_depth: int | None = None,
) -> T: ...
@overload
def apply(
    image: Frame,
    *,
    bits: int | None = None,
    method: _Method = Method.EVENLY_SPACED,
    shades: GrayShades | None = None,
    bit_depth: int | None = None,
) -> FilteredFrame: ...
@overload
def apply(
    image: GpuFrame,
    *,
    bits: int | None = None,
    method: _Method = Method.EVENLY_SPACED,
    shades: GrayShades | None = None,
    bit_depth: int | None = None,
) -> GpuFrame: ...
def apply(
    image: Frame | GpuFrame | GambaranImage,
    *,
    bits: int | None = None,
    method: _Method = Method.EVENLY_SPACED,
    shades: GrayShades | None = None,
    bit_depth: int | None = None,
) -> FilteredFrame | GpuFrame | GambaranImage:
    """Reduce levels in each plane, preserving the input sample format."""
    return apply_posterize(image, bits=bits, method=Method(method).value, shades=shades, bit_depth=bit_depth)
