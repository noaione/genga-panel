"""Restore sharpness using deconvolution or edge-masked sharpening."""

from __future__ import annotations

from enum import IntEnum
from typing import Literal, overload

from ._frame import FilteredFrame, Frame, GambaranImage
from ._goresan import apply_deblur
from .gpu import GpuFrame

__all__ = ["Method", "apply"]


class Method(IntEnum):
    """How deblurring restores sharpness."""

    DECONVOLUTION = 0
    EDGE_SHARPEN = 1


type _Method = Method | Literal[0, 1]


@overload
def apply[T: GambaranImage](
    image: T,
    *,
    method: _Method = Method.DECONVOLUTION,
    radius: float = 0.8,
    strength: float | None = None,
    iterations: int = 6,
    threshold: float = 2.0,
    overshoot: float = 0.0,
    bit_depth: int | None = None,
) -> T: ...
@overload
def apply(
    image: Frame,
    *,
    method: _Method = Method.DECONVOLUTION,
    radius: float = 0.8,
    strength: float | None = None,
    iterations: int = 6,
    threshold: float = 2.0,
    overshoot: float = 0.0,
    bit_depth: int | None = None,
) -> FilteredFrame: ...
@overload
def apply(
    image: GpuFrame,
    *,
    method: _Method = Method.DECONVOLUTION,
    radius: float = 0.8,
    strength: float | None = None,
    iterations: int = 6,
    threshold: float = 2.0,
    overshoot: float = 0.0,
    bit_depth: int | None = None,
) -> GpuFrame: ...
def apply(
    image: Frame | GpuFrame | GambaranImage,
    *,
    method: _Method = Method.DECONVOLUTION,
    radius: float = 0.8,
    strength: float | None = None,
    iterations: int = 6,
    threshold: float = 2.0,
    overshoot: float = 0.0,
    bit_depth: int | None = None,
) -> FilteredFrame | GpuFrame | GambaranImage:
    """Sharpen luma while preserving RGB channel differences or YUV chroma.

    `Method.DECONVOLUTION` has default strength 0.65. `Method.EDGE_SHARPEN` uses
    an edge-masked unsharp mask with default strength 0.85 and ignores iterations.
    """
    return apply_deblur(image, bit_depth, Method(method).value, radius, strength, iterations, (threshold, overshoot))
