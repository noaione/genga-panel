"""Restore sharpness using deconvolution or edge-masked sharpening."""

from __future__ import annotations

from typing import overload

from ._frame import FilteredFrame, Frame
from ._genga_panel import apply_deblur
from .gpu import GpuFrame

__all__ = ["apply"]


@overload
def apply(
    image: Frame,
    *,
    method: int = 0,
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
    method: int = 0,
    radius: float = 0.8,
    strength: float | None = None,
    iterations: int = 6,
    threshold: float = 2.0,
    overshoot: float = 0.0,
    bit_depth: int | None = None,
) -> GpuFrame: ...
def apply(
    image: Frame | GpuFrame,
    *,
    method: int = 0,
    radius: float = 0.8,
    strength: float | None = None,
    iterations: int = 6,
    threshold: float = 2.0,
    overshoot: float = 0.0,
    bit_depth: int | None = None,
) -> FilteredFrame | GpuFrame:
    """Sharpen luma while preserving RGB channel differences or YUV chroma.

    Method 0 uses deconvolution with default strength 0.65. Method 1 uses
    an edge-masked unsharp mask with default strength 0.85 and ignores iterations.
    """
    return apply_deblur(image, bit_depth, method, radius, strength, iterations, (threshold, overshoot))
