"""Adjust the black point, white point, and gamma of decoded samples."""

from __future__ import annotations

from typing import overload

from ._frame import FilteredFrame, Frame, GambaranImage
from ._goresan import apply_levels
from .gpu import GpuFrame
from .peaks import PeakStats

__all__ = ["apply"]


@overload
def apply[T: GambaranImage](
    image: T,
    *,
    black: float | None = None,
    white: float | None = None,
    gamma: float = 1.0,
    peak_offset: int = 0,
    auto_gamma: bool = False,
    stats: PeakStats | None = None,
    bit_depth: int | None = None,
) -> T: ...
@overload
def apply(
    image: Frame,
    *,
    black: float | None = None,
    white: float | None = None,
    gamma: float = 1.0,
    peak_offset: int = 0,
    auto_gamma: bool = False,
    stats: PeakStats | None = None,
    bit_depth: int | None = None,
) -> FilteredFrame: ...
@overload
def apply(
    image: GpuFrame,
    *,
    black: float | None = None,
    white: float | None = None,
    gamma: float = 1.0,
    peak_offset: int = 0,
    auto_gamma: bool = False,
    stats: PeakStats | None = None,
    bit_depth: int | None = None,
) -> GpuFrame: ...
def apply(
    image: Frame | GpuFrame | GambaranImage,
    *,
    black: float | None = None,
    white: float | None = None,
    gamma: float = 1.0,
    peak_offset: int = 0,
    auto_gamma: bool = False,
    stats: PeakStats | None = None,
    bit_depth: int | None = None,
) -> FilteredFrame | GpuFrame | GambaranImage:
    """Apply fixed endpoints or consume peaks from `peaks.analyze`.

    Integer endpoints and peak offsets use native sample code values. If
    `auto_gamma` is set, derive gamma from the raw black point before adding
    the offset. Float32 Gray and RGB use fixed endpoints in 8-bit code values.
    """
    return apply_levels(image, bit_depth, (black, white), gamma, peak_offset, auto_gamma, stats)
