"""Adjust the black point, white point, and gamma of decoded samples."""

from __future__ import annotations

from ._frame import FilteredFrame, Frame
from ._genga_panel import apply_levels
from .peaks import PeakStats

__all__ = ["apply"]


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
) -> FilteredFrame:
    """Apply fixed endpoints or consume peaks from `peaks.analyze`.

    Integer endpoints and peak offsets use native sample code values. If
    `auto_gamma` is set, derive gamma from the raw black point before adding
    the offset. Float32 Gray and RGB use fixed endpoints in 8-bit code values.
    """
    return apply_levels(image, bit_depth, (black, white), gamma, peak_offset, auto_gamma, stats)
