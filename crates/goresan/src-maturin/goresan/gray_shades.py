"""Measure significant gray shades and their share of a page."""

from __future__ import annotations

from ._goresan import GrayShade, GrayShades
from ._goresan import analyze_gray_shades as analyze

__all__ = ["GrayShade", "GrayShades", "analyze"]
