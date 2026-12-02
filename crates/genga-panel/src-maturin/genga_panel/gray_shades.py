"""Measure significant gray shades and their share of a page."""

from __future__ import annotations

from ._genga_panel import GrayShade, GrayShades
from ._genga_panel import analyze_gray_shades as analyze

__all__ = ["GrayShade", "GrayShades", "analyze"]
