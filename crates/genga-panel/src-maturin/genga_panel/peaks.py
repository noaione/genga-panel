"""Find black and white peaks for individual pages or a book."""

from __future__ import annotations

from ._genga_panel import PeakOptions, PeakStats
from ._genga_panel import analyze_peaks as analyze
from ._genga_panel import resolve_book_peaks as resolve_book

__all__ = ["PeakOptions", "PeakStats", "analyze", "resolve_book"]
