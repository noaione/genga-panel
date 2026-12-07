"""Find black and white peaks for individual pages or a book."""

from __future__ import annotations

from ._goresan import PeakOptions, PeakStats
from ._goresan import analyze_peaks as analyze
from ._goresan import resolve_book_peaks as resolve_book

__all__ = ["PeakOptions", "PeakStats", "analyze", "resolve_book"]
