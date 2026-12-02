"""Classify decoded RGB or RGBA buffers using OGSOV and OGSOX."""

from __future__ import annotations

from ._genga_panel import (
    OgsovPrediction,
    OgsoxPrediction,
    detect_ogsov,
    detect_ogsox,
    ogsov_available,
    ogsox_available,
)

__all__ = [
    "OgsovPrediction",
    "OgsoxPrediction",
    "detect_ogsov",
    "detect_ogsox",
    "ogsov_available",
    "ogsox_available",
]
