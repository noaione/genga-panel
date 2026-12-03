"""Classify decoded RGB or RGBA buffers using OGSOV and OGSOX."""

from __future__ import annotations

from ._genga_panel import (
    Model,
    OgsovPrediction,
    OgsoxPrediction,
    load_model,
)

__all__ = [
    "Model",
    "OgsovPrediction",
    "OgsoxPrediction",
    "load_model",
]
