"""Detect two-page spreads from decoded grayscale, RGB, and RGBA buffers."""

from __future__ import annotations

import pickle  # ruff: ignore[suspicious-pickle-import]
from typing import BinaryIO

from ._genga_panel import (
    EDGE_BAND,
    WORK_H,
    DetectionParams,
    EdgeFeatures,
    SeamScore,
    SpreadResult,
    compute_features,
    detect_from_features,
    detect_spreads,
    edge_features,
    score_seam,
)

__all__ = [
    "EDGE_BAND",
    "WORK_H",
    "DetectionParams",
    "EdgeFeatures",
    "SeamScore",
    "SpreadResult",
    "compute_features",
    "detect_from_features",
    "detect_spreads",
    "edge_features",
    "load_features",
    "score_seam",
]


class _FeatureUnpickler(pickle.Unpickler):  # ruff: ignore[suspicious-pickle-usage]
    def find_class(self, module: str, name: str) -> type[EdgeFeatures]:
        if name == "EdgeFeatures" and module in {"mangaspreads._mangaspreads", "genga_panel.spreads"}:
            return EdgeFeatures
        raise pickle.UnpicklingError(f"unsupported feature cache class {module}.{name}")


def load_features(file: BinaryIO) -> EdgeFeatures | dict[int, EdgeFeatures | None]:
    """Load a pickled feature or page-keyed cache from genga-panel or mangaspreads."""
    features = _FeatureUnpickler(file).load()
    if isinstance(features, EdgeFeatures):
        return features
    if isinstance(features, dict) and all(
        isinstance(key, int) and (value is None or isinstance(value, EdgeFeatures)) for key, value in features.items()
    ):
        return features
    raise pickle.UnpicklingError("expected EdgeFeatures or a page-keyed feature cache")
