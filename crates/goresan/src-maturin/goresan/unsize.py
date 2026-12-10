"""Find the size an upscaled page was resized from."""

from __future__ import annotations

from enum import StrEnum

from ._goresan import Detection, Resolution
from ._goresan import detect_resolution as detect

__all__ = ["Detection", "Method", "Resolution", "detect"]


class Method(StrEnum):
    """How a candidate size is scored. The string names also work."""

    SIGN = "sign"
    MAGNITUDE = "magnitude"
