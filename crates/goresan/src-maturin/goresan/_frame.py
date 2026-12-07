"""Buffer types shared by the pixel-processing functions."""

from __future__ import annotations

from collections.abc import Buffer
from typing import Protocol


class GambaranImage(Protocol):
    """The parts of `gambaran.Image` that identify it without importing gambaran."""

    @property
    def mode(self) -> str: ...
    @property
    def bit_depth(self) -> int: ...
    @property
    def icc_profile(self) -> bytes | None: ...


type Frame = Buffer | tuple[Buffer, Buffer, Buffer]
type FilteredFrame = memoryview | tuple[memoryview, memoryview, memoryview]
