"""Buffer types shared by the pixel-processing functions."""

from __future__ import annotations

from collections.abc import Buffer

type Frame = Buffer | tuple[Buffer, Buffer, Buffer]
type FilteredFrame = memoryview | tuple[memoryview, memoryview, memoryview]
