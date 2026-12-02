"""Manage a Vulkan device and transfer decoded integer images."""

from __future__ import annotations

from ._genga_panel import Device, GpuFrame
from ._genga_panel import vulkan_is_built as is_built

__all__ = ["Device", "GpuFrame", "is_built"]
