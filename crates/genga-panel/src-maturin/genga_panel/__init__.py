"""
genga_panel
~~~~~~~~~~~
Tools for processing manga pages.

:copyright: (c) 2026-present serik.at collective & anon
:license: MPL 2.0, see LICENSE for more details.
"""

from __future__ import annotations

from . import color, deblur, gpu, gray_shades, levels, peaks, posterize, spreads
from ._genga_panel import __version__

__all__ = ["__version__", "color", "deblur", "gpu", "gray_shades", "levels", "peaks", "posterize", "spreads"]
