"""Type stubs for the genga_panel native extension module.

The spread declarations originate in mangaspreads (c) 2026-present noaione.
The source is licensed under MPL 2.0.
"""

from __future__ import annotations

from collections.abc import Buffer, Mapping, Sequence

__version__: str
EDGE_BAND: int
"""Columns kept per page side."""
WORK_H: int
"""Height every page is compared at."""

class DetectionParams:
    max_distinct: float
    max_seam_ratio: float
    min_coverage: float
    min_segments: int
    height_tol: float

    def __init__(
        self,
        *,
        max_distinct: float = 0.7,
        max_seam_ratio: float = 2.5,
        min_coverage: float = 0.05,
        min_segments: int = 3,
        height_tol: float = 0.02,
    ) -> None: ...

class EdgeFeatures:
    """Edge bands of one page (a few tens of KB instead of the image)."""

    def __init__(self, height: int, width: int, paper: float, left: bytes, right: bytes) -> None: ...
    @property
    def height(self) -> int: ...
    @property
    def width(self) -> int: ...
    @property
    def paper(self) -> float:
        """Brightness of blank paper on this page."""
    @property
    def portrait(self) -> bool: ...
    @property
    def left(self) -> bytes:
        """Little-endian float32, column-major (`EDGE_BAND` columns of `WORK_H` rows)."""
    @property
    def right(self) -> bytes: ...
    def __getnewargs__(self) -> tuple[int, int, float, bytes, bytes]: ...

class SeamScore:
    is_spread: bool
    reason: str
    seam_ratio: float
    """Seam difference / in-page column difference (~1 = seamless)."""
    corr: float
    coverage: float
    segments: int
    distinct: float
    """Seam fit / best fit with any other page; NaN when not computed."""
    mad: float

class SpreadResult:
    first: int
    second: int
    left: int
    right: int
    forced: bool
    score: SeamScore | None

# A uint8 buffer of any layout (e.g. numpy) shaped (H, W) or (H, W, 1 | 3 | 4).
type _Pixels = Buffer

def edge_features(image: _Pixels) -> EdgeFeatures: ...
def compute_features(pages: Mapping[int, _Pixels], *, threads: int | None = None) -> dict[int, EdgeFeatures]: ...
def score_seam(left: _Pixels, right: _Pixels, *, params: DetectionParams | None = None) -> SeamScore: ...
def detect_spreads(
    pages: Mapping[int, _Pixels],
    *,
    rtl: bool = False,
    pairs: Sequence[tuple[int, int]] = (),
    detect: bool = True,
    threads: int | None = None,
    params: DetectionParams | None = None,
) -> list[SpreadResult]: ...
def detect_from_features(
    features: Mapping[int, EdgeFeatures | None],
    *,
    rtl: bool = False,
    pairs: Sequence[tuple[int, int]] = (),
    detect: bool = True,
    params: DetectionParams | None = None,
) -> list[SpreadResult]: ...

class OgsovPrediction:
    score: float
    is_color: bool
    confidence: float
    fast_gray: bool
    @property
    def probabilities(self) -> tuple[float, float, float, float, float]: ...

class OgsoxPrediction:
    score: float
    is_color: bool
    confidence: float
    fast_gray: bool

def ogsov_available() -> bool: ...
def ogsox_available() -> bool: ...
def detect_ogsov(image: Buffer) -> OgsovPrediction: ...
def detect_ogsox(image: Buffer) -> OgsoxPrediction: ...
