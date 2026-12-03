from __future__ import annotations

import lzma
import os
import struct
from pathlib import Path

import pytest

from genga_panel import color


@pytest.fixture(scope="session")
def color_models(tmp_path_factory: pytest.TempPathFactory) -> dict[str, color.Model]:
    directory = os.environ.get("GENGA_TEST_MODELS")
    if directory is None:
        paths = tmp_path_factory.mktemp("color-models")
        for family, tag, version, parameters in (
            ("ogsov", b"OGSV", 2, 280_065),
            ("ogsox", b"OGSX", 3, 7_282),
        ):
            # Five zero-filled classifiers and an all-false lookup table.
            header = struct.pack("<4sI4sII", b"MCLR", 1, tag, version, 256)
            lookup = struct.pack("<II", 1, 256**3)
            body = lzma.compress(bytes(5 * parameters * 4) + lookup, check=lzma.CHECK_CRC32)
            (paths / f"{family}-v1.mclrpack").write_bytes(header + body)
    else:
        paths = Path(directory)
    return {family: color.load_model(paths / f"{family.lower()}-v1.mclrpack") for family in ("OGSOV", "OGSOX")}
