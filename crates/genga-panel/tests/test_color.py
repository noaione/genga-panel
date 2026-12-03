import struct
from pathlib import Path

import numpy as np
import pytest

from genga_panel import color


@pytest.mark.parametrize(
    ("family", "prediction_type"),
    [("OGSOV", color.OgsovPrediction), ("OGSOX", color.OgsoxPrediction)],
)
def test_color_buffers(
    color_models: dict[str, color.Model],
    family: str,
    prediction_type: type[color.OgsovPrediction | color.OgsoxPrediction],
) -> None:
    model = color_models[family]
    assert model.family == family
    assert model.revision == 1
    rgb = np.random.default_rng(0).integers(0, 256, (32, 35, 3), dtype=np.uint8)
    with pytest.raises(TypeError, match="uint8"):
        model.detect(rgb.astype(np.float32))
    with pytest.raises(ValueError, match="channels"):
        model.detect(rgb[..., 0])

    gray = model.detect(np.full_like(rgb, 127))
    assert isinstance(gray, prediction_type)
    assert gray.fast_gray and not gray.is_color
    assert gray.confidence == pytest.approx(100.0)

    rgba = np.zeros((*rgb.shape[:2], 4), dtype=np.uint8, order="F")
    rgba[..., :3] = rgb
    prediction = model.detect(rgb[:, ::-1])
    assert not prediction.fast_gray
    assert 0.0 <= prediction.confidence <= 100.0
    assert prediction.score == model.detect(rgba[:, ::-1]).score
    if isinstance(prediction, color.OgsovPrediction):
        assert len(prediction.probabilities) == 5
        assert all(0.0 <= probability <= 1.0 for probability in prediction.probabilities)


@pytest.mark.parametrize(
    ("tag", "revision", "message"),
    [(b"OGSV", 1, "OGSOV is unusable: .*too short for a header"), (b"OGSX", 2, "OGSOX is unusable: .*revision 2")],
)
def test_model_errors_name_the_family(tmp_path: Path, tag: bytes, revision: int, message: str) -> None:
    path = tmp_path / "renamed.mclrpack"
    path.write_bytes(struct.pack("<4s4sIII", b"MCLR", tag, 1, revision, 2) + b"{}")
    with pytest.raises(RuntimeError, match=rf"^{message}"):
        color.load_model(path)
