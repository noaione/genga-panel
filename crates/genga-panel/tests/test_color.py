from collections.abc import Buffer, Callable

import numpy as np
import pytest

from genga_panel import color

type Prediction = color.OgsovPrediction | color.OgsoxPrediction


@pytest.mark.parametrize(
    ("available", "detect", "prediction_type"),
    [
        (color.ogsov_available, color.detect_ogsov, color.OgsovPrediction),
        (color.ogsox_available, color.detect_ogsox, color.OgsoxPrediction),
    ],
)
def test_color_buffers(
    available: Callable[[], bool],
    detect: Callable[[Buffer], Prediction],
    prediction_type: type[Prediction],
) -> None:
    rgb = np.random.default_rng(0).integers(0, 256, (32, 35, 3), dtype=np.uint8)
    with pytest.raises(TypeError, match="uint8"):
        detect(rgb.astype(np.float32))
    with pytest.raises(ValueError, match="channels"):
        detect(rgb[..., 0])
    if not available():
        with pytest.raises(RuntimeError, match="model asset"):
            detect(rgb)
        return

    gray = detect(np.full_like(rgb, 127))
    assert isinstance(gray, prediction_type)
    assert gray.fast_gray and not gray.is_color
    assert gray.confidence == pytest.approx(100.0)

    rgba = np.zeros((*rgb.shape[:2], 4), dtype=np.uint8, order="F")
    rgba[..., :3] = rgb
    prediction = detect(rgb[:, ::-1])
    assert not prediction.fast_gray
    assert 0.0 <= prediction.confidence <= 100.0
    assert prediction.score == detect(rgba[:, ::-1]).score
    if isinstance(prediction, color.OgsovPrediction):
        assert len(prediction.probabilities) == 5
        assert all(0.0 <= probability <= 1.0 for probability in prediction.probabilities)
