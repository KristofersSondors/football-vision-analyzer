import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "external_stage", Path(__file__).resolve().parents[1] / "scripts/stage_external_ball_batch.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_conversion_preserves_pixel_geometry():
    assert module.convert_box([0, 0.5, 0.5, 0.1, 0.2], 1920, 1080) == pytest.approx(
        [864, 432, 192, 216]
    )


@pytest.mark.parametrize(
    "row",
    [
        [1, 0.5, 0.5, 0.1, 0.1],
        [0, 0.5, 0.5, -0.1, 0.1],
        [0, 0, 0, 0.1, 0.1],
        [0, float("nan"), 0.5, 0.1, 0.1],
        [0, 0.5],
    ],
)
def test_rejects_invalid_rows(row):
    with pytest.raises(ValueError):
        module.convert_box(row, 1920, 1080)
