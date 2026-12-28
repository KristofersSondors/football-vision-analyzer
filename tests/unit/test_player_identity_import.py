import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


def importer():
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location(
        "player_identity_clip_import", scripts / "import_player_identity_clip.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def valid():
    return np.array(
        [
            [0, 1, 10, 10, 20, 30],
            [0, 2, 40, 10, 20, 30],
            [1, 1, 11, 10, 20, 30],
            [1, 2, 41, 10, 20, 30],
        ],
        dtype=float,
    )


def test_paired_clip_label_validation():
    stats = importer().validate_labels(valid(), frame_count=2, width=100, height=100)
    assert stats["observations"] == 4 and stats["identities"] == 2
    assert stats["observations_per_frame_range"] == [2, 2]


@pytest.mark.parametrize(
    "field,value", [(0, 8), (1, -1), (2, -5), (3, 101), (4, 0), (5, float("nan"))]
)
def test_label_corruption_or_coordinate_mismatch_is_not_silently_fixed(field, value):
    rows = valid()
    rows[0, field] = value
    with pytest.raises(ValueError):
        importer().validate_labels(rows, frame_count=2, width=100, height=100)
