import importlib
from pathlib import Path

import numpy as np
import pytest

from football_vision.common.schemas import BoundingBox, Detection


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("probe_ball_candidates")


def test_frame_selection_is_sorted_unique_and_in_range(probe):
    assert probe.parse_frames("4,0,2", 5) == [0, 2, 4]
    for value in ("0,0", "-1", "5", ""):
        with pytest.raises(ValueError):
            probe.parse_frames(value, 5)


def test_empty_candidate_sheet_and_edge_crop_are_safe(probe):
    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    assert probe.candidate_sheet(frame, [], set()).shape == (295, 240, 3)
    candidate = Detection("test", 0, 0, "ball", 0.5, BoundingBox(0, 0, 4, 4))
    assert probe.candidate_sheet(frame, [candidate], {"test"}).shape == (295, 960, 3)
