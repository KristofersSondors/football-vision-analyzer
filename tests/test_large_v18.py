from pathlib import Path

import numpy as np
import pytest

from football_vision.common.schemas import BoundingBox, Detection


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import score_large_v18

    return score_large_v18


def det(i, x=10, conf=0.8):
    return Detection(
        str(i), i, i / 25, "player", conf, BoundingBox(x, 10, x + 12, 42), source_class_id=1
    )


def test_empty_and_duplicate(pilot):
    gt = np.array([[10, 10, 22, 42]])
    assert pilot.raw_counts([], gt)["fn"] == 1
    assert pilot.raw_counts([det(0), det(0)], gt) == {"tp": 1, "fp": 1, "fn": 0}


def test_real_box_required(pilot):
    base = {0: [det(0)], 1: [], 2: [det(2)]}
    extra = {0: [], 1: [det(1)], 2: []}
    assert pilot.supplement(base, extra, 1)[1] == [det(1)]
    for v in [[], [det(1, 80)], [det(1, conf=0.25)]]:
        extra[1] = v
        assert not pilot.supplement(base, extra, 1)[1]


def test_both_flanks_required(pilot):
    base = {0: [det(0)], 1: [], 2: []}
    extra = {0: [], 1: [det(1)], 2: []}
    assert not pilot.supplement(base, extra, 1)[1]
    base[1] = [det(1, conf=0.55)]
    base[2] = [det(2)]
    assert pilot.supplement(base, extra, 1)[1] == base[1]
