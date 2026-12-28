from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import score_large_v19

    return score_large_v19


def test_comparison_never_reuses_existing_conflict(audit):
    old = [[10, 11, 1, 2, 4]]
    new = [[10, 12, 1, 2, 24], [11, 12, 1, 2, 7], [10, 11, 2, 1, 8]]
    result = audit.compare_events(old, new)
    assert result["shared"] == 1 and len(result["new"]) == 2 and not result["removed"]


def test_changed_owner_across_unseen_box(audit):
    x = np.array([[i, 1, 1, 11, 31, 0.7, 7] for i in range(7)])
    idx = np.full((7, 2), -1)
    idx[:3, 0] = np.arange(3)
    idx[4:, 1] = np.arange(4, 7)
    result = audit.transitions(x, idx)
    assert result["transitions"] == result["persistent"] == [[2, 4, 1, 2, 7]]
    base = x.copy()
    base[3:, 6] = 8
    test = audit.link_audit(x, idx, base)
    assert test["direct"] == {"unknown": 1}
    assert test["window"] == {"conflict": 1}


def test_new_edge_matches_player_on_both_sides(audit):
    x = np.array([[i, 1, 1, 11, 31, 0.7, 7] for i in range(6)])
    base = x.copy()
    base[3:, 6] = 8
    test = audit.link_audit(x, np.arange(6)[:, None], base)
    assert test["direct"] == test["window"] == {"agree": 1}
