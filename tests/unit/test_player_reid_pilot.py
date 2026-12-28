import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


def pilot():
    path = Path(__file__).resolve().parents[2] / "scripts/run_player_reid_head_pilot.py"
    spec = importlib.util.spec_from_file_location("player_reid_head_pilot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_clean_crop_gate_excludes_overlaps_and_tiny_boxes():
    rows = np.array(
        [
            [0, 1, 10, 10, 15, 40],
            [0, 2, 12, 10, 15, 40],
            [0, 3, 70, 10, 15, 40],
            [0, 4, 100, 10, 4, 12],
        ]
    )
    assert pilot().clean_crop_indices(rows) == [2]


def test_retrieval_matches_anonymous_ids_not_classifier_indices():
    f = torch.tensor([[1.0, 0], [0, 1], [1, 0]])
    ids = torch.tensor([11, 99, 11])
    result = pilot().retrieval(f, ids, f[:2], ids[:2])
    assert result["rank1"] == 1 and result["identities"] == 2
    with pytest.raises(ValueError):
        pilot().retrieval(f, ids, f[:1], torch.tensor([300]))


def test_triplet_rejects_batches_without_pairs():
    with pytest.raises(ValueError):
        pilot().triplet_loss(torch.eye(3), torch.tensor([1, 2, 3]))


def test_match_qualified_identity_keys_do_not_merge_different_players():
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    import sys

    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location(
        "multimatch_reid_pilot", scripts / "run_player_reid_multimatch_pilot.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.identity_keys("117092", [1]) != module.identity_keys("118576", [1])
