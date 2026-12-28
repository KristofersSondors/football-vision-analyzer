from dataclasses import replace

import numpy as np
import pytest

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.appearance_memory import AppearanceMemory
from football_vision.tracking.boxmot_memory import clean_person_flags
from football_vision.tracking.boxmot_reid import LearnedReIDTracker


def person(x=10, **changes):
    return replace(Detection("p", 0, 0, "player", 0.8, BoundingBox(x, 10, x + 15, 50)), **changes)


def test_only_clean_accepted_people_can_teach_memory():
    assert clean_person_flags([person()]) == [True]
    assert clean_person_flags([person(), person(12, detection_id="q")]) == [False, False]
    assert clean_person_flags([person(participant_status="off_field")]) == [False]
    assert clean_person_flags([person(field_filter_accepted=False)]) == [False]
    assert clean_person_flags([person(confidence=0.2)]) == [False]
    assert clean_person_flags([person(bbox=BoundingBox(10, 10, 20, 25))]) == [False]
    assert clean_person_flags([person(label="ball")]) == [False]


def test_clean_centroid_and_multiview_modes_share_samples_but_differ_in_cost():
    bank = AppearanceMemory(capacity=8, top_k=1)
    for i, feature in enumerate([[1, 0], [1, 0], [0, 1]]):
        bank.add(9, feature, timestamp_seconds=i, clean=True)
    query = np.array([[0, 1]])
    assert bank.sample_count(9) == 3
    assert bank.similarities(query, mode="topk")[1][0, 0] == 1
    assert bank.similarities(query, mode="centroid")[1][0, 0] < 0.5
    bank.retain(set())
    assert bank.sample_count(9) == 0
    with pytest.raises(ValueError):
        bank.similarities(query, mode="probability")


def test_memory_requires_explicit_mode_and_neural_features_before_loading_dependencies(tmp_path):
    with pytest.raises(ValueError, match="Memory"):
        LearnedReIDTracker(
            dependency_root=tmp_path, weights=tmp_path / "missing.pt", memory_mode="best"
        )
    with pytest.raises(ValueError, match="Memory"):
        LearnedReIDTracker(
            dependency_root=tmp_path,
            weights=tmp_path / "missing.pt",
            with_reid=False,
            memory_mode="topk",
        )
