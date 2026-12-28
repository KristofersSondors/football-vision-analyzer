from dataclasses import replace

import numpy as np
import pytest

from football_vision.tracking.learned_reacquisition import recover_player_fragments
from football_vision.tracking.tracklet_linking import TrackletLinkConfig
from tests.unit.test_tracklet_linking import track


def features(rows, values=(1.0, 0.0)):
    return {d.detection_id: np.asarray(values) for d in rows}


def test_supported_short_gap_can_reuse_identity_without_filling_missing_frames():
    rows = track(1, 0, 12) + track(2, 20, 32)
    result, audit = recover_player_fragments(
        rows,
        TrackletLinkConfig(maximum_gap_seconds=1),
        reference_features=features(rows),
        query_features=features(rows),
    )
    assert len(result) == len(rows) and {r.track_id for r in result} == {1}
    assert audit["accepted_links"]
    assert not {r.frame_index for r in result} & set(range(12, 20))
    for before, after in zip(rows, result, strict=True):
        assert replace(after, track_id=before.track_id, raw_track_id=before.raw_track_id) == before


def test_missing_or_conflicting_neural_evidence_cannot_auto_pass():
    first, second = track(1, 0, 12), track(2, 20, 32)
    rows = first + second
    for reference, query in [({}, {}), (features(first), features(second, (0, 1)))]:
        output, audit = recover_player_fragments(
            rows,
            TrackletLinkConfig(maximum_gap_seconds=1),
            reference_features=reference,
            query_features=query,
        )
        assert output == rows and not audit["accepted_links"]


def test_coexisting_identities_cannot_be_merged_even_with_identical_features():
    rows = track(1, 0, 12) + track(2, 20, 32) + track(1, 28, 36)
    output, audit = recover_player_fragments(
        rows,
        TrackletLinkConfig(maximum_gap_seconds=1),
        reference_features=features(rows),
        query_features=features(rows),
    )
    assert output == rows and not audit["accepted_links"]


def test_unknown_feature_source_and_nonfinite_threshold_are_rejected():
    rows = track(1, 0, 12)
    with pytest.raises(ValueError):
        recover_player_fragments(
            rows,
            TrackletLinkConfig(),
            reference_features={"invented": np.ones(2)},
            query_features={},
        )
    with pytest.raises(ValueError):
        recover_player_fragments(
            rows,
            TrackletLinkConfig(),
            reference_features={},
            query_features={},
            minimum_similarity=np.nan,
        )
