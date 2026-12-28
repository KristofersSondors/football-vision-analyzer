from dataclasses import replace

import numpy as np
import pytest

from football_vision.common.config import TrackingConfig
from football_vision.tracking.bytetrack import ByteTrackAdapter
from football_vision.tracking.bytetrack_contrastive import (
    ContrastiveByteTrack,
    ContrastiveGateConfig,
    constrain_weak_geometry,
)
from tests.unit.test_player_lookahead import crossing


@pytest.mark.parametrize("mode", ["rank", "veto"])
def test_only_weak_feasible_competing_edges_can_be_penalized(mode):
    geometry = np.asarray([[0.2, 0.8, 0.02], [0.3, 0.2, 0.04]])
    visual = np.asarray([[0.9, 0.2, 0.9], [0.3, 0.9, 0.2]])
    result = constrain_weak_geometry(
        geometry, visual, minimum_iou=0.08, config=ContrastiveGateConfig(mode=mode)
    )
    assert result[1, 0] < geometry[1, 0]
    assert result[0, 0] == geometry[0, 0]
    assert np.array_equal(result[:, 1:], geometry[:, 1:])
    assert (result <= geometry).all()


@pytest.mark.parametrize(
    "visual",
    [np.asarray([[0.8], [0.79]]), np.asarray([[np.nan], [0.9]]), np.asarray([[0.4], [0.2]])],
)
def test_ambiguous_absent_or_weak_appearance_preserves_geometry(visual):
    geometry = np.asarray([[0.2], [0.3]])
    assert np.array_equal(
        constrain_weak_geometry(geometry, visual, minimum_iou=0.08, config=ContrastiveGateConfig()),
        geometry,
    )


def test_off_gate_exactly_reproduces_bytetrack_and_source_precision():
    config = TrackingConfig()
    normal = ByteTrackAdapter(config, frame_rate=25)
    candidate = ContrastiveByteTrack(
        config, frame_rate=25, image_size=(640, 480), gate=ContrastiveGateConfig(mode="off")
    )
    rows = crossing(count=100, swap=False)
    for frame in range(100):
        batch = [replace(d, track_id=None) for d in rows if d.frame_index == frame]
        result = candidate.update(
            batch, timestamp_seconds=frame / 25, embeddings=np.ones((len(batch), 4))
        )
        assert result == normal.update(batch, timestamp_seconds=frame / 25)
        originals = {d.detection_id: d for d in batch}
        assert all(replace(d, track_id=None) == originals[d.detection_id] for d in result)
    candidate.reset()
    assert not candidate._bank and not candidate._current


def test_descriptor_alignment_and_time_validation():
    candidate = ContrastiveByteTrack(TrackingConfig(), frame_rate=25, image_size=(640, 480))
    batch = crossing(count=1, swap=False)
    for bad in [np.ones((1, 4)), np.zeros((2, 4)), np.full((2, 4), np.nan)]:
        with pytest.raises(ValueError, match="descriptor"):
            candidate.update(batch, timestamp_seconds=0, embeddings=bad)
    candidate.update(batch, timestamp_seconds=0, embeddings=np.ones((2, 4)))
    with pytest.raises(ValueError, match="timestamps"):
        candidate.update(batch, timestamp_seconds=0, embeddings=np.ones((2, 4)))


@pytest.mark.parametrize(
    "settings",
    [{"mode": "guess"}, {"rank_weight": 2}, {"minimum_support": 9}, {"history_seconds": -1}],
)
def test_invalid_gate_configuration_fails(settings):
    with pytest.raises(ValueError):
        ContrastiveGateConfig(**settings)
