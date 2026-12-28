from dataclasses import replace

import numpy as np
import pytest

from football_vision.common.config import TrackingConfig
from football_vision.tracking.bytetrack import ByteTrackAdapter
from football_vision.tracking.bytetrack_contrastive import ContrastiveGateConfig
from football_vision.tracking.bytetrack_spatial import SpatialByteTrack
from tests.unit.test_player_lookahead import crossing


def vectors(count):
    return np.ones((count, 2560)) / np.sqrt(2560)


def test_off_gate_preserves_exact_outputs_lifecycle_and_measurements():
    baseline = ByteTrackAdapter(TrackingConfig(), frame_rate=25)
    candidate = SpatialByteTrack(
        TrackingConfig(),
        frame_rate=25,
        image_size=(640, 480),
        gate=ContrastiveGateConfig(mode="off"),
    )
    rows = crossing(count=50, swap=False)
    for frame in range(50):
        batch = [replace(d, track_id=None) for d in rows if d.frame_index == frame]
        assert candidate.update(
            batch, timestamp_seconds=frame / 25, embeddings=vectors(len(batch))
        ) == baseline.update(batch, timestamp_seconds=frame / 25)
    candidate.reset()
    assert not candidate._bank and not candidate._current and not candidate._prototypes


@pytest.mark.parametrize(
    "bad", [np.ones((2, 512)), np.zeros((2, 2560)), np.full((2, 2560), np.nan)]
)
def test_misaligned_zero_and_nonfinite_features_fail_closed(bad):
    candidate = SpatialByteTrack(TrackingConfig(), frame_rate=25, image_size=(640, 480))
    with pytest.raises(ValueError):
        candidate.update(crossing(count=1, swap=False), timestamp_seconds=0, embeddings=bad)


def test_timestamps_and_source_alignment_are_checked():
    candidate = SpatialByteTrack(TrackingConfig(), frame_rate=25, image_size=(640, 480))
    batch = crossing(count=1, swap=False)
    candidate.update(batch, timestamp_seconds=0, embeddings=vectors(2))
    with pytest.raises(ValueError, match="timestamps"):
        candidate.update(batch, timestamp_seconds=0, embeddings=vectors(2))
    with pytest.raises(ValueError, match="frame/time"):
        candidate.update(batch, timestamp_seconds=1, embeddings=vectors(2))


def test_empty_frame_does_not_create_a_spatial_track():
    candidate = SpatialByteTrack(TrackingConfig(), frame_rate=25, image_size=(640, 480))
    assert candidate.update([], timestamp_seconds=0, embeddings=np.empty((0, 2560))) == []
