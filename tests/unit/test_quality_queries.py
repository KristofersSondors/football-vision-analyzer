from dataclasses import replace

import numpy as np
import pytest

from football_vision.common.config import TrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.bytetrack import ByteTrackAdapter
from football_vision.tracking.bytetrack_contrastive import ContrastiveGateConfig
from football_vision.tracking.quality_queries import QualityQueryByteTrack
from tests.unit.test_player_lookahead import crossing


def test_off_quality_gate_reproduces_causal_tracking_exactly():
    baseline = ByteTrackAdapter(TrackingConfig(), frame_rate=25)
    candidate = QualityQueryByteTrack(
        TrackingConfig(),
        frame_rate=25,
        image_size=(640, 480),
        gate=ContrastiveGateConfig(mode="off"),
    )
    rows = crossing(count=40, swap=False)
    for frame in range(40):
        batch = [replace(d, track_id=None) for d in rows if d.frame_index == frame]
        assert candidate.update(
            batch, timestamp_seconds=frame / 25, embeddings=np.ones((len(batch), 8))
        ) == baseline.update(batch, timestamp_seconds=frame / 25)
    candidate.reset()
    assert not candidate._quality_queries and not candidate._bank


def test_tiny_query_does_not_become_a_clean_reference_view():
    candidate = QualityQueryByteTrack(TrackingConfig(), frame_rate=25, image_size=(640, 480))
    for frame in range(10):
        d = Detection(str(frame), frame, frame / 25, "player", 0.9, BoundingBox(20, 20, 30, 44))
        candidate.update([d], timestamp_seconds=frame / 25, embeddings=np.ones((1, 8)))
    assert candidate.quality_query_rows == 10
    assert not candidate._bank


@pytest.mark.parametrize("field", ["role", "field_filter_accepted", "participant_status"])
def test_staff_and_rejected_sources_cannot_become_queries(field):
    values = {"role": "staff", "field_filter_accepted": False, "participant_status": "off_field"}
    candidate = QualityQueryByteTrack(TrackingConfig(), frame_rate=25, image_size=(640, 480))
    d = Detection("a", 0, 0, "player", 0.9, BoundingBox(20, 20, 30, 44))
    candidate.update(
        [replace(d, **{field: values[field]})], timestamp_seconds=0, embeddings=np.ones((1, 8))
    )
    assert not candidate._quality_queries and not candidate._bank
