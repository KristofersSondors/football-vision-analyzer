from pathlib import Path

import numpy as np
import pytest

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.boxmot_reid import LearnedReIDTracker

ROOT = Path(__file__).resolve().parents[2]
DEPENDENCIES = ROOT / "outputs/dependencies"
WEIGHTS = ROOT / "models/pretrained/reid/osnet_x0_25_msmt17.pt"
pytestmark = pytest.mark.skipif(
    not (DEPENDENCIES / "BoxMOT").is_dir() or not WEIGHTS.is_file(),
    reason="Optional local research dependency/weights not staged",
)


def person(frame, x=10, suffix="p", **changes):
    return Detection(
        f"{frame}-{suffix}",
        frame,
        frame / 25,
        "player",
        0.823456789,
        BoundingBox(x + 0.123456, 10, x + 15.123456, 50),
        **changes,
    )


def tracker(mode=None):
    return LearnedReIDTracker(dependency_root=DEPENDENCIES, weights=WEIGHTS, memory_mode=mode)


def test_causal_memory_warmup_preserves_ema_before_three_clean_samples():
    ema, memory = tracker(), tracker("topk")
    feature = np.array([[1, 0, 0]], np.float32)
    for frame in range(27):
        source = [person(frame)]
        a = ema.update(source, frame=None, timestamp_seconds=frame / 25, embeddings=feature)
        b = memory.update(source, frame=None, timestamp_seconds=frame / 25, embeddings=feature)
        assert a == b
        assert b[0].bbox == source[0].bbox and b[0].confidence == source[0].confidence
    assert memory._tracker.memory_cost_rows == 0
    memory.update([person(27)], frame=None, timestamp_seconds=27 / 25, embeddings=feature)
    assert memory._tracker.memory_cost_rows == 1


def test_memory_does_not_override_far_geometry_or_survive_a_scene_reset():
    memory = tracker("topk")
    for frame in range(40):
        features = (
            np.eye(2, dtype=np.float32) if frame < 30 else np.eye(2, dtype=np.float32)[::-1].copy()
        )
        rows = memory.update(
            [person(frame), person(frame, x=150, suffix="q")],
            frame=None,
            timestamp_seconds=frame / 25,
            embeddings=features,
        )
        current = {d.detection_id.split("-")[-1]: d.track_id for d in rows}
        if frame == 25:
            before = current
        if frame > 30:
            assert current == before
    assert memory._tracker.memory_cost_rows > 0
    memory.reset()
    assert memory._memory.sample_count(before["p"]) == 0
    after = memory.update(
        [person(40)],
        frame=None,
        timestamp_seconds=40 / 25,
        embeddings=np.array([[1, 0]], np.float32),
    )
    assert after[0].track_id > max(before.values())


def test_supplied_vectors_remain_aligned_after_rejecting_a_sideline_person():
    memory = tracker("centroid")
    source = [
        person(0, participant_status="off_field", field_filter_accepted=False),
        person(0, x=80, suffix="q"),
    ]
    output = memory.update(
        source, frame=None, timestamp_seconds=0, embeddings=np.eye(2, dtype=np.float32)
    )
    assert len(output) == 1 and output[0].detection_id == source[1].detection_id
    with pytest.raises(ValueError, match="embedding"):
        memory.update([person(1)], frame=None, timestamp_seconds=0.04, embeddings=np.zeros((1, 2)))


def test_memory_cost_never_revives_a_forbidden_base_edge():
    from types import SimpleNamespace

    from football_vision.tracking.appearance_memory import AppearanceMemory
    from football_vision.tracking.boxmot_memory import memory_botsort_class

    # Stage optional dependencies through the ordinary adapter; no model inference.
    tracker("topk")
    memory = AppearanceMemory()
    for timestamp in [0, 1, 2]:
        memory.add(3, [1, 0], timestamp_seconds=timestamp, clean=True)

    class Base:
        config = SimpleNamespace(fuse_iou=False, motion_fusion="off")
        _mask_guidance = None
        fuse_first_associate = False
        proximity_thresh = 0.5
        appearance_thresh = 0.25
        match_thresh = 0.8

        def _first_association_cost(self, tracks, detections):
            return np.array([[np.inf, 0.3]])

        def association_distance(self, tracks, detections):
            return np.zeros((1, 2))

        def _condition_association(self, costs, tracks, detections, *, threshold):
            return costs

    candidate = memory_botsort_class(Base, memory, "topk")()
    costs = candidate._first_association_cost(
        [SimpleNamespace(id=3)], [SimpleNamespace(curr_feat=np.array([1, 0]))] * 2
    )
    assert np.isinf(costs[0, 0])
    assert costs[0, 1] == 0
    assert candidate.memory_cost_rows == 1
