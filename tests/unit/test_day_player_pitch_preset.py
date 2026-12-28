from pathlib import Path

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.common.schemas import BoundingBox, Detection

ROOT = Path(__file__).resolve().parents[2]


def test_day_preset_keeps_normal_tracker_and_ball_disabled():
    day = load_config(ROOT / "configs/player-high-detail-day-118575.json")
    night = load_config(ROOT / "configs/player-high-detail-night.json")
    assert day.tracking == night.tracking
    assert day.detector == night.detector
    assert day.tracking.backend == "bytetrack"
    assert not day.ball_tracking.enabled
    assert not day.classification.enabled
    assert day.field_filter.normalized_polygon != night.field_filter.normalized_polygon
    assert day.field_filter.include_uncertain
    assert day.field_filter.boundary_margin_pixels == 12


def test_day_pitch_uses_feet_and_keeps_uncertain_boundary_players():
    config = load_config(ROOT / "configs/player-high-detail-day-118575.json")
    field = PitchRegionFilter(config.field_filter, width=4096, height=1080)
    sources = [
        Detection("head-above-field", 0, 0, "player", 0.9, BoundingBox(2040, 0, 2056, 1080 * 0.35)),
        Detection(
            "boundary-player",
            0,
            0,
            "player",
            0.9,
            BoundingBox(2040, 1080 * 0.55, 2056, 1080 * 0.662),
        ),
        Detection(
            "sideline-person",
            0,
            0,
            "player",
            0.9,
            BoundingBox(2040, 1080 * 0.77, 2056, 1080 * 0.85),
        ),
    ]
    accepted, rejected = field.partition(sources)
    assert [d.detection_id for d in accepted] == ["head-above-field", "boundary-player"]
    assert accepted[1].participant_status == "uncertain"
    assert rejected[0].detection_id == "sideline-person"
    assert rejected[0].participant_status == "off_field"
    assert [d.bbox for d in accepted] == [d.bbox for d in sources[:2]]
