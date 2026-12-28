import json
from pathlib import Path

import pytest

from football_vision.common.config import BallTrackingConfig, load_config


def test_foot_zone_reacquisition_can_remain_stricter_than_startup() -> None:
    config = BallTrackingConfig(
        minimum_confidence=0.5,
        high_confidence_start=0.6,
        foot_zone_reacquisition_minimum_confidence=0.74,
    )
    assert config.foot_zone_reacquisition_minimum_confidence == 0.74
    with pytest.raises(ValueError, match="between minimum_confidence and 1"):
        BallTrackingConfig(
            minimum_confidence=0.5,
            high_confidence_start=0.6,
            foot_zone_reacquisition_minimum_confidence=1.01,
        )


def test_load_config_converts_json_class_ids(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"detector": {"backend": "demo", "class_map": {"0": "player"}}}),
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.detector.class_map == {0: "player"}


def test_load_config_converts_class_specific_threshold_ids(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "detector": {
                    "class_map": {"1": "player", "37": "ball"},
                    "class_thresholds": {"1": 0.2, "37": 0.15},
                }
            }
        ),
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.detector.class_thresholds == {1: 0.2, 37: 0.15}


def test_class_specific_threshold_requires_a_mapped_class(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"detector": {"class_thresholds": {"37": 0.15}}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unmapped class id 37"):
        load_config(path)


def test_load_config_converts_and_validates_tiled_class_ids(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "detector": {
                    "class_map": {"1": "player", "37": "ball"},
                    "tiled_class_ids": ["37"],
                    "tile_rows": 2,
                    "tile_columns": 2,
                    "tile_overlap_ratio": 0.2,
                }
            }
        ),
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.detector.tiled_class_ids == [37]


def test_tiled_class_requires_a_mapping(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"detector": {"tiled_class_ids": [37]}}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="unmapped class id 37"):
        load_config(path)


@pytest.mark.parametrize("overlap", [-0.01, 1.0])
def test_tile_overlap_must_be_less_than_one(tmp_path, overlap) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"detector": {"tile_overlap_ratio": overlap}}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="tile_overlap_ratio"):
        load_config(path)


def test_load_config_rejects_unknown_top_level_fields(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"surprise": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown configuration fields"):
        load_config(path)


def test_load_config_supports_separate_trained_ball_detector(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "ball_detector": {
                    "checkpoint_path": "models/ball.pth",
                    "expected_class_names": ["ball"],
                    "inference_resolution": 896,
                    "class_map": {"0": "ball"},
                    "class_thresholds": {"0": 0.15},
                    "tiled_class_ids": ["0"],
                }
            }
        ),
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.ball_detector is not None
    assert config.ball_detector.class_map == {0: "ball"}
    assert config.ball_detector.tiled_class_ids == [0]
    assert config.ball_detector.expected_class_names == ["ball"]


def test_highview_trained_ball_smoke_config_uses_independent_detectors() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    config = load_config(repository_root / "configs/highview-trained-ball-smoke.json")

    assert config.detector.class_map == {1: "player"}
    assert config.detector.checkpoint_path is None
    assert config.detector.tiled_class_ids == []

    assert config.ball_detector is not None
    assert config.ball_detector.checkpoint_path == (
        "models/checkpoints/rfdetr-small-football-ball-v1-dev-896/"
        "checkpoint_best_total.pth"
    )
    assert config.ball_detector.expected_class_names == ["ball"]
    assert config.ball_detector.inference_resolution == 896
    assert config.ball_detector.class_map == {0: "ball"}
    assert config.ball_detector.class_thresholds == {0: 0.7}
    assert config.ball_detector.tiled_class_ids == []
    assert config.ball_tracking.minimum_confidence == 0.7

    assert config.processing.max_frames == 250
    assert config.classification.light_team_label == "Tottenham"
    assert config.classification.green_team_label == "Watford"
    assert config.field_filter.strategy == "hybrid"
    assert config.role_classification.enabled is True


@pytest.mark.parametrize(
    "relative_path,expected_max_frames",
    [
        ("configs/chelsea-trained-ball-v2-validation.json", 700),
    ],
)
def test_v2_trained_ball_configs_use_selected_operating_point(
    relative_path, expected_max_frames
) -> None:
    repository_root = Path(__file__).resolve().parents[2]
    config = load_config(repository_root / relative_path)

    assert config.detector.class_map == {1: "player"}
    assert config.ball_detector is not None
    assert config.ball_detector.checkpoint_path == (
        "models/checkpoints/rfdetr-small-football-ball-v2-dev-896/"
        "checkpoint_final_epoch_9.pth"
    )
    assert config.ball_detector.expected_class_names == ["ball"]
    assert config.ball_detector.inference_resolution == 896
    assert config.ball_detector.class_map == {0: "ball"}
    assert config.ball_detector.class_thresholds == {0: 0.64}
    assert config.ball_detector.nms_iou_threshold == 0.3
    assert config.ball_tracking.minimum_confidence == 0.64
    assert config.ball_tracking.high_confidence_start == 0.64
    assert config.ball_tracking.nms_iou_threshold == 0.3
    assert config.processing.max_frames == expected_max_frames


@pytest.mark.parametrize(
    "relative_path,detector_floor,tracker_start,foot_zone_threshold",
    [
        ("configs/chelsea-trained-ball-v3-validation.json", 0.74, 0.74, 0.74),
        (
            "configs/chelsea-trained-ball-v3-temporal-ablation.json",
            0.68,
            0.771,
            0.771,
        ),
    ],
)
def test_v3_trained_ball_configs_use_final_epoch_checkpoint(
    relative_path, detector_floor, tracker_start, foot_zone_threshold
) -> None:
    repository_root = Path(__file__).resolve().parents[2]
    config = load_config(repository_root / relative_path)

    assert config.detector.class_map == {1: "player"}
    assert config.ball_detector is not None
    assert config.ball_detector.checkpoint_path == (
        "models/checkpoints/rfdetr-small-football-ball-v3-dev-896/"
        "checkpoint_final_epoch_9.pth"
    )
    assert config.ball_detector.expected_class_names == ["ball"]
    assert config.ball_detector.inference_resolution == 896
    assert config.ball_detector.class_map == {0: "ball"}
    assert config.ball_detector.class_thresholds == {0: detector_floor}
    assert config.ball_detector.nms_iou_threshold == 0.3
    assert config.ball_tracking.minimum_confidence == detector_floor
    assert config.ball_tracking.high_confidence_start == tracker_start
    assert (
        config.ball_tracking.foot_zone_reacquisition_minimum_confidence
        == foot_zone_threshold
    )
    assert config.ball_tracking.nms_iou_threshold == 0.3
    assert config.processing.max_frames == 700


def test_france_usa_prelabel_config_uses_high_recall_tiled_detector() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    config = load_config(
        repository_root
        / "configs/annotation/ball-v3-train-france-usa-prelabel.json"
    )

    assert config.ball_detector is not None
    assert config.ball_detector.checkpoint_path == (
        "models/checkpoints/rfdetr-small-football-ball-v2-dev-896/"
        "checkpoint_final_epoch_9.pth"
    )
    assert config.ball_detector.expected_class_names == ["ball"]
    assert config.ball_detector.inference_resolution == 896
    assert config.ball_detector.class_map == {0: "ball"}
    assert config.ball_detector.class_thresholds == {0: 0.1}
    assert config.ball_detector.nms_iou_threshold == 0.3
    assert config.ball_detector.tiled_class_ids == [0]
    assert config.ball_detector.tile_rows == 2
    assert config.ball_detector.tile_columns == 2
    assert config.ball_detector.tile_overlap_ratio == 0.2


def test_custom_checkpoint_requires_expected_classes(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"detector": {"checkpoint_path": "models/unknown.pth"}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="expected_class_names"):
        load_config(path)


def test_generic_trained_ball_example_uses_current_pinned_incumbent() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    config = load_config(repository_root / "configs/trained-ball-detector.example.json")
    assert config.ball_detector is not None
    assert config.ball_detector.checkpoint_path == (
        "models/checkpoints/rfdetr-small-football-ball-v3-dev-896/"
        "checkpoint_final_epoch_9.pth"
    )
    assert config.ball_detector.inference_resolution == 896
    assert config.ball_detector.class_thresholds == {0: 0.74}
    assert config.ball_tracking.minimum_confidence == 0.74
    assert config.ball_tracking.high_confidence_start == 0.74
    assert config.processing.max_frames == 250


def test_default_config_maps_rfdetr_person_class() -> None:
    assert load_config(None).detector.class_map == {1: "player"}


@pytest.mark.parametrize("payload", [
    [], {"tracking": {"enabled": "false"}}, {"processing": {"every_n_frames": 1.5}},
    {"processing": {"max_frames": True}}, {"field_filter": {"prepass_fps": float("nan")}},
    {"tracking": {"typo": 1}}, {"render": None}, {"output_root": None},
    {"detector": {"class_map": {"1": 42}}},
    {"detector": {"class_map": []}},
    {"detector": {"class_thresholds": None}},
    {"detector": {"class_map": {"1": "player", "01": "ball"}}},
    {"detector": {"tiled_class_ids": [True]}},
    {"detector": {"tiled_class_ids": [1.5]}},
    {"detector": {"tiled_class_ids": "1"}},
])
def test_malformed_config_fails_with_actionable_error(tmp_path, payload):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)
