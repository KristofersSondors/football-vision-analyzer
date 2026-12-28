from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from football_vision.common.config import DetectorConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.training.dataset import (
    annotation_frame_indices,
    annotation_frame_selections,
    prelabel_annotation_batch,
    prepare_annotation_batch,
    validate_coco_file,
    validate_split_registry,
)


class _ProposalDetector:
    name = "test-proposal-detector"

    def detect(self, frame, *, frame_index, timestamp_seconds):
        return [
            Detection(
                detection_id="proposal",
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                label="person_proposal",
                confidence=0.8,
                bbox=BoundingBox(1, 2, 11, 22),
            )
        ]


def test_annotation_frame_indices_are_time_based() -> None:
    assert annotation_frame_indices(
        frame_count=101, fps=10.0, interval_seconds=2.0, maximum_images=3
    ) == [0, 20, 40]


def test_france_usa_sampling_plan_selects_five_unique_dense_sequences() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    plan = json.loads(
        (
            repository_root
            / "configs/annotation/ball-v3-train-france-usa.json"
        ).read_text(encoding="utf-8")
    )

    selections = annotation_frame_selections(
        frame_count=418_204,
        fps=60.0,
        sampling_plan=plan,
    )

    assert len(selections) == 400
    assert len({item["frame_index"] for item in selections}) == 400
    assert selections[0]["frame_index"] == 54_000
    assert selections[-1]["frame_index"] == 360_948
    assert {
        selection["sampling_selections"][0]["id"]
        for selection in selections
    } == {
        "wide-build-up",
        "attacking-third-pan",
        "tackle-occlusion-reframe",
        "goalmouth-cross-clearance",
        "stationary-free-kick-flight",
    }


def test_sampling_plan_deduplicates_orders_and_preserves_selection_reasons(
    sample_video, tmp_path
) -> None:
    source_sha256 = hashlib.sha256(sample_video.read_bytes()).hexdigest()
    plan_path = tmp_path / "sampling-plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "source_match_id": "training-match-02",
                "source_sha256": source_sha256,
                "parent_source_video": "data/local/training-match-02-full.mp4",
                "parent_source_sha256": "f" * 64,
                "segments": [
                    {
                        "id": "blur-burst",
                        "start_seconds": 0.2,
                        "end_seconds": 0.8,
                        "interval_seconds": 0.2,
                        "reason": "motion_blur",
                    },
                    {
                        "id": "overlap-burst",
                        "start_seconds": 0.4,
                        "end_seconds": 1.0,
                        "interval_seconds": 0.2,
                        "reason": "partial_or_occluded",
                    },
                ],
                "timestamps": [
                    {
                        "id": "hard-negative-001",
                        "timestamp_seconds": 0.6,
                        "reason": "hard_negative",
                    },
                    {
                        "id": "stationary-001",
                        "timestamp_seconds": 0.9,
                        "reason": "stationary",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    batch = prepare_annotation_batch(
        sample_video,
        tmp_path / "targeted-ball-batch",
        task="ball",
        sampling_plan=plan_path,
    )
    annotations = json.loads((batch / "annotations.coco.json").read_text(encoding="utf-8"))
    manifest = json.loads((batch / "batch-manifest.json").read_text(encoding="utf-8"))

    assert [item["source_frame_index"] for item in annotations["images"]] == [2, 4, 6, 8, 9]
    overlap = annotations["images"][2]
    assert overlap["sampling_selection_ids"] == [
        "blur-burst",
        "overlap-burst",
        "hard-negative-001",
    ]
    assert overlap["sampling_reasons"] == [
        "motion_blur",
        "partial_or_occluded",
        "hard_negative",
    ]
    assert [item["type"] for item in overlap["sampling_selections"]] == [
        "segment",
        "segment",
        "timestamp",
    ]
    assert annotations["info"]["source_match_id"] == "training-match-02"
    assert annotations["info"]["parent_source_sha256"] == "f" * 64
    assert manifest["sampling_mode"] == "plan"
    assert manifest["sampling_segment_count"] == 2
    assert manifest["explicit_timestamp_count"] == 2
    assert manifest["sampling_plan_sha256"] == hashlib.sha256(
        plan_path.read_bytes()
    ).hexdigest()


def test_sampling_plan_rejects_duplicate_ids_and_out_of_video_timestamps() -> None:
    base_plan = {
        "schema_version": "1.0",
        "source_match_id": "training-match-02",
        "segments": [
            {
                "id": "same-id",
                "start_seconds": 0.0,
                "end_seconds": 0.5,
                "interval_seconds": 0.2,
                "reason": "motion_blur",
            }
        ],
        "timestamps": [
            {
                "id": "same-id",
                "timestamp_seconds": 0.8,
                "reason": "hard_negative",
            }
        ],
    }
    with pytest.raises(ValueError, match="duplicated"):
        annotation_frame_selections(frame_count=10, fps=10.0, sampling_plan=base_plan)

    base_plan["timestamps"][0]["id"] = "outside"
    base_plan["timestamps"][0]["timestamp_seconds"] = 1.0
    with pytest.raises(ValueError, match="outside"):
        annotation_frame_selections(frame_count=10, fps=10.0, sampling_plan=base_plan)


def test_sampling_plan_rejects_a_stale_source_hash(sample_video, tmp_path) -> None:
    plan_path = tmp_path / "stale-plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "source_match_id": "training-match-02",
                "source_sha256": "0" * 64,
                "segments": [],
                "timestamps": [
                    {
                        "id": "negative-001",
                        "timestamp_seconds": 0.1,
                        "reason": "hard_negative",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match"):
        prepare_annotation_batch(
            sample_video,
            tmp_path / "stale-target",
            task="ball",
            sampling_plan=plan_path,
        )


def test_prepared_batch_has_only_three_role_classes(sample_video, tmp_path) -> None:
    batch = prepare_annotation_batch(
        sample_video, tmp_path / "pilot", interval_seconds=0.4, maximum_images=3
    )
    annotations = json.loads((batch / "annotations.coco.json").read_text(encoding="utf-8"))
    manifest = json.loads((batch / "batch-manifest.json").read_text(encoding="utf-8"))

    assert len(annotations["images"]) == 3
    assert [item["name"] for item in annotations["categories"]] == [
        "outfield_player",
        "goalkeeper",
        "referee",
    ]
    assert manifest["status"] == "unreviewed"
    assert "staff" in manifest["excluded_from_classes"]
    assert len(list((batch / "images").glob("*.jpg"))) == 3
    with pytest.raises(ValueError, match="not marked reviewed"):
        validate_coco_file(batch / "annotations.coco.json")

    summary = prelabel_annotation_batch(batch, detector=_ProposalDetector())
    updated = json.loads((batch / "annotations.coco.json").read_text(encoding="utf-8"))
    assert summary == {"images": 3, "proposals": 3}
    assert {item["category_id"] for item in updated["annotations"]} == {1}
    assert updated["info"]["annotation_status"] == "unreviewed"
    assert all(
        item["proposal_status"] == "unreviewed_generic_person"
        for item in updated["annotations"]
    )


def test_ball_batch_is_separate_dense_one_class_dataset(sample_video, tmp_path) -> None:
    batch = prepare_annotation_batch(
        sample_video,
        tmp_path / "ball-pilot",
        interval_seconds=0.1,
        maximum_images=4,
        task="ball",
    )
    annotations = json.loads((batch / "annotations.coco.json").read_text(encoding="utf-8"))
    manifest = json.loads((batch / "batch-manifest.json").read_text(encoding="utf-8"))

    assert len(annotations["images"]) == 4
    assert annotations["categories"] == [
        {"id": 1, "name": "ball", "supercategory": "football_object"}
    ]
    assert annotations["info"]["annotation_task"] == "ball"
    assert {item["ball_visibility"] for item in annotations["images"]} == {"unreviewed"}
    assert manifest["annotation_task"] == "ball"
    assert "boot" in manifest["excluded_from_classes"]
    with pytest.raises(ValueError, match="Annotation task"):
        validate_coco_file(batch / "annotations.coco.json", task="roles")

    summary = prelabel_annotation_batch(batch, detector=_ProposalDetector())
    updated = json.loads((batch / "annotations.coco.json").read_text(encoding="utf-8"))
    assert summary == {"images": 4, "proposals": 4}
    assert all(
        item["proposal_status"] == "unreviewed_generic_ball"
        for item in updated["annotations"]
    )


def test_reviewed_ball_data_rejects_proposals_and_multiple_balls(sample_video, tmp_path) -> None:
    batch = prepare_annotation_batch(
        sample_video, tmp_path / "ball-qc", interval_seconds=0.2, maximum_images=2, task="ball"
    )
    annotation_path = batch / "annotations.coco.json"
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    data["info"]["annotation_status"] = "reviewed"
    box = {
        "id": 1,
        "image_id": 1,
        "category_id": 1,
        "bbox": [10, 10, 8, 8],
        "area": 64,
        "iscrowd": 0,
        "proposal_status": "unreviewed_generic_ball",
    }
    data["annotations"] = [box]
    annotation_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="unreviewed model proposal"):
        validate_coco_file(annotation_path, task="ball")

    data["annotations"] = [
        {key: value for key, value in box.items() if key != "proposal_status"},
        {
            "id": 2,
            "image_id": 1,
            "category_id": 1,
            "bbox": [30, 10, 8, 8],
            "area": 64,
            "iscrowd": 0,
        },
    ]
    annotation_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="more than one"):
        validate_coco_file(annotation_path, task="ball")


def test_ball_prelabels_are_capped_and_only_unreviewed_drafts_can_be_replaced(
    sample_video, tmp_path
) -> None:
    batch = prepare_annotation_batch(
        sample_video, tmp_path / "ball-cap", interval_seconds=0.2, maximum_images=1, task="ball"
    )

    class ManyProposalDetector:
        name = "many-proposals"

        def detect(self, frame, *, frame_index, timestamp_seconds):
            return [
                Detection(
                    detection_id=f"proposal-{index}",
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    label="ball_proposal",
                    confidence=0.9 - index * 0.1,
                    bbox=BoundingBox(10 + index * 15, 10, 18 + index * 15, 18),
                    role="ball",
                )
                for index in range(5)
            ]

    first = prelabel_annotation_batch(
        batch, detector=ManyProposalDetector(), maximum_proposals_per_image=3
    )
    assert first == {"images": 1, "proposals": 3}
    with pytest.raises(ValueError, match="refusing to replace"):
        prelabel_annotation_batch(batch, detector=ManyProposalDetector())

    second = prelabel_annotation_batch(
        batch,
        detector=ManyProposalDetector(),
        maximum_proposals_per_image=2,
        replace_unreviewed=True,
    )
    assert second == {"images": 1, "proposals": 2}


def test_ball_prelabels_can_use_a_trained_class_zero_checkpoint(
    sample_video, tmp_path, monkeypatch
) -> None:
    batch = prepare_annotation_batch(
        sample_video,
        tmp_path / "trained-prelabels",
        interval_seconds=0.2,
        maximum_images=1,
        task="ball",
    )
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"trained-ball-checkpoint")
    captured: dict[str, DetectorConfig] = {}

    class FakeRFDETRDetector(_ProposalDetector):
        name = "trained-ball-test-detector"

        def __init__(self, config: DetectorConfig) -> None:
            captured["config"] = config

    import football_vision.detection.rfdetr as rfdetr_module

    monkeypatch.setattr(rfdetr_module, "RFDETRDetector", FakeRFDETRDetector)
    summary = prelabel_annotation_batch(
        batch,
        detector_config=DetectorConfig(
            backend="rfdetr",
            model_size="small",
            checkpoint_path=str(checkpoint),
            expected_class_names=["ball"],
            inference_resolution=896,
            threshold=0.7,
            class_map={0: "ball"},
            class_thresholds={0: 0.7},
        ),
        threshold=0.2,
        maximum_proposals_per_image=5,
    )
    annotations = json.loads((batch / "annotations.coco.json").read_text(encoding="utf-8"))
    manifest = json.loads((batch / "batch-manifest.json").read_text(encoding="utf-8"))
    expected_checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    assert summary == {"images": 1, "proposals": 1}
    assert annotations["annotations"][0]["proposal_status"] == "unreviewed_trained_ball"
    assert captured["config"].class_map == {0: "ball_proposal"}
    assert captured["config"].class_thresholds == {0: 0.2}
    assert captured["config"].threshold == 0.2
    assert captured["config"].inference_resolution == 896
    assert annotations["info"]["prelabel_detector"]["source_class_id"] == 0
    assert (
        annotations["info"]["prelabel_detector"]["proposal_status"]
        == "unreviewed_trained_ball"
    )
    assert (
        annotations["info"]["prelabel_detector"]["checkpoint_sha256"]
        == expected_checkpoint_sha256
    )
    assert manifest["prelabel_detector"]["checkpoint_sha256"] == expected_checkpoint_sha256


def test_split_registry_rejects_same_match_in_multiple_splits(tmp_path) -> None:
    registry = tmp_path / "splits.json"
    registry.write_text(
        json.dumps(
            {
                "annotation_task": "ball",
                "splits": {
                    "train": {"source_sha256": "a" * 64},
                    "valid": {"source_sha256": "b" * 64},
                    "test": {"source_sha256": "a" * 64},
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Dataset leakage"):
        validate_split_registry(registry, expected_task="ball")
