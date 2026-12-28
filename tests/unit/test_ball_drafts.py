from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from football_vision.training.drafts import (
    BallDraftConfig,
    generate_ball_review_drafts,
)


def _write_batch(
    target: Path,
    *,
    proposal_rows: list[list[tuple[float, list[float]]]],
    timestamps: list[float] | None = None,
    selection_ids: list[str] | None = None,
) -> Path:
    images_dir = target / "images"
    images_dir.mkdir(parents=True)
    timestamps = timestamps or [index * 0.2 for index in range(len(proposal_rows))]
    selection_ids = selection_ids or ["play"] * len(proposal_rows)
    images = []
    annotations = []
    annotation_id = 1
    for index, (time, segment, proposals) in enumerate(
        zip(timestamps, selection_ids, proposal_rows, strict=True), start=1
    ):
        file_name = f"frame-{index:04d}.jpg"
        image = np.full((120, 200, 3), (45, 120, 45), dtype=np.uint8)
        for _, bbox in proposals:
            x, y, width, height = bbox
            cv2.circle(
                image,
                (round(x + width / 2), round(y + height / 2)),
                max(2, round(min(width, height) / 2)),
                (235, 235, 235),
                -1,
            )
        assert cv2.imwrite(str(images_dir / file_name), image)
        images.append(
            {
                "id": index,
                "file_name": file_name,
                "width": 200,
                "height": 120,
                "source_frame_index": index * 6,
                "source_timestamp_seconds": time,
                "ball_visibility": "unreviewed",
                "sampling_selection_ids": [segment],
            }
        )
        for score, bbox in proposals:
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": index,
                    "category_id": 1,
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                    "iscrowd": 0,
                    "score": score,
                    "proposal_status": "unreviewed_trained_ball",
                }
            )
            annotation_id += 1
    source = {
        "info": {
            "annotation_task": "ball",
            "annotation_status": "unreviewed",
            "prelabel_detector": {
                "checkpoint_sha256": "a" * 64,
                "inference_resolution": 896,
            },
        },
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 1, "name": "ball", "supercategory": "football_object"}],
    }
    (target / "annotations.coco.json").write_text(
        json.dumps(source, indent=2) + "\n", encoding="utf-8"
    )
    return target


def test_temporal_drafts_keep_source_immutable_and_bridge_one_supported_miss(
    tmp_path: Path,
) -> None:
    batch = _write_batch(
        tmp_path / "batch",
        proposal_rows=[
            [(0.91, [17, 72, 10, 10])],
            [(0.43, [29, 72, 10, 10]), (0.63, [165, 15, 9, 9])],
            [],
            [(0.46, [53, 72, 10, 10]), (0.58, [18, 18, 9, 9])],
            [(0.92, [65, 72, 10, 10])],
        ],
    )
    annotation_path = batch / "annotations.coco.json"
    source_before = annotation_path.read_bytes()

    summary = generate_ball_review_drafts(
        batch, config=BallDraftConfig(maximum_interpolation_frames=2)
    )

    assert annotation_path.read_bytes() == source_before
    assert not (batch / "review-state.json").exists()
    sidecar = json.loads((batch / "review-drafts.json").read_text(encoding="utf-8"))
    assert sidecar["schema_version"] == "1.0"
    assert sidecar["annotation_task"] == "ball"
    assert sidecar["source_annotations_sha256"] == hashlib.sha256(source_before).hexdigest()
    assert set(sidecar["drafts"]) == {"1", "2", "3", "4", "5"}
    assert sidecar["drafts"]["1"]["source_annotation_id"] == 1
    assert sidecar["drafts"]["2"]["bbox"][0] == 29.0
    assert sidecar["drafts"]["2"]["source_annotation_id"] == 2
    assert sidecar["drafts"]["3"]["source_annotation_id"] is None
    assert sidecar["drafts"]["3"]["bbox"] == [41.0, 72.0, 10.0, 10.0]
    assert "Temporal interpolation" in sidecar["drafts"]["3"]["reason"]
    assert sidecar["drafts"]["4"]["bbox"][0] == 53.0
    assert sidecar["drafts"]["4"]["source_annotation_id"] == 4
    assert summary["interpolated_drafts"] == 1
    assert summary["visible_box_drafts"] == 5


def test_low_confidence_isolated_proposal_is_not_presented_as_visible(
    tmp_path: Path,
) -> None:
    batch = _write_batch(
        tmp_path / "batch",
        proposal_rows=[[], [(0.61, [80, 70, 10, 10])], []],
    )

    generate_ball_review_drafts(batch)

    drafts = json.loads((batch / "review-drafts.json").read_text(encoding="utf-8"))[
        "drafts"
    ]
    assert all(item["bbox"] is None for item in drafts.values())
    assert drafts["2"]["visibility"] == "occluded"
    assert "No trained-model proposal" in drafts["2"]["reason"]


def test_temporal_drafts_do_not_bridge_sampling_segments(tmp_path: Path) -> None:
    batch = _write_batch(
        tmp_path / "batch",
        proposal_rows=[
            [(0.90, [20, 70, 10, 10])],
            [],
            [(0.91, [40, 70, 10, 10])],
        ],
        timestamps=[0.0, 0.2, 0.4],
        selection_ids=["first", "second", "second"],
    )

    generate_ball_review_drafts(batch)

    drafts = json.loads((batch / "review-drafts.json").read_text(encoding="utf-8"))[
        "drafts"
    ]
    assert drafts["2"]["bbox"] is None


def test_stationary_visibility_needs_a_five_frame_direct_track(tmp_path: Path) -> None:
    batch = _write_batch(
        tmp_path / "batch",
        proposal_rows=[[(0.9, [80, 70, 10, 10])] for _ in range(5)],
    )

    generate_ball_review_drafts(batch)

    drafts = json.loads((batch / "review-drafts.json").read_text(encoding="utf-8"))[
        "drafts"
    ]
    assert drafts["3"]["visibility"] == "visible_stationary"
    assert drafts["1"]["visibility"] == "visible_clear"


def test_supported_dominant_anchor_re_solves_a_global_smooth_distractor(
    tmp_path: Path,
) -> None:
    proposals = [
        [(0.92 - index * 0.005, [18 + index * 10, 72, 10, 10]),
         (0.82 + index * 0.005, [150, 24, 10, 7])]
        for index in range(4)
    ]
    proposals.extend([[(0.84, [150, 24, 10, 7])]] * 3)
    default_batch = _write_batch(tmp_path / "default", proposal_rows=proposals)
    guarded_batch = _write_batch(tmp_path / "guarded", proposal_rows=proposals)

    default_summary = generate_ball_review_drafts(default_batch)
    guarded_summary = generate_ball_review_drafts(
        guarded_batch,
        config=BallDraftConfig(dominant_anchor_score_margin=0.05),
    )

    default = json.loads(
        (default_batch / "review-drafts.json").read_text(encoding="utf-8")
    )
    guarded = json.loads(
        (guarded_batch / "review-drafts.json").read_text(encoding="utf-8")
    )
    assert default_summary["dominant_anchor_locks"] == 0
    assert guarded_summary["dominant_anchor_locks"] == 2
    assert default["generator"]["parameters"]["dominant_anchor_score_margin"] is None
    assert [
        default["drafts"][str(image_id)]["source_annotation_id"]
        for image_id in range(1, 8)
    ] == [2, 4, 6, 8, 9, 10, 11]
    assert [
        guarded["drafts"][str(image_id)]["source_annotation_id"]
        for image_id in range(1, 8)
    ] == [1, 3, 5, 7, 9, 10, 11]


def test_transient_higher_anchor_is_not_locked_without_two_sided_support(
    tmp_path: Path,
) -> None:
    batch = _write_batch(
        tmp_path / "batch",
        proposal_rows=[
            [(0.82, [50, 72, 10, 10])],
            [(0.82, [50, 72, 10, 10])],
            [(0.82, [50, 72, 10, 10]), (0.92, [150, 24, 10, 7])],
            [(0.82, [50, 72, 10, 10])],
            [(0.82, [50, 72, 10, 10])],
        ],
    )

    summary = generate_ball_review_drafts(
        batch,
        config=BallDraftConfig(dominant_anchor_score_margin=0.05),
    )

    sidecar = json.loads((batch / "review-drafts.json").read_text(encoding="utf-8"))
    assert summary["dominant_anchor_locks"] == 0
    assert [
        sidecar["drafts"][str(image_id)]["source_annotation_id"]
        for image_id in range(1, 6)
    ] == [1, 2, 3, 5, 6]


def test_explicit_distractor_seed_excludes_only_its_supported_track(
    tmp_path: Path,
) -> None:
    proposals = [
        [(0.90, [150, 24, 10, 7]), (0.82, [18 + index * 4, 72, 10, 10])]
        for index in range(5)
    ]
    proposals.extend([[(0.90, [150, 24, 10, 7])]] * 2)
    batch = _write_batch(tmp_path / "batch", proposal_rows=proposals)

    summary = generate_ball_review_drafts(
        batch,
        config=BallDraftConfig(excluded_track_seed_annotation_ids=(1,)),
    )

    sidecar = json.loads((batch / "review-drafts.json").read_text(encoding="utf-8"))
    assert summary["excluded_track_seed_count"] == 1
    assert summary["excluded_track_proposals"] == 7
    assert sidecar["generator"]["parameters"][
        "excluded_track_seed_annotation_ids"
    ] == [1]
    assert [
        sidecar["drafts"][str(image_id)]["source_annotation_id"]
        for image_id in range(1, 8)
    ] == [2, 4, 6, 8, 10, None, None]


def test_excluded_track_seed_must_exist_and_never_crosses_segments(
    tmp_path: Path,
) -> None:
    missing_batch = _write_batch(
        tmp_path / "missing",
        proposal_rows=[[(0.90, [150, 24, 10, 7])]],
    )
    with pytest.raises(ValueError, match="do not exist: 99"):
        generate_ball_review_drafts(
            missing_batch,
            config=BallDraftConfig(excluded_track_seed_annotation_ids=(99,)),
        )
    assert not (missing_batch / "review-drafts.json").exists()

    segmented_batch = _write_batch(
        tmp_path / "segmented",
        proposal_rows=[[(0.90, [150, 24, 10, 7])]] * 4,
        selection_ids=["first", "first", "second", "second"],
    )
    summary = generate_ball_review_drafts(
        segmented_batch,
        config=BallDraftConfig(excluded_track_seed_annotation_ids=(1,)),
    )
    sidecar = json.loads(
        (segmented_batch / "review-drafts.json").read_text(encoding="utf-8")
    )
    assert summary["excluded_track_proposals"] == 2
    assert sidecar["drafts"]["1"]["source_annotation_id"] is None
    assert sidecar["drafts"]["2"]["source_annotation_id"] is None
    assert sidecar["drafts"]["3"]["source_annotation_id"] == 3
    assert sidecar["drafts"]["4"]["source_annotation_id"] == 4


@pytest.mark.parametrize("margin", [-0.01, 1.01, float("nan")])
def test_dominant_anchor_margin_rejects_invalid_values(margin: float) -> None:
    with pytest.raises(ValueError, match="dominant_anchor_score_margin"):
        BallDraftConfig(dominant_anchor_score_margin=margin).validate()


def test_excluded_track_seed_configuration_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="must be unique"):
        BallDraftConfig(excluded_track_seed_annotation_ids=(4, 4)).validate()


def test_exact_draft_curations_override_selection_and_protect_no_box(
    tmp_path: Path,
) -> None:
    batch = _write_batch(
        tmp_path / "batch",
        proposal_rows=[
            [(0.91, [18, 72, 10, 10])],
            [(0.93, [150, 24, 10, 7]), (0.80, [28, 72, 10, 10])],
            [],
            [(0.92, [48, 72, 10, 10])],
        ],
    )
    review_state_path = batch / "review-state.json"
    review_state_path.write_text('{"existing": true}\n', encoding="utf-8")
    review_state_before = review_state_path.read_bytes()

    summary = generate_ball_review_drafts(
        batch,
        config=BallDraftConfig(
            forced_proposal_annotation_ids=(3,),
            forced_no_box_image_ids=(3,),
            maximum_interpolation_frames=1,
        ),
    )

    sidecar = json.loads((batch / "review-drafts.json").read_text(encoding="utf-8"))
    forced_proposal = sidecar["drafts"]["2"]
    forced_no_box = sidecar["drafts"]["3"]
    assert forced_proposal["source_annotation_id"] == 3
    assert forced_proposal["bbox"] == [28.0, 72.0, 10.0, 10.0]
    assert forced_proposal["confidence"] < 0.60
    assert "manual_audit_override" in forced_proposal["reason"]
    assert forced_no_box["source_annotation_id"] is None
    assert forced_no_box["bbox"] is None
    assert forced_no_box["confidence"] < 0.60
    assert "manual_audit_override" in forced_no_box["reason"]
    assert summary["forced_proposal_drafts"] == 1
    assert summary["forced_no_box_drafts"] == 1
    assert summary["interpolated_drafts"] == 0
    assert sidecar["generator"]["parameters"]["forced_proposal_annotation_ids"] == [3]
    assert sidecar["generator"]["parameters"]["forced_no_box_image_ids"] == [3]
    assert review_state_path.read_bytes() == review_state_before


def test_exact_draft_curations_fail_closed_on_invalid_or_conflicting_ids(
    tmp_path: Path,
) -> None:
    batch = _write_batch(
        tmp_path / "batch",
        proposal_rows=[
            [(0.91, [18, 72, 10, 10]), (0.90, [150, 24, 10, 7])],
            [(0.92, [22, 72, 10, 10])],
        ],
    )
    cases = [
        (
            BallDraftConfig(forced_proposal_annotation_ids=(99,)),
            "Forced proposal annotations do not exist: 99",
        ),
        (
            BallDraftConfig(forced_no_box_image_ids=(99,)),
            "Forced no-box images do not exist: 99",
        ),
        (
            BallDraftConfig(forced_proposal_annotation_ids=(1, 2)),
            "Multiple forced proposals belong to image 1",
        ),
        (
            BallDraftConfig(
                forced_proposal_annotation_ids=(1,),
                forced_no_box_image_ids=(1,),
            ),
            "Images cannot force both a proposal and no box: 1",
        ),
        (
            BallDraftConfig(
                excluded_track_seed_annotation_ids=(1,),
                forced_proposal_annotation_ids=(1,),
            ),
            "Forced proposals are on excluded tracks: 1",
        ),
    ]
    for config, message in cases:
        with pytest.raises(ValueError, match=message):
            generate_ball_review_drafts(batch, config=config)
        assert not (batch / "review-drafts.json").exists()


def test_existing_sidecar_requires_explicit_replace(tmp_path: Path) -> None:
    batch = _write_batch(tmp_path / "batch", proposal_rows=[[]])
    generate_ball_review_drafts(batch)

    with pytest.raises(ValueError, match="already exists"):
        generate_ball_review_drafts(batch)

    summary = generate_ball_review_drafts(
        batch,
        replace=True,
        config=BallDraftConfig(maximum_interpolation_frames=0),
    )
    assert summary["images"] == 1


def test_draft_output_cannot_replace_source_or_review_artifacts(tmp_path: Path) -> None:
    batch = _write_batch(tmp_path / "batch", proposal_rows=[[]])

    for reserved_name in (
        "annotations.coco.json",
        "annotations.reviewed.coco.json",
        "review-state.json",
        "batch-manifest.json",
    ):
        with pytest.raises(ValueError, match="cannot replace"):
            generate_ball_review_drafts(
                batch,
                output_path=batch / reserved_name,
                replace=True,
            )
