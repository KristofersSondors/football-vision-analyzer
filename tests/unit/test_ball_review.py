from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from football_vision.training import BallAnnotationReviewStore, prepare_annotation_batch
from football_vision.training.dataset import validate_coco_file


def _file_sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _batch_with_proposals(sample_video, tmp_path, *, images: int = 3):
    batch = prepare_annotation_batch(
        sample_video,
        tmp_path / "ball-review",
        interval_seconds=0.1,
        maximum_images=images,
        task="ball",
    )
    annotation_path = batch / "annotations.coco.json"
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    data["annotations"] = [
        {
            "id": 10,
            "image_id": 1,
            "category_id": 1,
            "bbox": [10, 12, 8, 7],
            "area": 56,
            "iscrowd": 0,
            "score": 0.71,
            "proposal_status": "unreviewed_generic_ball",
        },
        {
            "id": 11,
            "image_id": 1,
            "category_id": 1,
            "bbox": [30, 32, 9, 9],
            "area": 81,
            "iscrowd": 0,
            "score": 0.25,
            "proposal_status": "unreviewed_generic_ball",
        },
    ]
    annotation_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return batch


def _write_machine_drafts(batch, drafts) -> None:
    source_path = batch / "annotations.coco.json"
    (batch / "review-drafts.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "annotation_task": "ball",
                "source_annotations_sha256": _file_sha256(source_path),
                "generated_at": "2026-09-04T00:00:00+00:00",
                "generator": {"name": "test-temporal-drafter"},
                "drafts": drafts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def test_review_is_resumable_and_source_proposals_remain_immutable(
    sample_video, tmp_path
) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path)
    source_path = batch / "annotations.coco.json"
    source_hash = _file_sha256(source_path)
    store = BallAnnotationReviewStore(batch)

    first = store.save_review(
        1,
        visibility="visible_clear",
        bbox=[10, 12, 8, 7],
        source_annotation_id=10,
    )
    store.save_review(2, visibility="occluded", bbox=None)

    assert first["bbox"] == [10.0, 12.0, 8.0, 7.0]
    assert store.progress() == {
        "reviewed": 2,
        "excluded": 0,
        "total": 3,
        "remaining": 1,
        "visible": 1,
        "not_visible": 1,
        "can_finalize": False,
    }
    assert BallAnnotationReviewStore(batch).progress()["reviewed"] == 2
    assert _file_sha256(source_path) == source_hash
    source = json.loads(source_path.read_text(encoding="utf-8"))
    assert source["annotations"][0]["proposal_status"] == "unreviewed_generic_ball"


def test_excluded_frame_is_not_exported_as_a_negative_or_positive(sample_video, tmp_path) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path)
    store = BallAnnotationReviewStore(batch)
    store.save_review(1, visibility="visible_clear", bbox=[10, 12, 8, 7], source_annotation_id=10)
    store.save_review(2, visibility="occluded", bbox=None)
    before = json.loads((batch / "review-state.json").read_text(encoding="utf-8"))

    exclusion = store.exclude_frame(3, reason="no_active_match_ball")
    assert exclusion["reason"] == "no_active_match_ball"
    progress = store.progress()
    assert progress["reviewed"] == 2
    assert progress["excluded"] == 1
    assert progress["remaining"] == 0
    assert progress["can_finalize"] is True
    assert store.session_payload()["items"][2]["excluded"] == exclusion
    assert json.loads((batch / "review-state.json").read_text(encoding="utf-8"))["reviews"]["1"] == before["reviews"]["1"]

    store.finalize()
    reviewed = json.loads((batch / "annotations.reviewed.coco.json").read_text(encoding="utf-8"))
    assert [image["id"] for image in reviewed["images"]] == [1, 2]
    assert reviewed["info"]["excluded_frames"] == 1
    assert [annotation["image_id"] for annotation in reviewed["annotations"]] == [1]


def test_exclusion_can_be_replaced_with_a_review(sample_video, tmp_path) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path)
    store = BallAnnotationReviewStore(batch)
    store.exclude_frame(1, reason="not_match_play")
    with pytest.raises(ValueError, match="reload the page"):
        store.save_review(1, visibility="visible_clear", bbox=[10, 12, 8, 7])
    store.save_review(1, visibility="visible_clear", bbox=[10, 12, 8, 7],
                      reinclude_excluded=True)
    assert store.progress()["excluded"] == 0
    assert store.progress()["reviewed"] == 1
    assert store.session_payload()["items"][0]["excluded"] is None


def test_independent_review_stores_merge_saved_frames_without_lost_updates(
    sample_video, tmp_path
):
    batch = _batch_with_proposals(sample_video, tmp_path)
    first = BallAnnotationReviewStore(batch)
    second = BallAnnotationReviewStore(batch)
    first.save_review(1, visibility="visible_clear", bbox=[10, 12, 8, 7])
    second.save_review(2, visibility="occluded", bbox=None)
    first.save_review(3, visibility="out_of_frame", bbox=None)
    assert second.progress()["reviewed"] == 3
    assert first.finalize()["annotations"] == 1


def test_outside_picture_range_is_atomic_and_never_overwrites_saved_frames(
    sample_video, tmp_path
):
    batch = _batch_with_proposals(sample_video, tmp_path, images=3)
    store = BallAnnotationReviewStore(batch)
    assert store.save_out_of_frame_range(1, 2) == {"start_id": 1, "end_id": 2, "saved": 2}
    state = json.loads((batch / "review-state.json").read_text())
    assert state["reviews"]["1"]["review_source"] == "user_confirmed_temporal_range"
    assert state["reviews"]["2"]["visibility"] == "out_of_frame"
    before = _file_sha256(batch / "review-state.json")
    with pytest.raises(ValueError, match="saved decision"):
        store.save_out_of_frame_range(2, 3)
    assert _file_sha256(batch / "review-state.json") == before
    assert store.progress()["reviewed"] == 2


def test_outside_picture_range_rejects_visible_ball_drafts(sample_video, tmp_path):
    batch = _batch_with_proposals(sample_video, tmp_path, images=3)
    _write_machine_drafts(
        batch,
        {"2": {"visibility": "visible_clear", "bbox": [10, 12, 8, 7], "source_annotation_id": None}},
    )
    store = BallAnnotationReviewStore(batch)
    with pytest.raises(ValueError, match="ball draft"):
        store.save_out_of_frame_range(1, 3)
    assert store.progress()["reviewed"] == 0


def test_concurrent_review_requests_preserve_every_frame_and_atomic_files(sample_video, tmp_path):
    batch = _batch_with_proposals(sample_video, tmp_path, images=8)
    stores = [BallAnnotationReviewStore(batch) for _ in range(8)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [
            executor.submit(store.save_review, image_id,
                            visibility="visible_clear", bbox=[10, 12, 8, 7])
            for image_id, store in enumerate(stores, start=1)
        ]
        for future in futures:
            future.result()
    assert stores[0].progress()["reviewed"] == 8
    state = json.loads((batch / "review-state.json").read_text(encoding="utf-8"))
    assert set(state["reviews"]) == {str(index) for index in range(1, 9)}
    assert not (batch / "review-state.json.tmp").exists()


@pytest.mark.parametrize("changed_file", ["annotations.coco.json", "review-drafts.json"])
def test_live_store_rejects_changed_proposals_or_drafts_before_saving(
    sample_video, tmp_path, changed_file
):
    batch = _batch_with_proposals(sample_video, tmp_path)
    store = BallAnnotationReviewStore(batch)
    store.save_review(1, visibility="visible_clear", bbox=[10, 12, 8, 7])
    state_hash = _file_sha256(batch / "review-state.json")
    path = batch / changed_file
    path.write_text(path.read_text(encoding="utf-8") + "\n" if path.exists() else "{}",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="changed during this review"):
        store.save_review(2, visibility="occluded", bbox=None)
    assert _file_sha256(batch / "review-state.json") == state_hash


def test_returned_reviews_are_snapshots_not_mutable_store_references(sample_video, tmp_path):
    batch = _batch_with_proposals(sample_video, tmp_path)
    store = BallAnnotationReviewStore(batch)
    saved = store.save_review(1, visibility="visible_clear", bbox=[10, 12, 8, 7])
    saved["bbox"][0] = 9999
    payload = store.session_payload()
    assert payload["items"][0]["review"]["bbox"][0] == 10
    payload["items"][0]["review"]["bbox"][0] = 9999
    assert store.session_payload()["items"][0]["review"]["bbox"][0] == 10


def test_machine_drafts_prefill_session_without_counting_as_reviews(
    sample_video, tmp_path
) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path, images=2)
    _write_machine_drafts(
        batch,
        {
            "1": {
                "visibility": "visible_clear",
                "bbox": [10, 12, 8, 7],
                "source_annotation_id": 10,
                "confidence": 0.91,
                "reason": "strong direct detection",
            },
            "2": {
                "visibility": "out_of_frame",
                "bbox": None,
                "source_annotation_id": None,
                "confidence": 0.72,
            },
        },
    )

    store = BallAnnotationReviewStore(batch)
    payload = store.session_payload()

    assert store.progress()["reviewed"] == 0
    assert store.progress()["remaining"] == 2
    assert payload["machine_drafts"] == {
        "available": 2,
        "total": 2,
        "complete": True,
    }
    assert payload["items"][0]["review"] is None
    machine_draft = payload["items"][0]["machine_draft"]
    assert {key: machine_draft[key] for key in (
        "visibility",
        "bbox",
        "source_annotation_id",
        "confidence",
        "reason",
    )} == {
        "visibility": "visible_clear",
        "bbox": [10.0, 12.0, 8.0, 7.0],
        "source_annotation_id": 10,
        "confidence": 0.91,
        "reason": "strong direct detection",
    }
    assert machine_draft["guidance"] == {
        "severity": "normal",
        "title": "AI choice ready",
        "detail": "The AI thinks the marked box contains the ball.",
        "confidence_label": "High confidence · 91%",
    }

    saved = store.save_review(
        1,
        visibility=machine_draft["visibility"],
        bbox=machine_draft["bbox"],
        source_annotation_id=machine_draft["source_annotation_id"],
    )
    assert saved["review_source"] == "accepted_machine_draft"
    assert store.progress()["reviewed"] == 1


@pytest.mark.parametrize(
    ("reason", "visibility", "bbox", "title", "detail"),
    [
        (
            "temporal_interpolation",
            "visible_blurred",
            [10, 12, 8, 7],
            "Estimated from nearby frames",
            "This position was filled in from the frames around it.",
        ),
        (
            "No trained-model proposal was reliable enough after temporal checks.",
            "out_of_frame",
            None,
            "No confident ball found",
            "The AI was unsure where the ball is.",
        ),
        (
            "Selected temporally supported trained-model proposal; temporal_support=2.",
            "visible_clear",
            [10, 12, 8, 7],
            "Checked using nearby frames",
            "The AI used the frames around this one to choose the box.",
        ),
        (
            "manual_audit_override: forced trained-model proposal",
            "visible_clear",
            [10, 12, 8, 7],
            "Audit override — check closely",
            "This choice was set during a draft audit.",
        ),
    ],
)
def test_machine_draft_guidance_flags_choices_needing_closer_review(
    sample_video, tmp_path, reason, visibility, bbox, title, detail
) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path, images=1)
    _write_machine_drafts(
        batch,
        {
            "1": {
                "visibility": visibility,
                "bbox": bbox,
                "source_annotation_id": None,
                "confidence": 0.52,
                "reason": reason,
            }
        },
    )

    draft = BallAnnotationReviewStore(batch).session_payload()["items"][0][
        "machine_draft"
    ]

    assert draft["guidance"]["severity"] == "warning"
    assert draft["guidance"]["title"] == title
    assert detail in draft["guidance"]["detail"]
    assert draft["guidance"]["confidence_label"] == "Low confidence · 52%"


def test_machine_draft_acceptance_and_correction_are_preserved_in_final_coco(
    sample_video, tmp_path
) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path, images=2)
    _write_machine_drafts(
        batch,
        {
            "1": {
                "visibility": "visible_blurred",
                "bbox": [10, 12, 8, 7],
                "source_annotation_id": None,
                "confidence": 0.68,
                "reason": "temporal_interpolation",
            },
            "2": {
                "visibility": "out_of_frame",
                "bbox": None,
                "source_annotation_id": None,
                "confidence": 0.61,
                "reason": "no_reliable_candidate",
            },
        },
    )
    store = BallAnnotationReviewStore(batch)
    accepted = store.save_review(
        1,
        visibility="visible_blurred",
        bbox=[10, 12, 8, 7],
        source_annotation_id=None,
    )
    corrected = store.save_review(
        2,
        visibility="occluded",
        bbox=None,
        source_annotation_id=None,
    )

    assert accepted["review_source"] == "accepted_machine_draft"
    assert corrected["review_source"] == "corrected_machine_draft"

    store.finalize()
    reviewed = json.loads(
        (batch / "annotations.reviewed.coco.json").read_text(encoding="utf-8")
    )
    assert reviewed["annotations"][0]["review_source"] == "accepted_machine_draft"
    assert reviewed["annotations"][0]["box_source"] == "machine_draft_box"
    assert reviewed["images"][0]["review_source"] == "accepted_machine_draft"
    assert reviewed["images"][1]["review_source"] == "corrected_machine_draft"
    assert reviewed["info"]["machine_drafts_sha256"] == _file_sha256(
        batch / "review-drafts.json"
    )


def test_corrected_machine_draft_keeps_proposal_box_provenance(
    sample_video, tmp_path
) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path, images=1)
    _write_machine_drafts(
        batch,
        {
            "1": {
                "visibility": "visible_clear",
                "bbox": [10, 12, 8, 7],
                "source_annotation_id": 10,
            }
        },
    )
    store = BallAnnotationReviewStore(batch)
    saved = store.save_review(
        1,
        visibility="visible_partial",
        bbox=[11, 13, 7, 6],
        source_annotation_id=10,
    )
    assert saved["review_source"] == "corrected_machine_draft"

    store.finalize()
    reviewed = json.loads(
        (batch / "annotations.reviewed.coco.json").read_text(encoding="utf-8")
    )
    assert reviewed["annotations"][0]["review_source"] == "corrected_machine_draft"
    assert reviewed["annotations"][0]["box_source"] == (
        "accepted_or_adjusted_proposal"
    )


def test_browser_coordinate_rounding_still_counts_as_accepting_machine_draft(
    sample_video, tmp_path
) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path, images=1)
    _write_machine_drafts(
        batch,
        {
            "1": {
                "visibility": "visible_clear",
                "bbox": [41.0, 33.5, 16.75, 16.25],
                "source_annotation_id": None,
            }
        },
    )
    store = BallAnnotationReviewStore(batch)

    saved = store.save_review(
        1,
        visibility="visible_clear",
        bbox=[41.0, 33.5, 16.8, 16.3],
        source_annotation_id=None,
    )

    assert saved["review_source"] == "accepted_machine_draft"


def test_real_coordinate_change_still_counts_as_correcting_machine_draft(
    sample_video, tmp_path
) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path, images=1)
    _write_machine_drafts(
        batch,
        {
            "1": {
                "visibility": "visible_clear",
                "bbox": [41.0, 33.5, 16.75, 16.25],
                "source_annotation_id": None,
            }
        },
    )
    store = BallAnnotationReviewStore(batch)

    saved = store.save_review(
        1,
        visibility="visible_clear",
        bbox=[41.0, 33.5, 16.9, 16.3],
        source_annotation_id=None,
    )

    assert saved["review_source"] == "corrected_machine_draft"


def test_finalize_reconciles_old_rounding_provenance_without_changing_labels(
    sample_video, tmp_path
) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path, images=1)
    _write_machine_drafts(
        batch,
        {
            "1": {
                "visibility": "visible_clear",
                "bbox": [41.0, 33.5, 16.75, 16.25],
                "source_annotation_id": None,
            }
        },
    )
    store = BallAnnotationReviewStore(batch)
    store.save_review(
        1,
        visibility="visible_clear",
        bbox=[41.0, 33.5, 16.8, 16.3],
        source_annotation_id=None,
    )
    state_path = batch / "review-state.json"
    old_state = json.loads(state_path.read_text(encoding="utf-8"))
    old_state["reviews"]["1"]["review_source"] = "corrected_machine_draft"
    state_path.write_text(json.dumps(old_state, indent=2), encoding="utf-8")
    label_before = {
        key: old_state["reviews"]["1"][key]
        for key in ("visibility", "bbox", "source_annotation_id", "reviewed_at")
    }

    BallAnnotationReviewStore(batch).finalize()

    reconciled = json.loads(state_path.read_text(encoding="utf-8"))
    label_after = {
        key: reconciled["reviews"]["1"][key]
        for key in ("visibility", "bbox", "source_annotation_id", "reviewed_at")
    }
    reviewed = json.loads(
        (batch / "annotations.reviewed.coco.json").read_text(encoding="utf-8")
    )
    assert label_after == label_before
    assert reconciled["reviews"]["1"]["review_source"] == (
        "accepted_machine_draft"
    )
    assert reconciled["machine_draft_comparison"] == (
        "browser_one_decimal_rounding_v1"
    )
    assert reviewed["annotations"][0]["review_source"] == "accepted_machine_draft"
    assert reviewed["info"]["machine_draft_comparison"] == (
        "browser_one_decimal_rounding_v1"
    )


def test_machine_drafts_are_rejected_when_source_proposals_changed(
    sample_video, tmp_path
) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path, images=1)
    _write_machine_drafts(
        batch,
        {
            "1": {
                "visibility": "occluded",
                "bbox": None,
                "source_annotation_id": None,
            }
        },
    )
    source_path = batch / "annotations.coco.json"
    source_path.write_text(source_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="do not match annotations"):
        BallAnnotationReviewStore(batch)


@pytest.mark.parametrize(
    ("draft", "message"),
    [
        (
            {
                "visibility": "visible_clear",
                "bbox": None,
                "source_annotation_id": None,
            },
            "must contain",
        ),
        (
            {
                "visibility": "occluded",
                "bbox": [10, 12, 8, 7],
                "source_annotation_id": 10,
            },
            "cannot contain",
        ),
        (
            {
                "visibility": "visible_clear",
                "bbox": [10, 12, 8, 7],
                "source_annotation_id": 999,
            },
            "does not belong",
        ),
    ],
)
def test_invalid_machine_drafts_are_rejected(
    sample_video, tmp_path, draft, message
) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path, images=1)
    _write_machine_drafts(batch, {"1": draft})

    with pytest.raises(ValueError, match=message):
        BallAnnotationReviewStore(batch)


def test_finalize_creates_strict_reviewed_coco_with_negative_frames(
    sample_video, tmp_path
) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path)
    source_path = batch / "annotations.coco.json"
    source_hash = _file_sha256(source_path)
    store = BallAnnotationReviewStore(batch)
    store.save_review(
        1,
        visibility="visible_blurred",
        bbox=[11, 13, 7, 6],
        source_annotation_id=10,
    )
    store.save_review(2, visibility="out_of_frame", bbox=None)
    store.save_review(
        3,
        visibility="visible_stationary",
        bbox=[20, 22, 10, 10],
    )

    result = store.finalize()
    reviewed_path = batch / "annotations.reviewed.coco.json"
    reviewed = json.loads(reviewed_path.read_text(encoding="utf-8"))

    assert result["images"] == 3
    assert result["ball"] == 2
    assert result["annotations"] == 2
    assert validate_coco_file(reviewed_path, task="ball")["ball"] == 2
    assert [item["image_id"] for item in reviewed["annotations"]] == [1, 3]
    assert all("proposal_status" not in item for item in reviewed["annotations"])
    assert reviewed["annotations"][0]["review_source"] == "accepted_or_adjusted_proposal"
    assert reviewed["annotations"][1]["review_source"] == "manual_box"
    assert reviewed["images"][1]["ball_visibility"] == "out_of_frame"
    assert reviewed["images"][1]["review_status"] == "reviewed"
    assert _file_sha256(source_path) == source_hash


def test_finalize_preserves_sampling_plan_selection_metadata(
    sample_video, tmp_path
) -> None:
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "source_match_id": "training-match-02",
                "segments": [],
                "timestamps": [
                    {
                        "id": "partial-001",
                        "timestamp_seconds": 0.2,
                        "reason": "partial_or_occluded",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    batch = prepare_annotation_batch(
        sample_video,
        tmp_path / "planned-review",
        task="ball",
        sampling_plan=plan_path,
    )
    store = BallAnnotationReviewStore(batch)
    store.save_review(1, visibility="visible_partial", bbox=[10, 12, 8, 7])
    store.finalize()

    reviewed = json.loads(
        (batch / "annotations.reviewed.coco.json").read_text(encoding="utf-8")
    )
    assert reviewed["images"][0]["sampling_selection_ids"] == ["partial-001"]
    assert reviewed["images"][0]["sampling_reasons"] == ["partial_or_occluded"]
    assert reviewed["info"]["source_match_id"] == "training-match-02"
    assert "sampling_plan_sha256" in reviewed["info"]


def test_finalize_is_blocked_until_every_frame_has_a_decision(
    sample_video, tmp_path
) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path, images=2)
    store = BallAnnotationReviewStore(batch)
    store.save_review(1, visibility="visible_clear", bbox=[10, 12, 8, 7])

    with pytest.raises(ValueError, match="1 images still need"):
        store.finalize()


@pytest.mark.parametrize(
    ("visibility", "bbox", "source_annotation_id", "message"),
    [
        ("unreviewed", None, None, "Unknown ball visibility"),
        ("visible_clear", None, None, "must contain"),
        ("occluded", [1, 1, 4, 4], None, "cannot contain"),
        ("visible_clear", [1, 1, -4, 4], None, "positive"),
        ("visible_clear", [1, 1, 4, 4], 999, "does not belong"),
    ],
)
def test_invalid_review_decisions_are_rejected(
    sample_video,
    tmp_path,
    visibility,
    bbox,
    source_annotation_id,
    message,
) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path, images=1)
    store = BallAnnotationReviewStore(batch)

    with pytest.raises(ValueError, match=message):
        store.save_review(
            1,
            visibility=visibility,
            bbox=bbox,
            source_annotation_id=source_annotation_id,
        )


def test_reviewed_validator_requires_visibility_and_bbox_consistency(
    sample_video, tmp_path
) -> None:
    batch = _batch_with_proposals(sample_video, tmp_path, images=1)
    source = json.loads((batch / "annotations.coco.json").read_text(encoding="utf-8"))
    source["info"]["annotation_status"] = "reviewed"
    source["annotations"] = []
    source["images"][0]["review_status"] = "reviewed"
    source["images"][0]["ball_visibility"] = "visible_clear"
    target = batch / "broken-reviewed.coco.json"
    target.write_text(json.dumps(source), encoding="utf-8")

    with pytest.raises(ValueError, match="does not have one ball box"):
        validate_coco_file(target, task="ball")


def test_spare_labels_survive_reload_and_are_separate_from_match_ball(sample_video, tmp_path):
    batch = _batch_with_proposals(sample_video, tmp_path, images=1)
    store = BallAnnotationReviewStore(batch)
    spare = [30, 32, 9, 9]
    store.save_review(1, visibility="out_of_frame", bbox=None,
                      spare_balls=[spare], play_state="out_of_play")
    reloaded = BallAnnotationReviewStore(batch)
    review = reloaded.session_payload()["items"][0]["review"]
    assert review["spare_balls"] == [spare]
    assert review["play_state"] == "out_of_play"
    # Old clients omitting new fields must preserve rather than erase them.
    reloaded.save_review(1, visibility="out_of_frame", bbox=None)
    reloaded.finalize()
    exported = json.loads((batch / "annotations.reviewed.coco.json").read_text())
    assert exported["annotations"] == []
    assert exported["spare_ball_annotations"] == [
        {"image_id": 1, "bbox": spare, "role": "spare_ball"}
    ]
    assert exported["images"][0]["play_state"] == "out_of_play"


def test_match_ball_cannot_also_be_spare(sample_video, tmp_path):
    store = BallAnnotationReviewStore(_batch_with_proposals(sample_video, tmp_path, images=1))
    with pytest.raises(ValueError, match="cannot also"):
        store.save_review(1, visibility="visible_partial", bbox=[10, 12, 8, 7],
                          spare_balls=[[10, 12, 8, 7]])
    assert store.progress()["reviewed"] == 0


def test_prefilled_spares_are_not_approved_and_identity_corrections_are_recorded(sample_video, tmp_path):
    batch = _batch_with_proposals(sample_video, tmp_path, images=1)
    _write_machine_drafts(batch, {"1": {
        "visibility": "visible_clear", "bbox": [10, 12, 8, 7],
        "source_annotation_id": 10, "spare_balls": [[30, 32, 9, 9]],
        "play_state": "in_play",
    }})
    store = BallAnnotationReviewStore(batch)
    item = store.session_payload()["items"][0]
    assert item["machine_draft"]["spare_balls"] == [[30, 32, 9, 9]]
    assert item["review"] is None
    assert store.progress()["reviewed"] == 0
    saved = store.save_review(1, visibility="visible_clear", bbox=[10, 12, 8, 7],
                              source_annotation_id=10, spare_balls=[], play_state="in_play")
    assert saved["review_source"] == "corrected_machine_draft"


def test_ball_context_is_prefilled_and_persisted_for_balanced_review(sample_video,tmp_path):
    batch=_batch_with_proposals(sample_video,tmp_path,images=1)
    _write_machine_drafts(batch,{"1":{"visibility":"visible_partial","bbox":[10,12,8,7],
        "source_annotation_id":10,"ball_context":"feet_contact"}})
    store=BallAnnotationReviewStore(batch)
    assert store.session_payload()["items"][0]["machine_draft"]["ball_context"]=="feet_contact"
    store.save_review(1,visibility="visible_partial",bbox=[10,12,8,7],source_annotation_id=10,
                      ball_context="body_overlap")
    store.save_review(1,visibility="visible_partial",bbox=[10,12,8,7],source_annotation_id=10)
    store.finalize()
    exported=json.loads((batch/"annotations.reviewed.coco.json").read_text())
    assert exported["images"][0]["ball_context"]=="body_overlap"
    assert store.session_payload()["items"][0]["review"]["review_source"]=="corrected_machine_draft"


@pytest.mark.parametrize("spares", ["invalid", [[-1, 0, 8, 8]], [[0, 0, float("nan"), 8]]])
def test_invalid_spare_geometry_is_rejected(sample_video, tmp_path, spares):
    store = BallAnnotationReviewStore(_batch_with_proposals(sample_video, tmp_path, images=1))
    with pytest.raises((ValueError, TypeError)):
        store.save_review(1, visibility="out_of_frame", bbox=None, spare_balls=spares)
