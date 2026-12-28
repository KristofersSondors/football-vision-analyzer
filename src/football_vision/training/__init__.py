"""Dataset preparation and model-training safeguards."""

from football_vision.training.dataset import (
    BALL_CATEGORIES,
    BALL_NOT_VISIBLE_STATES,
    BALL_REVIEWED_STATES,
    BALL_VISIBLE_STATES,
    FOOTBALL_ROLE_CATEGORIES,
    annotation_frame_selections,
    prelabel_annotation_batch,
    prepare_annotation_batch,
    validate_coco_file,
    validate_split_registry,
)
from football_vision.training.drafts import BallDraftConfig, generate_ball_review_drafts
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import BallAnnotationReviewStore

__all__ = [
    "BALL_CATEGORIES",
    "BALL_NOT_VISIBLE_STATES",
    "BALL_REVIEWED_STATES",
    "BALL_VISIBLE_STATES",
    "FOOTBALL_ROLE_CATEGORIES",
    "BallAnnotationReviewStore",
    "BallDraftConfig",
    "annotation_frame_selections",
    "generate_ball_review_drafts",
    "materialize_reviewed_ball_dataset",
    "prelabel_annotation_batch",
    "prepare_annotation_batch",
    "validate_coco_file",
    "validate_split_registry",
]
