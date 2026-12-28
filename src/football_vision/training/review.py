from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import Any

from football_vision.training.dataset import (
    BALL_NOT_VISIBLE_STATES,
    BALL_REVIEWED_STATES,
    BALL_VISIBLE_STATES,
    validate_coco_file,
)

REVIEW_STATE_VERSION = "1.0"
REVIEW_DRAFT_VERSION = "1.0"
_BATCH_LOCKS: dict[str, Any] = {}
_BATCH_LOCKS_GUARD = threading.Lock()


def _boxes_overlap_substantially(first, second):
    x, y, w, h = first
    sx, sy, sw, sh = second
    intersection = max(0, min(x + w, sx + sw) - max(x, sx)) * max(
        0, min(y + h, sy + sh) - max(y, sy)
    )
    return intersection / min(w * h, sw * sh) >= 0.5


def _serialized_review(method):
    """Return a consistent snapshot and serialize a complete read/modify/write."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._transaction():
            return copy.deepcopy(method(self, *args, **kwargs))
    return wrapped


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: object, *, backup: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    if backup and path.exists():
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    temporary.replace(path)


def _ui_rounded_bbox(bbox: object) -> object:
    """Mirror the browser's positive-coordinate Math.round(value * 10) / 10."""
    if not isinstance(bbox, list):
        return bbox
    return [math.floor(float(value) * 10 + 0.5) / 10 for value in bbox]


def _review_matches_machine_draft(
    review: dict[str, Any], draft: dict[str, Any]
) -> bool:
    if review.get("visibility") != draft.get("visibility"):
        return False
    if review.get("source_annotation_id") != draft.get("source_annotation_id"):
        return False
    if review.get("play_state", "unknown") != draft.get("play_state", "unknown"):
        return False
    if review.get("ball_context", "unknown") != draft.get("ball_context", "unknown"):
        return False
    review_spares = review.get("spare_balls", [])
    draft_spares = draft.get("spare_balls", [])
    if review_spares != draft_spares and review_spares != [
        _ui_rounded_bbox(box) for box in draft_spares
    ]:
        return False
    review_bbox = review.get("bbox")
    draft_bbox = draft.get("bbox")
    return review_bbox == draft_bbox or review_bbox == _ui_rounded_bbox(draft_bbox)


def _machine_draft_guidance(draft: dict[str, Any]) -> dict[str, str]:
    """Translate machine metadata into short, non-technical review guidance."""
    reason = str(draft.get("reason", "")).strip().lower()
    normalized_reason = reason.replace("-", "_").replace(" ", "_")
    confidence = draft.get("confidence")
    confidence_label = "Confidence not available"
    low_confidence = False
    if isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
        percent = round(float(confidence) * 100)
        if confidence >= 0.8:
            quality = "High confidence"
        elif confidence >= 0.6:
            quality = "Medium confidence"
        else:
            quality = "Low confidence"
            low_confidence = True
        confidence_label = f"{quality} · {percent}%"

    interpolated = any(
        marker in normalized_reason
        for marker in (
            "interpolat",
            "nearby_frame",
            "trajectory_bridge",
            "temporal_fill",
            "motion_estimate",
            "extrapolat",
        )
    )
    temporally_supported = "temporally_supported" in normalized_reason
    no_reliable_candidate = any(
        marker in normalized_reason
        for marker in (
            "no_reliable",
            "no_confident",
            "no_trustworthy",
            "no_candidate",
            "candidate_missing",
        )
    ) or (
        normalized_reason.startswith("no_")
        and "reliable_enough" in normalized_reason
    )
    audit_override = "audit_override" in normalized_reason

    if "unverified_model_suggestion" in normalized_reason:
        if draft.get("visibility") in BALL_NOT_VISIBLE_STATES:
            detail = (
                "The model did not reliably locate the active ball. Hidden/outside "
                "is only a guess; check the entire frame before saving."
            )
        else:
            detail = (
                "The model may be pointing at a line, boot, fixture, or spare ball. "
                "Check the whole frame and correct the box and visibility before saving."
            )
        return {
            "severity": "warning",
            "title": "Model guess — check carefully",
            "detail": detail,
            "confidence_label": confidence_label,
        }

    if audit_override:
        return {
            "severity": "warning",
            "title": "Audit override — check closely",
            "detail": (
                "This choice was set during a draft audit. Inspect the whole frame and "
                "confirm or correct it before continuing."
            ),
            "confidence_label": confidence_label,
        }
    if no_reliable_candidate:
        return {
            "severity": "warning",
            "title": "No confident ball found",
            "detail": (
                "The AI was unsure where the ball is. Check the whole frame and correct "
                "the decision if needed."
            ),
            "confidence_label": confidence_label,
        }
    if interpolated:
        return {
            "severity": "warning",
            "title": "Estimated from nearby frames",
            "detail": (
                "This position was filled in from the frames around it. Look closely at "
                "the box before confirming."
            ),
            "confidence_label": confidence_label,
        }
    if temporally_supported:
        return {
            "severity": "warning",
            "title": "Checked using nearby frames",
            "detail": (
                "The AI used the frames around this one to choose the box. Check that "
                "the box is tight before confirming."
            ),
            "confidence_label": confidence_label,
        }

    visibility = draft.get("visibility")
    if visibility == "occluded":
        detail = "The AI thinks the ball is fully hidden in this frame."
    elif visibility == "out_of_frame":
        detail = "The AI thinks the ball is outside the camera view."
    elif visibility == "visible_stationary":
        detail = "The AI thinks the marked ball is resting on the pitch."
    elif visibility == "visible_blurred":
        detail = "The AI thinks the marked ball is visible but blurred by movement."
    elif visibility == "visible_partial":
        detail = "The AI thinks part of the marked ball is hidden."
    else:
        detail = "The AI thinks the marked box contains the ball."
    return {
        "severity": "warning" if low_confidence else "normal",
        "title": "AI choice ready",
        "detail": detail,
        "confidence_label": confidence_label,
    }


class BallAnnotationReviewStore:
    """Resumable, non-destructive review state for one local ball batch."""

    def __init__(self, batch_dir: str | Path) -> None:
        self.batch_dir = Path(batch_dir).expanduser().resolve()
        with _BATCH_LOCKS_GUARD:
            self._lock = _BATCH_LOCKS.setdefault(
                os.path.normcase(str(self.batch_dir)), threading.RLock()
            )
        self._transaction_depth = 0
        self.annotation_path = self.batch_dir / "annotations.coco.json"
        self.images_dir = self.batch_dir / "images"
        self.state_path = self.batch_dir / "review-state.json"
        self.drafts_path = self.batch_dir / "review-drafts.json"
        if not self.annotation_path.is_file() or not self.images_dir.is_dir():
            raise ValueError(
                "A review batch needs annotations.coco.json and an images directory"
            )

        self._source = json.loads(self.annotation_path.read_text(encoding="utf-8"))
        validate_coco_file(self.annotation_path, require_reviewed=False, task="ball")
        if self._source.get("info", {}).get("annotation_task") != "ball":
            raise ValueError("The annotation review tool only accepts ball batches")
        categories = self._source.get("categories", [])
        if [(item.get("id"), item.get("name")) for item in categories] != [(1, "ball")]:
            raise ValueError("Ball review batches must contain exactly the 'ball' category")

        images = self._source.get("images", [])
        self._images = {int(item["id"]): item for item in images}
        if not images or len(self._images) != len(images):
            raise ValueError("Review batch images must have unique IDs")
        for image in images:
            image_path = self.images_dir / str(image["file_name"])
            if not image_path.is_file() or image_path.parent != self.images_dir:
                raise ValueError(f"Missing or unsafe review image: {image['file_name']}")

        self._proposals: dict[int, list[dict[str, Any]]] = {
            image_id: [] for image_id in self._images
        }
        for annotation in self._source.get("annotations", []):
            image_id = int(annotation.get("image_id", -1))
            if image_id not in self._images:
                raise ValueError("A proposal references an unknown image")
            self._validate_bbox(annotation.get("bbox"), self._images[image_id])
            self._proposals[image_id].append(annotation)

        self._source_sha256 = _sha256(self.annotation_path)
        self._drafts_sha256 = _sha256(self.drafts_path) if self.drafts_path.exists() else None
        self._drafts = self._load_drafts()
        self._state = self._load_state()

    @contextmanager
    def _transaction(self):
        # Multiple tabs issue concurrent HTTP requests; multiple local servers
        # can also have independent store instances for the same batch.
        with self._lock:
            if self._transaction_depth:
                yield
                return
            with (self.batch_dir / ".review-state.lock").open("a+b") as handle:
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    self._check_immutable_inputs()
                    self._state = self._load_state()
                    self._transaction_depth += 1
                    try:
                        yield
                    finally:
                        self._transaction_depth -= 1
                finally:
                    handle.seek(0)
                    if os.name == "nt":
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _check_immutable_inputs(self) -> None:
        if _sha256(self.annotation_path) != self._source_sha256:
            raise ValueError("Source proposals changed during this review session; reload the batch")
        current_drafts = _sha256(self.drafts_path) if self.drafts_path.exists() else None
        if current_drafts != self._drafts_sha256:
            raise ValueError("Machine drafts changed during this review session; reload the batch")

    def _load_drafts(self) -> dict[int, dict[str, Any]]:
        """Load optional machine decisions without treating them as human reviews."""
        if not self.drafts_path.exists():
            return {}

        payload = json.loads(self.drafts_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("review-drafts.json must contain a JSON object")
        if payload.get("schema_version") != REVIEW_DRAFT_VERSION:
            raise ValueError(
                "review-drafts.json has an unsupported schema_version; expected "
                f"{REVIEW_DRAFT_VERSION!r}"
            )
        if payload.get("annotation_task") != "ball":
            raise ValueError("review-drafts.json must describe the ball annotation task")
        if payload.get("source_annotations_sha256") != self._source_sha256:
            raise ValueError(
                "Machine drafts do not match annotations.coco.json; regenerate the drafts"
            )

        raw_drafts = payload.get("drafts")
        if not isinstance(raw_drafts, dict):
            raise TypeError("review-drafts.json has an invalid drafts object")

        drafts: dict[int, dict[str, Any]] = {}
        for raw_image_id, raw_draft in raw_drafts.items():
            try:
                image_id = int(raw_image_id)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Machine draft image ID {raw_image_id!r} is invalid"
                ) from exc
            if str(image_id) != str(raw_image_id) or image_id not in self._images:
                raise ValueError(f"Machine draft references unknown image {raw_image_id!r}")
            normalized = self._validate_review(image_id, raw_draft)

            confidence = raw_draft.get("confidence")
            if confidence is not None:
                if (
                    not isinstance(confidence, (int, float))
                    or isinstance(confidence, bool)
                    or not math.isfinite(confidence)
                    or not 0 <= confidence <= 1
                ):
                    raise ValueError("Machine draft confidence must be between 0 and 1")
                normalized["confidence"] = round(float(confidence), 6)

            reason = raw_draft.get("reason")
            if reason is not None:
                if not isinstance(reason, str):
                    raise TypeError("Machine draft reason must be text")
                normalized["reason"] = reason
            drafts[image_id] = normalized
        return drafts

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {
                "schema_version": REVIEW_STATE_VERSION,
                "annotation_task": "ball",
                "source_annotations_sha256": self._source_sha256,
                "machine_drafts_sha256": self._drafts_sha256,
                "machine_draft_comparison": "browser_one_decimal_rounding_v1",
                "created_at": _utc_now(),
                "updated_at": _utc_now(),
                "reviews": {},
                "exclusions": {},
            }
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        if (not isinstance(state, dict) or state.get("schema_version") != REVIEW_STATE_VERSION
                or state.get("annotation_task") != "ball"):
            raise ValueError("Review state must use the supported ball-review schema")
        if state.get("source_annotations_sha256") != self._source_sha256:
            raise ValueError(
                "The source proposals changed after review began; keep them immutable or "
                "start a fresh review state"
            )
        if state.get("machine_drafts_sha256") != self._drafts_sha256:
            raise ValueError(
                "The machine drafts changed after review began; restore them or start a "
                "fresh review state"
            )
        reviews = state.get("reviews")
        if not isinstance(reviews, dict):
            raise TypeError("review-state.json has an invalid reviews object")
        for raw_image_id, review in reviews.items():
            image_id = int(raw_image_id)
            if str(image_id) != raw_image_id or image_id not in self._images:
                raise ValueError(f"Review state references unknown image {image_id}")
            self._validate_review(image_id, review)
        exclusions = state.get("exclusions", {})
        if not isinstance(exclusions, dict):
            raise TypeError("review-state.json has an invalid exclusions object")
        for raw_image_id, exclusion in exclusions.items():
            image_id = int(raw_image_id)
            if str(image_id) != raw_image_id or image_id not in self._images:
                raise ValueError(f"Exclusion references unknown image {raw_image_id}")
            if raw_image_id in reviews:
                raise ValueError("An image cannot be both reviewed and excluded")
            if not isinstance(exclusion, dict) or exclusion.get("reason") not in {
                "no_active_match_ball", "not_match_play", "unusable_frame"
            }:
                raise ValueError("Exclusion needs a supported reason")
        return state

    @staticmethod
    def _validate_bbox(bbox: object, image: dict[str, Any]) -> list[float]:
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in bbox
            )
        ):
            raise ValueError("A ball box must contain x, y, width, and height")
        normalized = [round(float(value), 3) for value in bbox]
        x, y, width, height = normalized
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            raise ValueError("A ball box must have positive in-image dimensions")
        if x + width > float(image["width"]) or y + height > float(image["height"]):
            raise ValueError("The ball box extends outside the image")
        return normalized

    def _validate_review(self, image_id: int, review: object) -> dict[str, Any]:
        if not isinstance(review, dict):
            raise TypeError("Review data must be a JSON object")
        visibility = review.get("visibility")
        if visibility not in BALL_REVIEWED_STATES:
            raise ValueError(f"Unknown ball visibility decision: {visibility!r}")
        bbox = review.get("bbox")
        if visibility in BALL_VISIBLE_STATES:
            bbox = self._validate_bbox(bbox, self._images[image_id])
        elif bbox is not None:
            raise ValueError("Occluded or out-of-frame decisions cannot contain a ball box")

        source_annotation_id = review.get("source_annotation_id")
        if source_annotation_id is not None:
            proposal_ids = {
                int(proposal["id"]) for proposal in self._proposals.get(image_id, [])
            }
            if (
                not isinstance(source_annotation_id, int)
                or isinstance(source_annotation_id, bool)
                or source_annotation_id not in proposal_ids
            ):
                raise ValueError("Selected proposal does not belong to this image")
        spare_balls = review.get("spare_balls", [])
        if not isinstance(spare_balls, list) or len(spare_balls) > 32:
            raise ValueError("spare_balls must be a list of at most 32 boxes")
        spare_balls = [self._validate_bbox(box, self._images[image_id]) for box in spare_balls]
        if bbox is not None and any(
            _boxes_overlap_substantially(bbox, spare) for spare in spare_balls
        ):
            raise ValueError("The match ball cannot also be labelled as a spare ball")
        play_state = review.get("play_state", "unknown")
        if play_state not in {"unknown", "in_play", "out_of_play", "restart"}:
            raise ValueError("Unknown match-ball play state")
        ball_context = review.get("ball_context", "unknown")
        if ball_context not in {"unknown", "feet_contact", "body_overlap", "keeper_hands", "player_hands", "net_boundary"}:
            raise ValueError("Unknown ball context")
        return {
            "visibility": visibility,
            "bbox": bbox,
            "source_annotation_id": source_annotation_id,
            "spare_balls": spare_balls,
            "play_state": play_state,
            "ball_context": ball_context,
        }

    def _machine_review_source(
        self, image_id: int, review: dict[str, Any]
    ) -> str | None:
        machine_draft = self._drafts.get(image_id)
        if machine_draft is None:
            return None
        return (
            "accepted_machine_draft"
            if _review_matches_machine_draft(review, machine_draft)
            else "corrected_machine_draft"
        )

    def _reconcile_machine_review_sources(self) -> int:
        """Refresh provenance only, preserving every human label and timestamp."""
        changed = 0
        for raw_image_id, review in self._state["reviews"].items():
            expected = self._machine_review_source(int(raw_image_id), review)
            if expected is not None and review.get("review_source") != expected:
                review["review_source"] = expected
                changed += 1
        comparison = "browser_one_decimal_rounding_v1"
        if self._state.get("machine_draft_comparison") != comparison:
            self._state["machine_draft_comparison"] = comparison
            changed += 1
        if changed:
            self._state["provenance_reconciled_at"] = _utc_now()
            _write_json_atomic(self.state_path, self._state, backup=True)
        return changed

    @_serialized_review
    def save_review(
        self,
        image_id: int,
        *,
        visibility: str,
        bbox: list[float] | None,
        source_annotation_id: int | None = None,
        reinclude_excluded: bool = False,
        spare_balls: list[list[float]] | None = None,
        play_state: str | None = None,
        ball_context: str | None = None,
    ) -> dict[str, Any]:
        if (not isinstance(image_id, int) or isinstance(image_id, bool)
                or image_id not in self._images):
            raise KeyError(f"Unknown image ID {image_id}")
        if str(image_id) in self._state.get("exclusions", {}) and reinclude_excluded is not True:
            raise ValueError("Frame is excluded; reload the page before replacing its decision")
        review = self._validate_review(
            image_id,
            {
                "visibility": visibility,
                "bbox": bbox,
                "source_annotation_id": source_annotation_id,
                "spare_balls": (
                    spare_balls if spare_balls is not None
                    else self._state["reviews"].get(str(image_id), {}).get("spare_balls", [])
                ),
                "play_state": (
                    play_state if play_state is not None
                    else self._state["reviews"].get(str(image_id), {}).get("play_state", "unknown")
                ),
                "ball_context": (
                    ball_context if ball_context is not None
                    else self._state["reviews"].get(str(image_id), {}).get("ball_context", "unknown")
                ),
            },
        )
        review_source = self._machine_review_source(image_id, review)
        if review_source is not None:
            review["review_source"] = review_source
        review["reviewed_at"] = _utc_now()
        self._state.setdefault("exclusions", {}).pop(str(image_id), None)
        self._state["reviews"][str(image_id)] = review
        self._state["updated_at"] = review["reviewed_at"]
        _write_json_atomic(self.state_path, self._state, backup=True)
        return review

    @_serialized_review
    def exclude_frame(self, image_id: int, *, reason: str) -> dict[str, str]:
        """Resolve a non-eligible frame without inventing a ball-absence label."""
        if (not isinstance(image_id, int) or isinstance(image_id, bool)
                or image_id not in self._images):
            raise KeyError(f"Unknown image ID {image_id}")
        if reason not in {"no_active_match_ball", "not_match_play", "unusable_frame"}:
            raise ValueError("Choose a supported exclusion reason")
        exclusion = {"reason": reason, "excluded_at": _utc_now()}
        self._state["reviews"].pop(str(image_id), None)
        self._state.setdefault("exclusions", {})[str(image_id)] = exclusion
        self._state["updated_at"] = exclusion["excluded_at"]
        _write_json_atomic(self.state_path, self._state, backup=True)
        return exclusion

    @_serialized_review
    def save_out_of_frame_range(self, start_id: int, end_id: int) -> dict[str, int]:
        """Save a user-confirmed off-camera interval without overwriting decisions.

        This is intentionally limited to five seconds at 60 fps. The caller must
        inspect the interval and explicitly confirm that the active ball remains
        outside the camera picture, not merely outside the pitch.
        """
        if any(not isinstance(value, int) or isinstance(value, bool) for value in (start_id, end_id)):
            raise ValueError("Range endpoints must be image IDs")
        if end_id < start_id or end_id - start_id + 1 > 300:
            raise ValueError("Choose a forward range of at most 300 frames")
        ids = list(range(start_id, end_id + 1))
        if any(image_id not in self._images for image_id in ids):
            raise ValueError("Every frame in the range must exist in this batch")
        if any(str(image_id) in self._state["reviews"] or
               str(image_id) in self._state.get("exclusions", {}) for image_id in ids):
            raise ValueError("The range contains a saved decision; nothing was changed")
        if any(image_id in self._drafts for image_id in ids):
            raise ValueError("The range contains a ball draft; review those frames individually")
        timestamp = _utc_now()
        for image_id in ids:
            self._state["reviews"][str(image_id)] = {
                "visibility": "out_of_frame",
                "bbox": None,
                "source_annotation_id": None,
                "review_source": "user_confirmed_temporal_range",
                "reviewed_at": timestamp,
                "range_start_image_id": start_id,
                "range_end_image_id": end_id,
            }
        self._state["updated_at"] = timestamp
        _write_json_atomic(self.state_path, self._state, backup=True)
        return {"start_id": start_id, "end_id": end_id, "saved": len(ids)}

    def image_path(self, image_id: int) -> Path:
        if (not isinstance(image_id, int) or isinstance(image_id, bool)
                or image_id not in self._images):
            raise KeyError(f"Unknown image ID {image_id}")
        path = (self.images_dir / str(self._images[image_id]["file_name"])).resolve()
        if path.parent != self.images_dir:
            raise ValueError("Unsafe image path in annotation batch")
        return path

    @_serialized_review
    def progress(self) -> dict[str, int | bool]:
        total = len(self._images)
        reviewed = len(self._state["reviews"])
        excluded = len(self._state.get("exclusions", {}))
        visible = sum(
            review["visibility"] in BALL_VISIBLE_STATES
            for review in self._state["reviews"].values()
        )
        return {
            "reviewed": reviewed,
            "excluded": excluded,
            "total": total,
            "remaining": total - reviewed - excluded,
            "visible": visible,
            "not_visible": reviewed - visible,
            "can_finalize": reviewed + excluded == total,
        }

    @_serialized_review
    def session_payload(self) -> dict[str, Any]:
        items = []
        for image_id in sorted(self._images):
            image = self._images[image_id]
            items.append(
                {
                    "image": {
                        key: image.get(key)
                        for key in (
                            "id",
                            "file_name",
                            "width",
                            "height",
                            "source_frame_index",
                            "source_timestamp_seconds",
                        )
                    },
                    "proposals": [
                        {
                            "id": int(proposal["id"]),
                            "bbox": [float(value) for value in proposal["bbox"]],
                            "score": float(proposal.get("score", 0.0)),
                        }
                        for proposal in self._proposals.get(image_id, [])
                    ],
                    "review": self._state["reviews"].get(str(image_id)),
                    "excluded": self._state.get("exclusions", {}).get(str(image_id)),
                    "machine_draft": (
                        {
                            **self._drafts[image_id],
                            "guidance": _machine_draft_guidance(self._drafts[image_id]),
                        }
                        if image_id in self._drafts
                        else None
                    ),
                }
            )
        return {
            "batch": self.batch_dir.name,
            "source_annotations_sha256": self._source_sha256,
            "machine_drafts_sha256": self._drafts_sha256,
            "machine_drafts": {
                "available": len(self._drafts),
                "total": len(self._images),
                "complete": len(self._drafts) == len(self._images),
            },
            "visibility_states": [*BALL_VISIBLE_STATES, *BALL_NOT_VISIBLE_STATES],
            "visible_states": list(BALL_VISIBLE_STATES),
            "not_visible_states": list(BALL_NOT_VISIBLE_STATES),
            "progress": self.progress(),
            "items": items,
        }

    @_serialized_review
    def finalize(self, output_path: str | Path | None = None) -> dict[str, Any]:
        progress = self.progress()
        if not progress["can_finalize"]:
            raise ValueError(
                f"Review is incomplete: {progress['remaining']} images still need a decision"
            )
        self._reconcile_machine_review_sources()
        target = (
            Path(output_path).expanduser().resolve()
            if output_path is not None
            else self.batch_dir / "annotations.reviewed.coco.json"
        )
        data = copy.deepcopy(self._source)
        annotations: list[dict[str, Any]] = []
        reviewed_images = []
        for image in data["images"]:
            image_id = int(image["id"])
            if str(image_id) in self._state.get("exclusions", {}):
                continue
            review = self._state["reviews"][str(image_id)]
            image["ball_visibility"] = review["visibility"]
            image["review_status"] = "reviewed"
            image["spare_balls"] = review.get("spare_balls", [])
            image["play_state"] = review.get("play_state", "unknown")
            image["ball_context"] = review.get("ball_context", "unknown")
            review_source = review.get("review_source")
            if review_source is None:
                review_source = (
                    "accepted_or_adjusted_proposal"
                    if review.get("source_annotation_id") is not None
                    else "manual_box"
                )
            image["review_source"] = review_source
            reviewed_images.append(image)
            if review["visibility"] in BALL_VISIBLE_STATES:
                bbox = review["bbox"]
                annotation = {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": bbox,
                    "area": round(float(bbox[2] * bbox[3]), 3),
                    "iscrowd": 0,
                    "review_source": review_source,
                }
                if review_source in {
                    "accepted_machine_draft",
                    "corrected_machine_draft",
                }:
                    annotation["box_source"] = (
                        "accepted_or_adjusted_proposal"
                        if review.get("source_annotation_id") is not None
                        else (
                            "machine_draft_box"
                            if review_source == "accepted_machine_draft"
                            else "manual_box"
                        )
                    )
                annotations.append(annotation)
        data["images"] = reviewed_images
        if not reviewed_images:
            raise ValueError("Every frame was excluded; there is no reviewed dataset to export")
        data["annotations"] = annotations
        # Separate physical-object labels from active-match-ball targets. A frame
        # with a spare is not a generic ball-detector negative.
        data["spare_ball_annotations"] = [
            {"image_id": im["id"], "bbox": box, "role": "spare_ball"}
            for im in reviewed_images for box in im.get("spare_balls", [])
        ]
        info = data.setdefault("info", {})
        if data["spare_ball_annotations"]:
            info["annotation_kind"] = "active_ball_identity_review"
            info["generic_detector_training_allowed"] = False
        info["annotation_status"] = "reviewed"
        info["reviewed_at"] = _utc_now()
        info["review_tool"] = "football-vision-ball-review-v1"
        info["excluded_frames"] = len(self._state.get("exclusions", {}))
        info["source_annotations_sha256"] = self._source_sha256
        if self._drafts_sha256 is not None:
            info["machine_drafts_sha256"] = self._drafts_sha256
            info["machine_draft_comparison"] = "browser_one_decimal_rounding_v1"
        info.pop("prelabel_threshold", None)

        temporary = target.with_suffix(target.suffix + ".validating")
        _write_json_atomic(temporary, data)
        try:
            summary = validate_coco_file(temporary, require_reviewed=True, task="ball")
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        if target.exists():
            shutil.copy2(target, target.with_suffix(target.suffix + ".bak"))
        temporary.replace(target)
        result = {
            "status": "reviewed",
            "annotation_file": str(target),
            "source_annotation_file": str(self.annotation_path),
            "source_annotations_sha256": self._source_sha256,
            "completed_at": info["reviewed_at"],
            **summary,
        }
        _write_json_atomic(
            self.batch_dir / "reviewed-batch-manifest.json", result, backup=True
        )
        return result
