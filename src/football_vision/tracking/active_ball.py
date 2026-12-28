"""Human-directed ball tracking. Control points are not training annotations."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

from football_vision.common.config import BallTrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.ball import BallTracker


def validate_event(value: dict, *, width: int, height: int) -> dict:
    if not isinstance(value, dict) or value.get("action") not in {"select", "lost"}:
        raise ValueError("Choose a ball or mark it lost")
    author = value.get("author", "human")
    if author not in {"human", "assistant"}:
        raise ValueError("Control author must be human or assistant")
    provenance = {"author": "assistant"} if author == "assistant" else {}
    if value["action"] == "lost":
        if value.get("bbox") is not None:
            raise ValueError("A lost ball must not have a position")
        return {"action": "lost", "bbox": None, **provenance}
    box = value.get("bbox")
    if (not isinstance(box, list) or len(box) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)):
        raise ValueError("Select a finite ball box")
    x, y, w, h = box
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
        raise ValueError("Ball box must stay inside the source frame")
    if w * h > width * height * 0.01:
        raise ValueError("Box is too large for a football; draw a tighter box")
    return {"action": "select", "bbox": [float(v) for v in box], **provenance}


def load_controls(path: Path, *, source_sha256: str, width: int, height: int,
                  stride: int, frame_count: int) -> dict[int, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (payload.get("schema_version") != "1.0" or payload.get("kind") != "active-ball-controls"
            or payload.get("source_sha256") != source_sha256):
        raise ValueError("Ball controls do not match this video")
    if payload.get("width") != width or payload.get("height") != height:
        raise ValueError("Ball control dimensions differ from this video")
    events = payload.get("events")
    if not isinstance(events, dict):
        raise TypeError("Ball controls must contain events")
    result = {}
    for key, value in events.items():
        try:
            index = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid control frame") from exc
        if str(index) != key or not 0 <= index < frame_count or index % stride:
            raise ValueError("Control frame is outside the analyzed sampling interval")
        result[index] = validate_event(value, width=width, height=height)
    return result


class ActiveBallTracker:
    """Never auto-start or auto-restart a user-selected target after track expiry."""
    def __init__(self, config: BallTrackingConfig, *, frame_width: int, frame_height: int,
                 events: dict[int, dict], fps: float):
        self.config = replace(
            config, maximum_distance_ratio=min(config.maximum_distance_ratio, 0.02),
            challenger_recovery_enabled=False,
            require_explicit_reselection_after_loss=True,
            occlusion_continuation_enabled=True,
        )
        self.tracker = BallTracker(self.config, frame_width=frame_width, frame_height=frame_height)
        self.events = events
        self.fps = fps
        self.last_observed = None
        self.status = "select_required"

    @property
    def name(self):
        return "human-directed-ball-v1"

    def reset(self):
        self.tracker.reset()
        self.last_observed = None
        self.status = "select_required"

    def update(self, detections, *, timestamp_seconds, participant_detections=None,
               allowed_start_ids=None, allowed_tracking_ids=None, spare_ball_boxes=None):
        index = round(timestamp_seconds * self.fps)
        event = self.events.get(index)
        if event:
            self.reset()
            if event["action"] == "lost":
                self.status = "lost"
                return []
            x, y, w, h = event["bbox"]
            self.tracker.seed_target(BoundingBox(x, y, x + w, y + h),
                                     timestamp_seconds=timestamp_seconds)
            self.last_observed = timestamp_seconds
            assistant = event.get("author") == "assistant"
            self.status = "assistant_selection" if assistant else "manual_selection"
            prefix = "assistant" if assistant else "manual"
            return [Detection(f"{prefix}-active-f{index:08d}", index, timestamp_seconds,
                              self.config.label, 1.0, BoundingBox(x, y, x + w, y + h),
                              track_id=self.config.track_id_offset, role="ball")]
        if self.last_observed is None:
            return []
        gap = timestamp_seconds - self.last_observed
        if gap <= 0 or gap > self.config.maximum_gap_seconds:
            self.reset()
            self.status = "lost"
            return []
        result = self.tracker.update(detections, timestamp_seconds=timestamp_seconds,
                                     participant_detections=participant_detections,
                                     allowed_start_ids=allowed_start_ids,
                                     allowed_tracking_ids=allowed_tracking_ids,
                                     spare_ball_boxes=spare_ball_boxes)
        if result:
            self.last_observed = timestamp_seconds
            self.status = "tracked"
        else:
            self.status = "temporarily_missing"
        return result
