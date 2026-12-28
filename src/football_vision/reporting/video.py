from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Self

import cv2
import numpy as np
from trackers import CoordinatesTransformation, IdentityTransformation

from football_vision.common.schemas import Detection, VideoMetadata

LABEL_COLORS: dict[str, tuple[int, int, int]] = {
    "player": (40, 220, 40),
    "ball": (255, 0, 255),
    "goalkeeper": (0, 190, 255),
    "referee": (220, 220, 220),
    "demo-object": (255, 120, 30),
}

BALL_COLOR = LABEL_COLORS["ball"]

TEAM_COLORS: dict[str, tuple[int, int, int]] = {
    "team_light": (255, 240, 40),
    "team_green": (40, 220, 40),
    "white": (255, 240, 40),
    "green": (40, 220, 40),
    "yellow": (0, 230, 255),
    "Tottenham": (255, 255, 255),
    "Watford": (0, 220, 255),
    "France": (255, 110, 30),
    "United States": (255, 255, 255),
    "unknown": (160, 160, 160),
}


def _track_color(track_id: int) -> tuple[int, int, int]:
    return (
        60 + (track_id * 47) % 196,
        60 + (track_id * 83) % 196,
        60 + (track_id * 131) % 196,
    )


def ball_status_text(detections: list[Detection]) -> str:
    balls = [item for item in detections if item.label == "ball"
             and item.field_filter_accepted and item.participant_status != "off_field"]
    if not balls:
        return "BALL: NOT DETECTED"
    if len(balls) > 1:
        return "BALL: MULTIPLE CANDIDATES"
    if balls[0].detection_id.startswith("manual-active-"):
        return "BALL: SELECTED BY YOU"
    if balls[0].detection_id.startswith("assistant-active-"):
        return "BALL: AI DRAFT - VERIFY"
    if balls[0].detection_id.startswith("recovery-"):
        return "BALL: DETECTED IN ZOOM PASS"
    return "BALL: DETECTED"


def draw_ball_status(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Explain marker absence without claiming occlusion or drawing a guess."""
    rendered = frame.copy()
    text = ball_status_text(detections)
    scale = max(0.25, min(0.55, frame.shape[1] / 2400))
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = 10, max(height + 8, frame.shape[0] - 14)
    color = (0, 190, 255) if text != "BALL: DETECTED" else BALL_COLOR
    cv2.rectangle(rendered, (x - 5, y - height - 6),
                  (x + width + 5, y + baseline + 4), (24, 24, 24), -1)
    cv2.putText(rendered, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 1, cv2.LINE_AA)
    return rendered


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    *,
    show_confidence: bool = True,
) -> np.ndarray:
    rendered = frame.copy()
    for detection in detections:
        if not detection.field_filter_accepted or detection.participant_status == "off_field":
            continue
        box = detection.bbox
        if detection.label == "ball":
            color = BALL_COLOR
        elif detection.role == "goalkeeper":
            color = LABEL_COLORS["goalkeeper"]
        elif detection.team_label != "unknown":
            color = TEAM_COLORS.get(detection.team_label, LABEL_COLORS["player"])
        elif detection.label == "player":
            # Random per-track colors can accidentally look like a real team color.
            # Unknown participants stay neutral; the printed ID still distinguishes them.
            color = TEAM_COLORS["unknown"]
        else:
            color = LABEL_COLORS.get(detection.label, (255, 0, 255))
        start = (round(box.x1), round(box.y1))
        end = (round(box.x2), round(box.y2))
        if detection.label == "ball":
            center = (
                round((box.x1 + box.x2) / 2),
                round((box.y1 + box.y2) / 2),
            )
            radius = max(7, round(max(box.width, box.height) / 2) + 3)
            cv2.circle(rendered, center, radius + 2, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(rendered, center, radius, color, 2, cv2.LINE_AA)
            cv2.drawMarker(
                rendered,
                center,
                color,
                markerType=cv2.MARKER_CROSS,
                markerSize=radius * 3,
                thickness=2,
                line_type=cv2.LINE_AA,
            )
        else:
            cv2.rectangle(rendered, start, end, color, 2)
        text = detection.role if detection.role != "player" else detection.label
        if detection.team_label != "unknown":
            text += f" {detection.team_label}"
        if detection.track_id is not None:
            text += f" #{detection.track_id}"
        if show_confidence and not detection.detection_id.startswith(("manual-active-", "assistant-active-")):
            text += f" {detection.confidence:.2f}"
        text_origin = (start[0], max(start[1] - 7, 15))
        cv2.putText(
            rendered,
            text,
            text_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return rendered


class TrackTrailRenderer:
    def __init__(
        self,
        trail_length: int = 30,
        smoothing_alpha: float = 0.35,
        *,
        show_player_trails: bool = True,
        show_ball_trail: bool = True,
    ) -> None:
        self._trail_length = trail_length
        self._smoothing_alpha = smoothing_alpha
        self._show_player_trails = show_player_trails
        self._show_ball_trail = show_ball_trail
        self._history: dict[int, deque[tuple[float, tuple[float, float]]]] = defaultdict(
            lambda: deque(maxlen=self._trail_length)
        )
        self._ball_ids: set[int] = set()

    def reset(self) -> None:
        self._history.clear()
        self._ball_ids.clear()

    def draw(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        *,
        coord_transform: CoordinatesTransformation | None = None,
    ) -> np.ndarray:
        rendered = frame.copy()
        transform = coord_transform or IdentityTransformation()
        visible_ball_ids = {
            item.track_id for item in detections
            if item.label == "ball" and item.track_id is not None
            and item.field_filter_accepted and item.participant_status != "off_field"
        }
        # A missed processed frame is a real break, even at high frame rates.
        # The reserved ball ID alone does not imply continuous observation.
        for track_id in self._ball_ids - visible_ball_ids:
            self._history.pop(track_id, None)
        self._ball_ids = visible_ball_ids
        for detection in detections:
            if not detection.field_filter_accepted or detection.participant_status == "off_field":
                # A rejected participant may still be kept internally by the tracker.
                # Do not join its pre-exit trail to a later visible re-entry.
                if detection.track_id is not None:
                    self._history.pop(detection.track_id, None)
                continue
            if detection.track_id is None:
                continue
            if detection.label == "ball" and not self._show_ball_trail:
                continue
            if detection.label != "ball" and not self._show_player_trails:
                continue
            point = (
                round((detection.bbox.x1 + detection.bbox.x2) / 2),
                round(
                    (detection.bbox.y1 + detection.bbox.y2) / 2
                    if detection.label == "ball"
                    else detection.bbox.y2
                ),
            )
            trail = self._history[detection.track_id]
            if detection.label == "ball":
                while trail and detection.timestamp_seconds - trail[0][0] > 0.4:
                    trail.popleft()
            maximum_gap = 0.16 if detection.label == "ball" else 0.35
            if trail and not 0 < detection.timestamp_seconds - trail[-1][0] <= maximum_gap:
                trail.clear()
            world_point = transform.rel_to_abs(
                np.asarray([point], dtype=np.float64)
            )[0]
            if not np.isfinite(world_point).all():
                trail.clear()
                continue
            if trail:
                previous_point = np.asarray(trail[-1][1], dtype=np.float64)
                if (
                    detection.label == "ball"
                    and np.linalg.norm(world_point - previous_point)
                    > 0.08 * np.hypot(frame.shape[1], frame.shape[0])
                ):
                    trail.clear()
                previous_point = (
                    np.asarray(trail[-1][1], dtype=np.float64)
                    if trail
                    else world_point
                )
                if detection.label != "ball":
                    world_point = (
                        self._smoothing_alpha * world_point
                        + (1.0 - self._smoothing_alpha) * previous_point
                    )
            trail.append(
                (detection.timestamp_seconds, (float(world_point[0]), float(world_point[1])))
            )
            if len(trail) > 1:
                world_points = np.asarray([item[1] for item in trail], dtype=np.float64)
                frame_points = transform.abs_to_rel(world_points)
                height, width = frame.shape[:2]
                valid = (
                    np.isfinite(frame_points).all(axis=1)
                    & (frame_points[:, 0] >= 0)
                    & (frame_points[:, 0] < width)
                    & (frame_points[:, 1] >= 0)
                    & (frame_points[:, 1] < height)
                )
                # A missing/offscreen projection splits the visible trail. Removing
                # it and joining its neighbours would invent a chord across the pitch.
                visible_indices = np.flatnonzero(valid)
                discontinuity = np.diff(visible_indices) > 1
                if detection.label == "ball":
                    # A bad camera projection must not draw a long pitch-crossing
                    # segment, even when both endpoints happen to be on screen.
                    discontinuity |= np.linalg.norm(
                        np.diff(frame_points[visible_indices], axis=0), axis=1
                    ) > 0.08 * np.hypot(width, height)
                gaps = np.flatnonzero(discontinuity) + 1
                segments = [
                    frame_points[indices]
                    for indices in np.split(visible_indices, gaps)
                    if len(indices) > 1
                ]
            else:
                segments = []
            if segments:
                trail_color = (
                    BALL_COLOR
                    if detection.label == "ball"
                    else _track_color(detection.track_id)
                )
                cv2.polylines(
                    rendered,
                    [segment.astype(np.int32) for segment in segments],
                    isClosed=False,
                    color=trail_color,
                    thickness=3 if detection.label == "ball" else 2,
                    lineType=cv2.LINE_AA,
                )
            point_color = (
                BALL_COLOR
                if detection.label == "ball"
                else _track_color(detection.track_id)
            )
            cv2.circle(rendered, point, 4 if detection.label == "ball" else 3, point_color, -1)
        return rendered


class AnnotatedVideoWriter:
    def __init__(self, output_path: Path, metadata: VideoMetadata, every_n_frames: int) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_fps = metadata.fps / every_n_frames
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(
            str(output_path), fourcc, output_fps, (metadata.width, metadata.height)
        )
        if not self._writer.isOpened():
            self._writer.release()
            raise RuntimeError(f"Could not create annotated video: {output_path}")

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def close(self) -> None:
        self._writer.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
