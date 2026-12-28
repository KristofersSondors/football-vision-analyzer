from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from football_vision.common.config import FieldFilterConfig
from football_vision.common.schemas import Detection, VideoMetadata


@dataclass(frozen=True, slots=True)
class PitchColorProfile:
    """Whole-video estimate used by the frame-aware pitch filter."""

    hue_center: int
    hue_low: int
    hue_high: int
    saturation_min: int
    value_min: int
    scanned_samples: int
    requested_samples: int
    broad_turf_fraction_mean: float

    def to_dict(self) -> dict[str, int | float | str]:
        return {
            "schema_version": "1.0",
            "method": "uniform-whole-video-pitch-color-v1",
            **asdict(self),
        }


@dataclass(frozen=True, slots=True)
class _ObliqueBoundaryCandidate:
    slope: float
    intercept: float
    score: float
    support: float
    length: float
    side: str
    outside_turf: float


def _resize_to_width(frame: np.ndarray, width: int) -> np.ndarray:
    if frame.shape[1] == width:
        return frame
    height = max(1, round(frame.shape[0] * width / frame.shape[1]))
    interpolation = cv2.INTER_AREA if width < frame.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(frame, (width, height), interpolation=interpolation)


def fit_pitch_color_profile(
    video_path: str | Path,
    metadata: VideoMetadata,
    config: FieldFilterConfig,
) -> PitchColorProfile:
    """Learn the dominant turf hue from samples spread across the complete video."""

    source = Path(video_path).expanduser().resolve()
    requested = min(
        config.prepass_maximum_samples,
        max(1, math.ceil(metadata.duration_seconds * config.prepass_fps)),
        metadata.frame_count,
    )
    sample_indices = np.unique(
        np.linspace(0, metadata.frame_count - 1, num=requested, dtype=np.int64)
    )
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open video for pitch-color calibration: {source}")

    histogram = np.zeros(180, dtype=np.float64)
    turf_fractions: list[float] = []
    scanned = 0
    calibration_width = min(480, config.analysis_width, metadata.width)
    try:
        for frame_index in sample_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = capture.read()
            if not ok:
                continue
            hsv = cv2.cvtColor(
                _resize_to_width(frame, calibration_width), cv2.COLOR_BGR2HSV
            )
            hue, saturation, value = cv2.split(hsv)
            eligible = (
                (hue >= config.hue_search_min)
                & (hue <= config.hue_search_max)
                & (saturation >= max(25, config.saturation_min - 10))
                & (value >= max(25, config.value_min - 25))
            )
            eligible_hues = hue[eligible]
            if eligible_hues.size < 100:
                continue
            frame_histogram = np.bincount(eligible_hues, minlength=180).astype(np.float64)
            histogram += frame_histogram / frame_histogram.sum()
            turf_fractions.append(float(np.mean(eligible)))
            scanned += 1
    finally:
        capture.release()

    if scanned == 0 or float(histogram.sum()) == 0.0:
        raise RuntimeError("Pitch-color calibration found no usable turf-colored pixels")

    smoothing_kernel = np.asarray([1, 2, 3, 4, 5, 4, 3, 2, 1], dtype=np.float64)
    smoothed = np.convolve(histogram, smoothing_kernel / smoothing_kernel.sum(), mode="same")
    search = smoothed[config.hue_search_min : config.hue_search_max + 1]
    hue_center = int(np.argmax(search) + config.hue_search_min)
    return PitchColorProfile(
        hue_center=hue_center,
        hue_low=max(0, hue_center - config.hue_radius),
        hue_high=min(179, hue_center + config.hue_radius),
        saturation_min=config.saturation_min,
        value_min=config.value_min,
        scanned_samples=scanned,
        requested_samples=len(sample_indices),
        broad_turf_fraction_mean=float(np.mean(turf_fractions)),
    )


def _detection_point(detection: Detection) -> tuple[float, float]:
    center_x = float((detection.bbox.x1 + detection.bbox.x2) / 2)
    if detection.label == "ball":
        return center_x, float((detection.bbox.y1 + detection.bbox.y2) / 2)
    return center_x, float(detection.bbox.y2)


class PitchRegionFilter:
    """Classify detections using the estimated foot point and a fixed pitch polygon."""

    name = "manual-normalized-polygon-v1"

    def __init__(self, config: FieldFilterConfig, *, width: int, height: int) -> None:
        self._config = config
        self._polygon = np.asarray(
            [[point[0] * width, point[1] * height] for point in config.normalized_polygon],
            dtype=np.float32,
        )

    def partition(
        self,
        detections: list[Detection],
        *,
        frame: np.ndarray | None = None,
        timestamp_seconds: float | None = None,
    ) -> tuple[list[Detection], list[Detection]]:
        del frame, timestamp_seconds
        accepted: list[Detection] = []
        rejected: list[Detection] = []
        for detection in detections:
            distance = cv2.pointPolygonTest(
                self._polygon, _detection_point(detection), measureDist=True
            )
            if distance > self._config.boundary_margin_pixels:
                status = "on_field"
            elif distance < -self._config.boundary_margin_pixels:
                status = "off_field"
            else:
                status = "uncertain"
            classified = replace(detection, participant_status=status)
            if status == "off_field" or (
                status == "uncertain"
                and not self._config.include_uncertain
                and detection.label != "ball"
            ):
                rejected.append(classified)
            else:
                accepted.append(classified)
        return accepted, rejected


class DynamicPitchRegionFilter:
    """Frame-aware turf filter with optional touchline refinement and bounded carry."""

    name = "whole-video-turf-plus-dynamic-touchline-v2"

    def __init__(
        self,
        config: FieldFilterConfig,
        profile: PitchColorProfile,
        *,
        width: int,
        height: int,
        fps: float,
    ) -> None:
        self._config = config
        self._profile = profile
        self._width = width
        self._height = height
        self._fps = fps
        self._manual_fallback = (
            PitchRegionFilter(config, width=width, height=height)
            if config.strategy == "hybrid"
            else None
        )
        self._last_hull: np.ndarray | None = None
        self._last_line: tuple[float, float] | None = None
        self._held_frames = 0
        self._maximum_hold_frames = max(0, round(config.hold_last_seconds * fps))
        self._statistics: dict[str, int] = {
            "frames": 0,
            "direct_surface_frames": 0,
            "direct_touchline_frames": 0,
            "surface_only_frames": 0,
            "carried_geometry_frames": 0,
            "manual_fallback_frames": 0,
            "uncertain_fallback_frames": 0,
            "invalid_surface_frames": 0,
            "missing_touchline_frames": 0,
            "near_touchline_frames": 0,
            "near_touchline_ball_rejections": 0,
        }
        self._last_diagnostic: dict[str, float | int | str | None] = {}

    def reset(self) -> None:
        """Discard geometry from a previous camera shot, retaining audit counters."""
        self._last_hull = None
        self._last_line = None
        self._held_frames = 0
        self._last_diagnostic = {"geometry_source": "reset"}

    def diagnostics(self) -> dict[str, object]:
        return {
            "method": self.name,
            "profile": self._profile.to_dict(),
            "counters": dict(self._statistics),
            "last_frame": dict(self._last_diagnostic),
        }

    def partition(
        self,
        detections: list[Detection],
        *,
        frame: np.ndarray | None = None,
        timestamp_seconds: float | None = None,
    ) -> tuple[list[Detection], list[Detection]]:
        del timestamp_seconds
        if frame is None:
            raise ValueError("Dynamic pitch filtering requires the current video frame")
        self._statistics["frames"] += 1
        geometry = self._frame_geometry(frame)
        if geometry is None:
            if self._manual_fallback is not None:
                self._statistics["manual_fallback_frames"] += 1
                return self._manual_fallback.partition(detections)
            self._statistics["uncertain_fallback_frames"] += 1
            return self._partition_all_uncertain(detections)

        hull, line, scale_x, scale_y, source = geometry
        near_line = (
            self._detect_near_touchline(frame, scale_x=scale_x)
            if self._config.near_touchline_ball_gate_enabled
            else None
        )
        if near_line is not None:
            self._statistics["near_touchline_frames"] += 1
        self._last_diagnostic["near_touchline_slope"] = (
            near_line[0] if near_line is not None else None
        )
        self._last_diagnostic["near_touchline_intercept"] = (
            near_line[1] if near_line is not None else None
        )
        if source == "direct_touchline":
            self._statistics["direct_surface_frames"] += 1
            self._statistics["direct_touchline_frames"] += 1
        elif source == "direct_surface":
            self._statistics["direct_surface_frames"] += 1
            self._statistics["surface_only_frames"] += 1
        elif source == "carried":
            self._statistics["carried_geometry_frames"] += 1

        accepted: list[Detection] = []
        rejected: list[Detection] = []
        boundary_margin = self._config.boundary_margin_pixels * scale_y
        participant_inset = self._config.touchline_inset_ratio * frame.shape[0] * scale_y
        if line is not None and abs(line[0]) >= 0.35:
            # The oblique detector already locates the painted outer separator. Keep its
            # causal inset tight. At the resized analysis resolution, 0.002 of source
            # height preserves edge players despite Hough quantization while still
            # excluding technical-area people on the outside half-plane.
            participant_inset = 0.002 * frame.shape[0] * scale_y
        for detection in detections:
            point_x, point_y = _detection_point(detection)
            point = (point_x * scale_x, point_y * scale_y)
            surface_distance = cv2.pointPolygonTest(hull, point, measureDist=True)
            surface_status = self._surface_status(surface_distance, boundary_margin)
            if line is None:
                # The current turf component still provides a useful moving image-space
                # boundary. A painted touchline is optional: it can be outside the frame,
                # hidden by perspective, or too oblique for the conservative line detector.
                line_status = "on_field"
            else:
                line_y = line[0] * point[0] + line[1]
                delta = point[1] - line_y
                line_status = self._touchline_status(
                    delta,
                    boundary_margin=boundary_margin,
                    participant_inset=participant_inset,
                    is_ball=detection.label == "ball",
                )
            status = self._combine_status(surface_status, line_status)
            if (
                detection.label == "ball"
                and near_line is not None
                and point[1] > near_line[0] * point[0] + near_line[1] + boundary_margin
            ):
                status = "off_field"
                self._statistics["near_touchline_ball_rejections"] += 1
            classified = replace(detection, participant_status=status)
            should_reject = status == "off_field" or (
                status == "uncertain"
                and not self._config.include_uncertain
                and detection.label != "ball"
            )
            (rejected if should_reject else accepted).append(classified)
        return accepted, rejected

    def _partition_all_uncertain(
        self, detections: list[Detection]
    ) -> tuple[list[Detection], list[Detection]]:
        # No image-space evidence means the filter cannot justify deleting a person.
        # Keep the observations for tracking/rendering while exposing their uncertainty
        # to downstream consumers. ``include_uncertain`` still controls detections near a
        # successfully estimated boundary, where there is actual evidence to apply it.
        classified = [replace(item, participant_status="uncertain") for item in detections]
        return classified, []

    @staticmethod
    def _surface_status(distance: float, boundary_margin: float) -> str:
        if distance > boundary_margin:
            return "on_field"
        if distance < -boundary_margin:
            return "off_field"
        return "uncertain"

    def _detect_near_touchline(
        self, frame: np.ndarray, *, scale_x: float
    ) -> tuple[float, float] | None:
        """Find a lower painted boundary with turf above and non-turf below.

        This is deliberately opt-in and fail-open. Internal pitch markings have
        turf on both sides; a lower stadium edge lacks enough turf above.
        """
        small = _resize_to_width(frame, round(frame.shape[1] * scale_x))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        hue_distance = np.abs(hue.astype(np.int16) - self._profile.hue_center)
        hue_distance = np.minimum(hue_distance, 180 - hue_distance)
        turf = (
            (hue_distance <= self._config.hue_radius)
            & (saturation >= self._config.saturation_min)
            & (value >= self._config.value_min)
        )
        near_turf = cv2.dilate(
            turf.astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
        )
        white = ((saturation <= 105) & (value >= 145)).astype(np.uint8) * 255
        white = cv2.bitwise_and(white, near_turf)
        height, width = white.shape
        lines = cv2.HoughLinesP(
            white,
            rho=1,
            theta=np.pi / 720,
            threshold=max(12, round(width * 0.035)),
            minLineLength=max(40, round(width * 0.18)),
            maxLineGap=max(10, round(width * 0.035)),
        )
        if lines is None:
            return None
        scored = []
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            if abs(x2 - x1) < width * 0.30:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if abs(slope) > 0.35:
                continue
            midpoint = (y1 + y2) / 2
            if not 0.62 * height <= midpoint <= 0.94 * height:
                continue
            intercept = y1 - slope * x1
            above, below = [], []
            for x in np.linspace(min(x1, x2), max(x1, x2), 32):
                line_y = slope * x + intercept
                for offset in (12, 24, 40):
                    px = round(x)
                    ay = round(line_y - offset)
                    by = round(line_y + offset)
                    if 0 <= ay < height and 0 <= by < height:
                        above.append(bool(turf[ay, px]))
                        below.append(bool(turf[by, px]))
            if not above:
                continue
            above_fraction = float(np.mean(above))
            below_fraction = float(np.mean(below))
            # Some pitches have a green runoff strip beyond the painted line.
            # A modest green fraction below does not make it an internal marking.
            if above_fraction < 0.65 or below_fraction > 0.85:
                continue
            scored.append((
                -(slope * width / 2 + intercept),
                (abs(x2 - x1) / width) * (above_fraction - below_fraction),
                float(slope), float(intercept),
            ))
        if not scored:
            return None
        _, _, slope, intercept = max(scored)
        return slope, intercept

    @staticmethod
    def _touchline_status(
        delta: float,
        *,
        boundary_margin: float,
        participant_inset: float,
        is_ball: bool,
    ) -> str:
        if is_ball:
            if delta < -max(1.0, boundary_margin):
                return "off_field"
            if delta <= boundary_margin:
                return "uncertain"
            return "on_field"
        if delta >= participant_inset:
            return "on_field"
        if delta >= participant_inset - boundary_margin:
            return "uncertain"
        return "off_field"

    @staticmethod
    def _combine_status(first: str, second: str) -> str:
        if "off_field" in {first, second}:
            return "off_field"
        if "uncertain" in {first, second}:
            return "uncertain"
        return "on_field"

    def _frame_geometry(
        self, frame: np.ndarray
    ) -> tuple[
        np.ndarray, tuple[float, float] | None, float, float, str
    ] | None:
        analysis_width = min(self._config.analysis_width, frame.shape[1])
        small = _resize_to_width(frame, analysis_width)
        scale_x = small.shape[1] / frame.shape[1]
        scale_y = small.shape[0] / frame.shape[0]
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        hue_distance = np.abs(hue.astype(np.int16) - self._profile.hue_center)
        hue_distance = np.minimum(hue_distance, 180 - hue_distance)
        raw_turf = (
            (hue_distance <= self._config.hue_radius)
            & (saturation >= self._config.saturation_min)
            & (value >= self._config.value_min)
        ).astype(np.uint8) * 255
        component, hull, component_fraction = self._largest_pitch_component(raw_turf)
        if component is None or hull is None:
            self._statistics["invalid_surface_frames"] += 1
            return self._carried_geometry(scale_x, scale_y, component_fraction)

        line, line_span, line_support = self._detect_far_touchline(
            hsv, raw_turf, component
        )
        if line is None:
            self._statistics["missing_touchline_frames"] += 1
            self._last_hull = hull
            self._last_line = None
            self._held_frames = 0
            self._last_diagnostic = {
                "geometry_source": "direct_surface",
                "component_fraction": component_fraction,
                "touchline_slope": None,
                "touchline_intercept": None,
                "touchline_span_fraction": 0.0,
                "green_below_support": 0.0,
            }
            return hull, None, scale_x, scale_y, "direct_surface"

        if (
            self._last_line is not None
            and abs(line[0]) < 0.35
            and abs(self._last_line[0]) < 0.35
        ):
            smoothing = 0.35
            line = (
                self._last_line[0] * (1.0 - smoothing) + line[0] * smoothing,
                self._last_line[1] * (1.0 - smoothing) + line[1] * smoothing,
            )
        self._last_hull = hull
        self._last_line = line
        self._held_frames = 0
        self._last_diagnostic = {
            "geometry_source": "direct_touchline",
            "component_fraction": component_fraction,
            "touchline_slope": line[0],
            "touchline_intercept": line[1],
            "touchline_span_fraction": line_span,
            "green_below_support": line_support,
        }
        return hull, line, scale_x, scale_y, "direct_touchline"

    def _carried_geometry(
        self, scale_x: float, scale_y: float, component_fraction: float
    ) -> tuple[
        np.ndarray, tuple[float, float] | None, float, float, str
    ] | None:
        if (
            self._last_hull is None
            or self._held_frames >= self._maximum_hold_frames
        ):
            self._last_diagnostic = {
                "geometry_source": "unavailable",
                "component_fraction": component_fraction,
                "touchline_slope": None,
                "touchline_intercept": None,
                "touchline_span_fraction": 0.0,
                "green_below_support": 0.0,
            }
            return None
        self._held_frames += 1
        # Carry the slowly changing surface hull, but never extrapolate a painted-line
        # hypothesis into a frame where it was not observed. Camera pans can otherwise
        # turn a once-correct diagonal into an interior player-cutting boundary.
        self._last_line = None
        self._last_diagnostic = {
            "geometry_source": "carried",
            "component_fraction": component_fraction,
            "touchline_slope": None,
            "touchline_intercept": None,
            "touchline_span_fraction": 0.0,
            "green_below_support": 0.0,
        }
        return self._last_hull, None, scale_x, scale_y, "carried"

    def _largest_pitch_component(
        self, raw_turf: np.ndarray
    ) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        close_size = max(3, round(raw_turf.shape[1] / 120))
        close_size += 1 - close_size % 2
        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_size, close_size)
        )
        opened = cv2.morphologyEx(raw_turf, cv2.MORPH_CLOSE, close_kernel)
        opened = cv2.morphologyEx(
            opened,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        )
        labels_count, labels, statistics, _ = cv2.connectedComponentsWithStats(opened)
        if labels_count <= 1:
            return None, None, 0.0
        largest_label = 1 + int(np.argmax(statistics[1:, cv2.CC_STAT_AREA]))
        area = int(statistics[largest_label, cv2.CC_STAT_AREA])
        fraction = area / float(raw_turf.shape[0] * raw_turf.shape[1])
        # A tactical camera can legitimately show almost nothing but turf. Rejecting a
        # component merely because it exceeds ``maximum_component_fraction`` made those
        # frames fall back to a broad manual polygon. The lower bound still guards against
        # small green objects being mistaken for the pitch; a large connected component is
        # itself strong evidence of a close or high-angle pitch view.
        if fraction < self._config.minimum_component_fraction:
            return None, None, fraction
        component = (labels == largest_label).astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None, None, fraction
        hull = cv2.convexHull(max(contours, key=cv2.contourArea)).astype(np.float32)
        cv2.drawContours(component, [hull.astype(np.int32)], -1, 255, thickness=-1)
        return component, hull, fraction

    def _detect_far_touchline(
        self,
        hsv: np.ndarray,
        raw_turf: np.ndarray,
        component: np.ndarray,
    ) -> tuple[tuple[float, float] | None, float, float]:
        _, saturation, value = cv2.split(hsv)
        white = ((saturation <= 90) & (value >= 135)).astype(np.uint8) * 255
        near_turf = cv2.dilate(
            component,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        )
        white = cv2.bitwise_and(white, near_turf)
        width = white.shape[1]
        height = white.shape[0]
        lines = cv2.HoughLinesP(
            white,
            rho=1,
            theta=np.pi / 720,
            threshold=max(8, round(width * 0.0365)),
            minLineLength=max(20, round(width * 0.10)),
            maxLineGap=max(4, round(width * 0.03)),
        )
        if lines is None:
            return self._detect_oblique_outer_boundary(hsv)

        candidates: list[dict[str, float]] = []
        for raw_line in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = (float(item) for item in raw_line)
            if abs(x2 - x1) < 1.0:
                continue
            slope = (y2 - y1) / (x2 - x1)
            midpoint_y = (y1 + y2) / 2.0
            if not -0.05 <= slope <= 0.20:
                continue
            if not 0.25 * height <= midpoint_y <= 0.48 * height:
                continue
            intercept = y1 - slope * x1
            support = self._green_below_support(
                raw_turf, slope, intercept, min(x1, x2), max(x1, x2)
            )
            if support < 0.75:
                continue
            candidates.append(
                {
                    "x1": min(x1, x2),
                    "x2": max(x1, x2),
                    "slope": slope,
                    "intercept": intercept,
                    "support": support,
                }
            )
        if not candidates:
            return self._detect_oblique_outer_boundary(hsv)

        tolerance = max(3.0, width * 10.0 / 960.0)
        clusters: list[list[dict[str, float]]] = []
        for candidate in sorted(candidates, key=lambda item: item["intercept"]):
            for cluster in clusters:
                center = float(np.mean([item["intercept"] for item in cluster]))
                if abs(candidate["intercept"] - center) <= tolerance:
                    cluster.append(candidate)
                    break
            else:
                clusters.append([candidate])

        viable: list[tuple[float, float, float, float, float]] = []
        for cluster in clusters:
            span = self._covered_span(
                [(item["x1"], item["x2"]) for item in cluster]
            )
            span_fraction = span / width
            if span_fraction < 0.18:
                continue
            xs: list[float] = []
            ys: list[float] = []
            for item in cluster:
                xs.extend([item["x1"], item["x2"]])
                ys.extend(
                    [
                        item["slope"] * item["x1"] + item["intercept"],
                        item["slope"] * item["x2"] + item["intercept"],
                    ]
                )
            slope, intercept = np.polyfit(xs, ys, 1)
            support = float(np.mean([item["support"] for item in cluster]))
            score = span_fraction + 0.20 * support
            if self._last_line is not None:
                previous_midpoint = self._last_line[0] * width / 2 + self._last_line[1]
                midpoint = float(slope) * width / 2 + float(intercept)
                score -= min(0.5, abs(midpoint - previous_midpoint) / (0.15 * height))
            viable.append((score, float(slope), float(intercept), support, span_fraction))
        if not viable:
            return self._detect_oblique_outer_boundary(hsv)
        _, slope, intercept, support, span_fraction = max(viable, key=lambda item: item[0])
        return (slope, intercept), span_fraction, support

    def _detect_oblique_outer_boundary(
        self, hsv: np.ndarray
    ) -> tuple[tuple[float, float] | None, float, float]:
        """Find a steep painted boundary only when image geometry supports it.

        High tactical cameras often show the outer pitch boundary running from the
        top edge to a side edge. Internal box markings can have the same slope, so a
        line is accepted only when the lower half-plane is turf and the triangular
        upper/outside region contains a mixed, bounded amount of turf. An all-turf
        outside region is an internal marking; an almost turf-free one is usually an
        advertising-board or stadium edge. No temporal hypothesis is used here.
        """

        hue, saturation, value = cv2.split(hsv)
        hue_distance = np.abs(hue.astype(np.int16) - self._profile.hue_center)
        hue_distance = np.minimum(hue_distance, 180 - hue_distance)
        turf = (
            (hue_distance <= max(14, self._config.hue_radius))
            & (saturation >= max(0, self._config.saturation_min - 10))
            & (value >= max(0, self._config.value_min - 12))
        ).astype(np.uint8) * 255
        paint = ((saturation <= 105) & (value >= 135)).astype(np.uint8) * 255
        height, width = turf.shape
        reference_scale = width / 1280.0
        dilation_size = max(5, round(13 * reference_scale))
        dilation_size += 1 - dilation_size % 2
        near_turf = cv2.dilate(
            turf,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (dilation_size, dilation_size)
            ),
        )
        paint = cv2.bitwise_and(paint, near_turf)
        paint = cv2.morphologyEx(paint, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        edges = cv2.Canny(paint, 40, 120)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 1440,
            threshold=max(8, round(55 * reference_scale)),
            minLineLength=max(20, round(90 * reference_scale)),
            maxLineGap=max(4, round(35 * reference_scale)),
        )
        if lines is None:
            return None, 0.0, 0.0

        offset_scale = height / 720.0
        below_offsets = tuple(max(2, round(item * offset_scale)) for item in (10, 20, 35))
        minimum_dx = max(2.0, 10.0 * reference_scale)
        minimum_outside_pixels = max(
            50, round(500 * width * height / float(1280 * 720))
        )
        candidates: list[_ObliqueBoundaryCandidate] = []
        for raw_line in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = (float(item) for item in raw_line)
            dx = x2 - x1
            if abs(dx) < minimum_dx:
                continue
            slope = (y2 - y1) / dx
            if not 0.35 <= abs(slope) <= 1.8:
                continue
            intercept = y1 - slope * x1
            x_at_top = -intercept / slope
            y_left = intercept
            y_right = slope * width + intercept
            if slope < 0:
                side = "left"
                valid_border_geometry = (
                    0.03 * width <= x_at_top <= 0.70 * width
                    and 0.10 * height <= y_left <= 0.88 * height
                    and y_right < 0.15 * height
                )
            else:
                side = "right"
                valid_border_geometry = (
                    0.30 * width <= x_at_top <= 0.97 * width
                    and 0.10 * height <= y_right <= 0.88 * height
                    and y_left < 0.15 * height
                )
            if not valid_border_geometry:
                continue

            sample_values: list[bool] = []
            for x in np.linspace(
                max(0.0, min(x1, x2)), min(width - 1.0, max(x1, x2)), 48
            ):
                line_y = slope * x + intercept
                for offset in below_offsets:
                    px = round(x)
                    py = round(line_y + offset)
                    if 0 <= px < width and 0 <= py < height:
                        sample_values.append(bool(turf[py, px]))
            support = float(np.mean(sample_values)) if sample_values else 0.0
            if support < 0.65:
                continue

            outside_mask = np.zeros((height, width), dtype=np.uint8)
            if side == "left":
                triangle = np.asarray(
                    [[0, 0], [round(x_at_top), 0], [0, round(y_left)]],
                    dtype=np.int32,
                )
            else:
                triangle = np.asarray(
                    [
                        [round(x_at_top), 0],
                        [width - 1, 0],
                        [width - 1, round(y_right)],
                    ],
                    dtype=np.int32,
                )
            cv2.fillConvexPoly(outside_mask, triangle, 255)
            outside_pixels = outside_mask > 0
            if int(np.count_nonzero(outside_pixels)) < minimum_outside_pixels:
                continue
            outside_turf = float(np.mean(turf[outside_pixels] > 0))
            if not 0.10 <= outside_turf <= 0.80:
                continue

            length = math.hypot(x2 - x1, y2 - y1)
            border_span = min(1.0, length / (0.60 * math.hypot(width, height)))
            score = (
                2.0 * border_span
                + 1.2 * support
                + 1.5 * (1.0 - outside_turf)
            )
            candidates.append(
                _ObliqueBoundaryCandidate(
                    slope=slope,
                    intercept=intercept,
                    score=score,
                    support=support,
                    length=length,
                    side=side,
                    outside_turf=outside_turf,
                )
            )
        if not candidates:
            return None, 0.0, 0.0

        clusters: list[list[_ObliqueBoundaryCandidate]] = []
        for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
            top_x = -candidate.intercept / candidate.slope
            side_y = (
                candidate.intercept
                if candidate.side == "left"
                else candidate.slope * width + candidate.intercept
            )
            for cluster in clusters:
                reference = cluster[0]
                if candidate.side != reference.side:
                    continue
                reference_top_x = -reference.intercept / reference.slope
                reference_side_y = (
                    reference.intercept
                    if reference.side == "left"
                    else reference.slope * width + reference.intercept
                )
                endpoint_distance = math.hypot(
                    (top_x - reference_top_x) / width,
                    (side_y - reference_side_y) / height,
                )
                if endpoint_distance <= 0.055:
                    cluster.append(candidate)
                    break
            else:
                clusters.append([candidate])

        ranked: list[_ObliqueBoundaryCandidate] = []
        for cluster in clusters:
            weights = np.asarray([max(1.0, item.length) for item in cluster])
            slope = float(np.average([item.slope for item in cluster], weights=weights))
            intercept = float(
                np.average([item.intercept for item in cluster], weights=weights)
            )
            support = float(
                np.average([item.support for item in cluster], weights=weights)
            )
            outside_turf = float(
                np.average([item.outside_turf for item in cluster], weights=weights)
            )
            length = float(sum(item.length for item in cluster))
            coverage = min(1.0, length / math.hypot(width, height))
            visual_score = (
                1.6 * coverage
                + 1.2 * support
                + 0.08 * len(cluster)
                + 1.5 * (1.0 - outside_turf)
            )
            ranked.append(
                _ObliqueBoundaryCandidate(
                    slope=slope,
                    intercept=intercept,
                    score=visual_score + 3.0 * outside_turf,
                    support=support,
                    length=length,
                    side=cluster[0].side,
                    outside_turf=outside_turf,
                )
            )

        winners: list[_ObliqueBoundaryCandidate] = []
        for side in ("left", "right"):
            options = sorted(
                (item for item in ranked if item.side == side),
                key=lambda item: item.score,
                reverse=True,
            )
            if not options:
                continue
            # Separate, similarly plausible separators are ambiguous without player-track
            # anchors. Abstain instead of choosing an interior or stadium line.
            if len(options) > 1 and options[0].score - options[1].score < 0.20:
                continue
            winners.append(options[0])
        if len(winners) != 1:
            return None, 0.0, 0.0

        winner = winners[0]
        span_fraction = min(1.0, winner.length / math.hypot(width, height))
        return (winner.slope, winner.intercept), span_fraction, winner.support

    @staticmethod
    def _covered_span(intervals: list[tuple[float, float]]) -> float:
        merged: list[list[float]] = []
        for start, end in sorted(intervals):
            if not merged or start > merged[-1][1]:
                merged.append([start, end])
            else:
                merged[-1][1] = max(merged[-1][1], end)
        return sum(end - start for start, end in merged)

    @staticmethod
    def _green_below_support(
        raw_turf: np.ndarray,
        slope: float,
        intercept: float,
        start_x: float,
        end_x: float,
    ) -> float:
        xs = np.linspace(start_x, end_x, num=32)
        samples: list[bool] = []
        for x in xs:
            line_y = slope * x + intercept
            for offset in (3, 6, 9, 12):
                px = round(x)
                py = round(line_y + offset)
                if 0 <= px < raw_turf.shape[1] and 0 <= py < raw_turf.shape[0]:
                    samples.append(bool(raw_turf[py, px]))
        return float(np.mean(samples)) if samples else 0.0
