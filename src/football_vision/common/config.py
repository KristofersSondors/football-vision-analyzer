from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import UnionType
from typing import Any, get_args, get_origin, get_type_hints


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    backend: str = "rfdetr"
    model_size: str = "small"
    checkpoint_path: str | None = None
    expected_class_names: list[str] = field(default_factory=list)
    inference_resolution: int | None = None
    threshold: float = 0.35
    class_map: dict[int, str] = field(default_factory=lambda: {1: "player"})
    class_thresholds: dict[int, float] = field(default_factory=dict)
    nms_iou_threshold: float = 0.70
    tiled_class_ids: list[int] = field(default_factory=list)
    tile_rows: int = 2
    tile_columns: int = 2
    tile_overlap_ratio: float = 0.20
    tiled_fallback_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.backend not in {"rfdetr", "demo"}:
            raise ValueError("detector.backend must be 'rfdetr' or 'demo'")
        if self.model_size not in {"nano", "small", "medium", "large"}:
            raise ValueError("Unsupported RF-DETR model size")
        if self.checkpoint_path is not None and self.backend != "rfdetr":
            raise ValueError("detector.checkpoint_path requires the RF-DETR backend")
        if self.checkpoint_path is not None and not self.expected_class_names:
            raise ValueError("detector.expected_class_names is required for a custom checkpoint")
        if any(not name for name in self.expected_class_names):
            raise ValueError("detector.expected_class_names cannot contain empty names")
        if len(set(self.expected_class_names)) != len(self.expected_class_names):
            raise ValueError("detector.expected_class_names cannot contain duplicates")
        if self.inference_resolution is not None and self.inference_resolution < 32:
            raise ValueError("detector.inference_resolution must be at least 32")
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("detector.threshold must be between 0 and 1")
        for class_id, threshold in self.class_thresholds.items():
            if class_id not in self.class_map:
                raise ValueError(f"detector.class_thresholds contains unmapped class id {class_id}")
            if not 0.0 < threshold < 1.0:
                raise ValueError("detector.class_thresholds values must be between 0 and 1")
        if not 0.0 <= self.nms_iou_threshold <= 1.0:
            raise ValueError("detector.nms_iou_threshold must be between 0 and 1")
        if len(set(self.tiled_class_ids)) != len(self.tiled_class_ids):
            raise ValueError("detector.tiled_class_ids cannot contain duplicates")
        for class_id in self.tiled_class_ids:
            if class_id not in self.class_map:
                raise ValueError(f"detector.tiled_class_ids contains unmapped class id {class_id}")
        if self.tile_rows < 1 or self.tile_columns < 1:
            raise ValueError("detector tile rows and columns must be at least 1")
        if self.tiled_class_ids and self.tile_rows * self.tile_columns < 2:
            raise ValueError("tiled inference requires at least two tiles")
        if not 0.0 <= self.tile_overlap_ratio < 1.0:
            raise ValueError("detector.tile_overlap_ratio must be in [0, 1)")
        if self.tiled_fallback_threshold is not None:
            if not 0.0 < self.tiled_fallback_threshold < 1.0:
                raise ValueError("detector.tiled_fallback_threshold must be between 0 and 1")
            if len(self.class_map) != 1 or set(self.class_map.values()) != {"ball"}:
                raise ValueError("detector tiled fallback is only supported for a ball-only model")
            if set(self.tiled_class_ids) != set(self.class_map):
                raise ValueError("detector tiled fallback requires the ball class to be tiled")
            full_threshold = self.class_thresholds.get(next(iter(self.class_map)), self.threshold)
            if self.tiled_fallback_threshold < full_threshold:
                raise ValueError("detector tiled fallback must not use a lower tile threshold")


@dataclass(frozen=True, slots=True)
class ProcessingConfig:
    every_n_frames: int = 1
    max_frames: int | None = None
    save_raw_detections: bool = False

    def __post_init__(self) -> None:
        if self.every_n_frames < 1:
            raise ValueError("processing.every_n_frames must be at least 1")
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError("processing.max_frames must be positive")


@dataclass(frozen=True, slots=True)
class TrackingConfig:
    enabled: bool = True
    track_rejected_people: bool = True
    backend: str = "bytetrack"
    state_representation: str = "xyxy"
    minimum_low_confidence_iou: float | None = None
    low_confidence_max_gap_seconds: float = 0.2
    low_confidence_strong_anchor_seconds: float | None = None
    lost_track_buffer: int = 30
    track_activation_threshold: float = 0.25
    high_confidence_threshold: float = 0.35
    minimum_iou_threshold: float = 0.10
    minimum_consecutive_frames: int = 2
    trail_length: int = 30
    trail_smoothing_alpha: float = 0.35

    def __post_init__(self) -> None:
        if self.backend not in {"bytetrack", "bytetrack-appearance"}:
            raise ValueError("tracking.backend must be 'bytetrack' or 'bytetrack-appearance'")
        if self.state_representation not in {"xyxy", "xcycwh", "xcycsr"}:
            raise ValueError("tracking.state_representation must be xyxy, xcycwh or xcycsr")
        if (
            self.minimum_low_confidence_iou is not None
            and not 0 <= self.minimum_low_confidence_iou <= 1
        ):
            raise ValueError("tracking.minimum_low_confidence_iou must be in [0, 1]")
        if self.minimum_low_confidence_iou is not None and self.backend != "bytetrack":
            raise ValueError("Guarded low-confidence matching currently requires plain bytetrack")
        if (
            not math.isfinite(self.low_confidence_max_gap_seconds)
            or self.low_confidence_max_gap_seconds <= 0
        ):
            raise ValueError("tracking.low_confidence_max_gap_seconds must be positive and finite")
        if self.low_confidence_strong_anchor_seconds is not None:
            if self.minimum_low_confidence_iou is None:
                raise ValueError(
                    "A strong observation anchor requires guarded low-confidence matching"
                )
            if (
                not math.isfinite(self.low_confidence_strong_anchor_seconds)
                or self.low_confidence_strong_anchor_seconds <= 0
            ):
                raise ValueError(
                    "tracking.low_confidence_strong_anchor_seconds must be positive and finite"
                )
        if self.lost_track_buffer < 0:
            raise ValueError("tracking.lost_track_buffer cannot be negative")
        for name, value in (
            ("track_activation_threshold", self.track_activation_threshold),
            ("high_confidence_threshold", self.high_confidence_threshold),
            ("minimum_iou_threshold", self.minimum_iou_threshold),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"tracking.{name} must be between 0 and 1")
        if self.minimum_consecutive_frames < 1:
            raise ValueError("tracking.minimum_consecutive_frames must be at least 1")
        if self.trail_length < 1:
            raise ValueError("tracking.trail_length must be at least 1")
        if not 0.0 < self.trail_smoothing_alpha <= 1.0:
            raise ValueError("tracking.trail_smoothing_alpha must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class BallTrackingConfig:
    """Conservative single-ball association for intermittent tiny detections."""

    enabled: bool = False
    label: str = "ball"
    track_id_offset: int = 1_000_000
    minimum_confidence: float = 0.15
    high_confidence_start: float = 0.35
    maximum_gap_seconds: float = 0.8
    maximum_distance_ratio: float = 0.10
    maximum_speed_ratio_per_second: float = 0.90
    maximum_area_ratio: float = 0.003
    minimum_aspect_ratio: float = 0.25
    maximum_aspect_ratio: float = 4.0
    nms_iou_threshold: float = 0.30
    motion_weight: float = 0.70
    low_confidence_player_overlap_threshold: float = 0.35
    player_overlap_upper_body_fraction: float = 0.72
    foot_zone_reacquisition_minimum_confidence: float = 0.25
    tentative_reacquisition_gap_seconds: float = 0.12
    tentative_confirmation_window_seconds: float = 0.12
    require_on_field_start: bool = False
    startup_confirmation_frames: int = 1
    startup_confirmation_max_gap_seconds: float = 0.12
    challenger_recovery_enabled: bool = False
    require_explicit_reselection_after_loss: bool = False
    occlusion_continuation_enabled: bool = False

    def __post_init__(self) -> None:
        for option in (
            self.require_explicit_reselection_after_loss,
            self.occlusion_continuation_enabled,
        ):
            if type(option) is not bool:
                raise ValueError("Ball identity/occlusion options must be boolean")
        if type(self.challenger_recovery_enabled) is not bool:
            raise ValueError("challenger_recovery_enabled must be boolean")
        if (
            type(self.startup_confirmation_frames) is not int
            or self.startup_confirmation_frames < 1
        ):
            raise ValueError("startup_confirmation_frames must be a positive integer")
        if (
            not math.isfinite(self.startup_confirmation_max_gap_seconds)
            or self.startup_confirmation_max_gap_seconds <= 0
        ):
            raise ValueError("startup_confirmation_max_gap_seconds must be positive and finite")
        if not self.label:
            raise ValueError("ball_tracking.label cannot be empty")
        if self.track_id_offset < 1:
            raise ValueError("ball_tracking.track_id_offset must be positive")
        if not 0.0 <= self.minimum_confidence <= 1.0:
            raise ValueError("ball_tracking.minimum_confidence must be between 0 and 1")
        if not self.minimum_confidence <= self.high_confidence_start <= 1.0:
            raise ValueError(
                "ball_tracking.high_confidence_start must be at least minimum_confidence"
            )
        if self.maximum_gap_seconds <= 0.0:
            raise ValueError("ball_tracking.maximum_gap_seconds must be positive")
        if not 0.0 < self.maximum_distance_ratio <= 1.0:
            raise ValueError("ball_tracking.maximum_distance_ratio must be in (0, 1]")
        if self.maximum_speed_ratio_per_second <= 0.0:
            raise ValueError("ball_tracking.maximum_speed_ratio_per_second must be positive")
        if not 0.0 < self.maximum_area_ratio <= 1.0:
            raise ValueError("ball_tracking.maximum_area_ratio must be in (0, 1]")
        if not 0.0 < self.minimum_aspect_ratio <= self.maximum_aspect_ratio:
            raise ValueError("ball_tracking aspect-ratio limits are invalid")
        if not 0.0 <= self.nms_iou_threshold <= 1.0:
            raise ValueError("ball_tracking.nms_iou_threshold must be between 0 and 1")
        if not 0.0 <= self.motion_weight <= 1.0:
            raise ValueError("ball_tracking.motion_weight must be between 0 and 1")
        if not 0.0 <= self.low_confidence_player_overlap_threshold <= 1.0:
            raise ValueError(
                "ball_tracking.low_confidence_player_overlap_threshold must be between 0 and 1"
            )
        if not 0.0 <= self.player_overlap_upper_body_fraction <= 1.0:
            raise ValueError(
                "ball_tracking.player_overlap_upper_body_fraction must be between 0 and 1"
            )
        if not (self.minimum_confidence <= self.foot_zone_reacquisition_minimum_confidence <= 1.0):
            raise ValueError(
                "ball_tracking.foot_zone_reacquisition_minimum_confidence must be "
                "between minimum_confidence and 1"
            )
        if not 0.0 < self.tentative_reacquisition_gap_seconds <= self.maximum_gap_seconds:
            raise ValueError(
                "ball_tracking.tentative_reacquisition_gap_seconds must be positive "
                "and no greater than maximum_gap_seconds"
            )
        if self.tentative_confirmation_window_seconds <= 0.0:
            raise ValueError("ball_tracking.tentative_confirmation_window_seconds must be positive")


@dataclass(frozen=True, slots=True)
class TeamClassificationConfig:
    enabled: bool = True
    backend: str = "kit-color"
    appearance_profile_path: str | None = None
    light_team_label: str = "team_light"
    green_team_label: str = "team_green"
    minimum_pixel_fraction: float = 0.18
    minimum_margin: float = 0.08
    temporal_decay: float = 0.92
    lock_after_observations: int = 4
    lock_confidence: float = 0.25
    conflict_confidence: float = 0.55
    colored_hue_min: int = 28
    colored_hue_max: int = 95
    colored_saturation_min: int = 40
    light_saturation_max: int = 48
    light_value_min: int = 110
    identity_repair_enabled: bool = True
    identity_minimum_margin: float = 0.15
    identity_contact_ioa_threshold: float = 0.40
    identity_clean_ioa_threshold: float = 0.20
    identity_baseline_observations: int = 20
    identity_baseline_dominance: float = 0.80
    identity_reciprocal_window_observations: int = 10
    identity_reciprocal_required_observations: int = 8
    identity_confirmation_observations: int = 5
    identity_contact_window_seconds: float = 1.50
    identity_swap_cooldown_seconds: float = 1.0

    def __post_init__(self) -> None:
        if self.backend not in {"kit-color", "kit-prototypes"}:
            raise ValueError("classification.backend must be 'kit-color' or 'kit-prototypes'")
        if self.backend == "kit-prototypes" and not self.appearance_profile_path:
            raise ValueError("kit-prototypes requires appearance_profile_path")
        if self.light_team_label == self.green_team_label:
            raise ValueError("classification team labels must be different")
        for name, value in (
            ("minimum_pixel_fraction", self.minimum_pixel_fraction),
            ("minimum_margin", self.minimum_margin),
            ("temporal_decay", self.temporal_decay),
            ("lock_confidence", self.lock_confidence),
            ("conflict_confidence", self.conflict_confidence),
            ("identity_minimum_margin", self.identity_minimum_margin),
            ("identity_contact_ioa_threshold", self.identity_contact_ioa_threshold),
            ("identity_clean_ioa_threshold", self.identity_clean_ioa_threshold),
            ("identity_baseline_dominance", self.identity_baseline_dominance),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"classification.{name} must be between 0 and 1")
        if self.lock_after_observations < 1:
            raise ValueError("classification.lock_after_observations must be at least 1")
        if self.identity_confirmation_observations < 1:
            raise ValueError("classification.identity_confirmation_observations must be at least 1")
        if self.identity_baseline_observations < 1:
            raise ValueError("classification.identity_baseline_observations must be at least 1")
        if self.identity_reciprocal_window_observations < 1:
            raise ValueError(
                "classification.identity_reciprocal_window_observations must be at least 1"
            )
        if not (
            1
            <= self.identity_reciprocal_required_observations
            <= self.identity_reciprocal_window_observations
        ):
            raise ValueError(
                "classification.identity_reciprocal_required_observations must be "
                "between 1 and identity_reciprocal_window_observations"
            )
        if self.identity_contact_window_seconds <= 0.0:
            raise ValueError("classification.identity_contact_window_seconds must be positive")
        if self.identity_swap_cooldown_seconds < 0.0:
            raise ValueError("classification.identity_swap_cooldown_seconds cannot be negative")
        if self.identity_clean_ioa_threshold >= self.identity_contact_ioa_threshold:
            raise ValueError(
                "classification.identity_clean_ioa_threshold must be below "
                "identity_contact_ioa_threshold"
            )
        if not 0 <= self.colored_hue_min <= self.colored_hue_max <= 179:
            raise ValueError("classification colored hue bounds must be within [0, 179]")
        for name, value in (
            ("colored_saturation_min", self.colored_saturation_min),
            ("light_saturation_max", self.light_saturation_max),
            ("light_value_min", self.light_value_min),
        ):
            if not 0 <= value <= 255:
                raise ValueError(f"classification.{name} must be within [0, 255]")


@dataclass(frozen=True, slots=True)
class FieldFilterConfig:
    enabled: bool = False
    strategy: str = "manual"
    near_touchline_ball_gate_enabled: bool = False
    normalized_polygon: list[list[float]] = field(default_factory=list)
    boundary_margin_pixels: float = 12.0
    include_uncertain: bool = True
    analysis_width: int = 960
    prepass_fps: float = 1.0
    prepass_maximum_samples: int = 900
    hue_search_min: int = 25
    hue_search_max: int = 95
    hue_radius: int = 10
    saturation_min: int = 45
    value_min: int = 50
    minimum_component_fraction: float = 0.20
    maximum_component_fraction: float = 0.90
    touchline_inset_ratio: float = 0.026
    hold_last_seconds: float = 0.50

    def __post_init__(self) -> None:
        if self.strategy not in {"manual", "automatic", "hybrid"}:
            raise ValueError("field_filter.strategy must be 'manual', 'automatic', or 'hybrid'")
        if self.near_touchline_ball_gate_enabled and (
            not self.enabled or self.strategy not in {"automatic", "hybrid"}
        ):
            raise ValueError("near_touchline_ball_gate_enabled requires an automatic field filter")
        if (
            self.enabled
            and self.strategy in {"manual", "hybrid"}
            and len(self.normalized_polygon) < 3
        ):
            raise ValueError(
                "field_filter.normalized_polygon needs at least 3 points for "
                f"strategy {self.strategy!r}"
            )
        for point in self.normalized_polygon:
            if len(point) != 2 or any(value < 0.0 or value > 1.0 for value in point):
                raise ValueError("field_filter polygon points must be normalized [x, y] pairs")
        if self.boundary_margin_pixels < 0:
            raise ValueError("field_filter.boundary_margin_pixels cannot be negative")
        if self.analysis_width < 160:
            raise ValueError("field_filter.analysis_width must be at least 160")
        if self.prepass_fps <= 0:
            raise ValueError("field_filter.prepass_fps must be positive")
        if self.prepass_maximum_samples < 1:
            raise ValueError("field_filter.prepass_maximum_samples must be at least 1")
        if not 0 <= self.hue_search_min <= self.hue_search_max <= 179:
            raise ValueError("field_filter hue search bounds must be within [0, 179]")
        if not 1 <= self.hue_radius <= 90:
            raise ValueError("field_filter.hue_radius must be within [1, 90]")
        for name, value in (
            ("saturation_min", self.saturation_min),
            ("value_min", self.value_min),
        ):
            if not 0 <= value <= 255:
                raise ValueError(f"field_filter.{name} must be within [0, 255]")
        if not 0.0 < self.minimum_component_fraction < self.maximum_component_fraction <= 1.0:
            raise ValueError("field_filter component fractions are invalid")
        if not 0.0 <= self.touchline_inset_ratio <= 0.20:
            raise ValueError("field_filter.touchline_inset_ratio must be within [0, 0.20]")
        if self.hold_last_seconds < 0.0:
            raise ValueError("field_filter.hold_last_seconds cannot be negative")


@dataclass(frozen=True, slots=True)
class RoleClassificationConfig:
    enabled: bool = False
    goal_zones: list[list[list[float]]] = field(default_factory=list)
    minimum_observations: int = 20
    minimum_goal_zone_fraction: float = 0.70
    require_unknown_team: bool = True

    def __post_init__(self) -> None:
        if self.enabled and not self.goal_zones:
            raise ValueError("role_classification.goal_zones cannot be empty when enabled")
        for polygon in self.goal_zones:
            if len(polygon) < 3:
                raise ValueError("each role_classification goal zone needs at least 3 points")
            for point in polygon:
                if len(point) != 2 or any(value < 0.0 or value > 1.0 for value in point):
                    raise ValueError("role goal-zone points must be normalized [x, y] pairs")
        if self.minimum_observations < 1:
            raise ValueError("role_classification.minimum_observations must be at least 1")
        if not 0.0 <= self.minimum_goal_zone_fraction <= 1.0:
            raise ValueError("role_classification.minimum_goal_zone_fraction must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class GlobalAnalysisConfig:
    enabled: bool = True
    scan_fps: float = 1.0
    maximum_samples: int = 6000
    camera_motion_compensation: bool = True
    motion_feature_points: int = 300
    scene_cut_threshold: float = 48.0
    scene_cut_detection: bool = True

    def __post_init__(self) -> None:
        if self.scan_fps <= 0:
            raise ValueError("global_analysis.scan_fps must be positive")
        if self.maximum_samples < 1:
            raise ValueError("global_analysis.maximum_samples must be at least 1")
        if self.motion_feature_points < 20:
            raise ValueError("global_analysis.motion_feature_points must be at least 20")
        if not 0.0 < self.scene_cut_threshold <= 255.0:
            raise ValueError("global_analysis.scene_cut_threshold must be in (0, 255]")


@dataclass(frozen=True, slots=True)
class RenderConfig:
    enabled: bool = True
    show_confidence: bool = True
    show_untracked: bool = True
    show_player_trails: bool = True
    show_ball_trail: bool = True


@dataclass(frozen=True, slots=True)
class MotionDetailConfig:
    """Explicitly opt-in, checksum-bound research recovery. No model defaults change."""

    enabled: bool = False
    checkpoint_sha256: str = ""
    head_path: str = ""
    head_sha256: str = ""
    backbone_path: str = ""
    backbone_sha256: str = ""

    def __post_init__(self) -> None:
        if self.enabled:
            for key in ("checkpoint_sha256", "head_sha256", "backbone_sha256"):
                value = getattr(self, key)
                if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                    raise ValueError(f"motion_detail.{key} requires an explicit SHA-256")
            if not self.head_path or not self.backbone_path:
                raise ValueError("motion_detail requires local head and backbone paths")


@dataclass(frozen=True, slots=True)
class CorroboratedDetailConfig:
    """Research option. Frozen models, field eligibility and abstention are required."""

    enabled: bool = False
    primary_sha256: str = ""
    detail_checkpoint_path: str = ""
    detail_checkpoint_sha256: str = ""
    witness_checkpoint_path: str = ""
    witness_checkpoint_sha256: str = ""
    head_path: str = ""
    head_sha256: str = ""
    backbone_path: str = ""
    backbone_sha256: str = ""
    partial_contact_enabled: bool = False
    partial_contact_head_path: str = ""
    partial_contact_head_sha256: str = ""
    partial_contact_witness_path: str = ""
    partial_contact_witness_sha256: str = ""
    partial_contact_jpeg_normalization: bool = False
    partial_contact_offline_confirmation: bool = False

    def __post_init__(self) -> None:
        if self.partial_contact_enabled and not self.enabled:
            raise ValueError("Partial contact requires corroborated detail recovery")
        if self.partial_contact_jpeg_normalization and not self.partial_contact_enabled:
            raise ValueError("Partial image normalization requires partial contact recovery")
        if self.partial_contact_offline_confirmation and not self.partial_contact_enabled:
            raise ValueError("Offline partial confirmation requires partial contact recovery")
        if self.enabled:
            for key in (
                "primary_sha256",
                "detail_checkpoint_sha256",
                "witness_checkpoint_sha256",
                "head_sha256",
                "backbone_sha256",
            ):
                value = getattr(self, key)
                if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                    raise ValueError(f"corroborated_detail.{key} requires SHA-256")
            if not all(
                (
                    self.detail_checkpoint_path,
                    self.witness_checkpoint_path,
                    self.head_path,
                    self.backbone_path,
                )
            ):
                raise ValueError("Corroborated detail requires all local artifact paths")
        if self.partial_contact_enabled:
            for key in ("partial_contact_head_sha256", "partial_contact_witness_sha256"):
                value = getattr(self, key)
                if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                    raise ValueError(f"corroborated_detail.{key} requires SHA-256")
            if not self.partial_contact_head_path or not self.partial_contact_witness_path:
                raise ValueError("Partial contact requires explicit head and witness paths")


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    output_root: str = "outputs/jobs"
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    ball_detector: DetectorConfig | None = None
    motion_detail: MotionDetailConfig = field(default_factory=MotionDetailConfig)
    corroborated_detail: CorroboratedDetailConfig = field(default_factory=CorroboratedDetailConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    ball_tracking: BallTrackingConfig = field(default_factory=BallTrackingConfig)
    classification: TeamClassificationConfig = field(default_factory=TeamClassificationConfig)
    field_filter: FieldFilterConfig = field(default_factory=FieldFilterConfig)
    role_classification: RoleClassificationConfig = field(default_factory=RoleClassificationConfig)
    global_analysis: GlobalAnalysisConfig = field(default_factory=GlobalAnalysisConfig)
    render: RenderConfig = field(default_factory=RenderConfig)

    def __post_init__(self) -> None:
        if self.motion_detail.enabled and self.corroborated_detail.enabled:
            raise ValueError("Choose one research ball recovery mode, not both")
        if self.corroborated_detail.enabled and (
            not self.field_filter.enabled
            or not self.ball_tracking.enabled
            or not self.ball_tracking.require_on_field_start
        ):
            raise ValueError(
                "Corroborated detail requires an enabled field filter, ball tracker and on-field-start gate"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path | None) -> PipelineConfig:
    if path is None:
        return PipelineConfig()
    config_path = Path(path)
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Configuration file not found: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON configuration: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a JSON object")  # noqa: TRY004 -- JSON validation API

    allowed = {
        "output_root",
        "detector",
        "ball_detector",
        "motion_detail",
        "corroborated_detail",
        "processing",
        "tracking",
        "ball_tracking",
        "classification",
        "field_filter",
        "role_classification",
        "global_analysis",
        "render",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")

    def parse_detector(value: dict[str, Any]) -> DetectorConfig:
        if not isinstance(value, dict):
            raise ValueError("detector configuration must be an object")  # noqa: TRY004
        detector_raw = dict(value)
        for name in ("class_map", "class_thresholds"):
            if name not in detector_raw:
                continue
            mapping = detector_raw[name]
            if not isinstance(mapping, dict):
                raise ValueError(f"detector.{name} must be an object")  # noqa: TRY004
            detector_raw[name] = {_class_id(key): item for key, item in mapping.items()}
        if "tiled_class_ids" in detector_raw:
            if not isinstance(detector_raw["tiled_class_ids"], list):
                raise ValueError("detector.tiled_class_ids must be a list")
            detector_raw["tiled_class_ids"] = [
                _class_id(class_id) for class_id in detector_raw["tiled_class_ids"]
            ]
        return _typed_section(DetectorConfig, detector_raw)

    ball_detector_raw = raw.get("ball_detector")
    output_root = raw.get("output_root", "outputs/jobs")
    if not isinstance(output_root, str) or not output_root.strip():
        raise ValueError("output_root must be a non-empty string")
    return PipelineConfig(
        output_root=output_root,
        detector=parse_detector(raw.get("detector", {})),
        ball_detector=(
            parse_detector(ball_detector_raw) if ball_detector_raw is not None else None
        ),
        motion_detail=_typed_section(MotionDetailConfig, raw.get("motion_detail", {})),
        corroborated_detail=_typed_section(
            CorroboratedDetailConfig, raw.get("corroborated_detail", {})
        ),
        processing=_typed_section(ProcessingConfig, raw.get("processing", {})),
        tracking=_typed_section(TrackingConfig, raw.get("tracking", {})),
        ball_tracking=_typed_section(BallTrackingConfig, raw.get("ball_tracking", {})),
        classification=_typed_section(TeamClassificationConfig, raw.get("classification", {})),
        field_filter=_typed_section(FieldFilterConfig, raw.get("field_filter", {})),
        role_classification=_typed_section(
            RoleClassificationConfig, raw.get("role_classification", {})
        ),
        global_analysis=_typed_section(GlobalAnalysisConfig, raw.get("global_analysis", {})),
        render=_typed_section(RenderConfig, raw.get("render", {})),
    )


def _class_id(value: Any) -> int:
    """JSON object keys are strings, but flags/fractions are never class IDs."""
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        parsed = int(value)
        if str(parsed) == value:
            return parsed
    raise ValueError(f"Class ID must be a canonical non-negative integer: {value!r}")


def _matches_json_type(value: Any, expected: Any) -> bool:
    origin = get_origin(expected)
    args = get_args(expected)
    if origin is UnionType:
        return any(_matches_json_type(value, member) for member in args)
    if origin is list:
        return isinstance(value, list) and all(_matches_json_type(item, args[0]) for item in value)
    if origin is dict:
        return isinstance(value, dict) and all(
            _matches_json_type(key, args[0]) and _matches_json_type(item, args[1])
            for key, item in value.items()
        )
    if expected is float:
        return type(value) in (float, int) and math.isfinite(value)
    return type(value) is expected


def _typed_section(section_type: Any, value: Any) -> Any:
    """Fail early on JSON strings used as flags, fractional frame counts or NaN."""
    if not isinstance(value, dict):
        raise ValueError(f"{section_type.__name__} must be a JSON object")  # noqa: TRY004
    annotations = get_type_hints(section_type)
    for name, item in value.items():
        if name not in annotations:
            raise ValueError(f"Unknown {section_type.__name__} field: {name}")
        if not _matches_json_type(item, annotations[name]):
            raise ValueError(f"Invalid type or non-finite value for {section_type.__name__}.{name}")
    return section_type(**value)
