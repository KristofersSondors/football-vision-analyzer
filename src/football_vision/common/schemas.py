from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (self.x1, self.y1, self.x2, self.y2)):
            raise ValueError("Bounding-box coordinates must be finite")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Bounding-box maximum coordinates must exceed minimums")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def clipped(self, frame_width: int, frame_height: int) -> BoundingBox:
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame dimensions must be positive")
        x1 = max(self.x1, 0.0)
        y1 = max(self.y1, 0.0)
        x2 = min(self.x2, float(frame_width))
        y2 = min(self.y2, float(frame_height))
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Bounding box does not intersect the frame")
        return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


@dataclass(frozen=True, slots=True)
class Detection:
    detection_id: str
    frame_index: int
    timestamp_seconds: float
    label: str
    confidence: float
    bbox: BoundingBox
    source_class_id: int | None = None
    track_id: int | None = None
    raw_track_id: int | None = None
    team_label: str = "unknown"
    team_confidence: float = 0.0
    team_conflict: bool = False
    participant_status: str = "unfiltered"
    field_filter_accepted: bool = True
    role: str = "player"
    role_confidence: float = 0.0

    def __post_init__(self) -> None:
        if type(self.frame_index) is not int or self.frame_index < 0:
            raise ValueError("Detection frame index must be a nonnegative integer")
        if type(self.field_filter_accepted) is not bool or type(self.team_conflict) is not bool:
            raise ValueError("Detection filter/conflict flags must be Boolean")
        if not math.isfinite(self.timestamp_seconds) or self.timestamp_seconds < 0:
            raise ValueError("Detection timestamp must be finite and nonnegative")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Detection confidence must be between 0 and 1")
        if not 0.0 <= self.team_confidence <= 1.0:
            raise ValueError("Team confidence must be between 0 and 1")
        if not 0.0 <= self.role_confidence <= 1.0:
            raise ValueError("Role confidence must be between 0 and 1")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["schema_version"] = SCHEMA_VERSION
        return result

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Detection:
        fields = dict(value)
        version = fields.pop("schema_version", SCHEMA_VERSION)
        if version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported detection schema version: {version!r}")
        fields["bbox"] = BoundingBox(**fields["bbox"])
        return cls(**fields)


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    codec: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


StageState = Literal["pending", "running", "succeeded", "failed", "skipped"]


@dataclass(slots=True)
class JobManifest:
    job_id: str
    source_video: str
    source_sha256: str
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    schema_version: str = SCHEMA_VERSION
    status: StageState = "pending"
    video: dict[str, Any] | None = None
    configuration: dict[str, Any] = field(default_factory=dict)
    counters: dict[str, int | float] = field(default_factory=dict)
    summaries: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def source_name(self) -> str:
        return Path(self.source_video).name
