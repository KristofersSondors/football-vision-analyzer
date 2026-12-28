from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2

from football_vision.common.config import DetectorConfig
from football_vision.detection import class_aware_nms
from football_vision.detection.base import Detector
from football_vision.ingestion.video import probe_video

FOOTBALL_ROLE_CATEGORIES: tuple[dict[str, Any], ...] = (
    {"id": 1, "name": "outfield_player", "supercategory": "football_participant"},
    {"id": 2, "name": "goalkeeper", "supercategory": "football_participant"},
    {"id": 3, "name": "referee", "supercategory": "football_participant"},
)

BALL_CATEGORIES: tuple[dict[str, Any], ...] = (
    {"id": 1, "name": "ball", "supercategory": "football_object"},
)

BALL_VISIBLE_STATES: tuple[str, ...] = (
    "visible_unspecified",  # A reviewed box establishes presence, not a visibility subtype.
    "visible_clear",
    "visible_blurred",
    "visible_partial",
    "visible_stationary",
)
BALL_NOT_VISIBLE_STATES: tuple[str, ...] = ("occluded", "out_of_frame")
BALL_REVIEWED_STATES = frozenset((*BALL_VISIBLE_STATES, *BALL_NOT_VISIBLE_STATES))

ANNOTATION_CATEGORIES: dict[str, tuple[dict[str, Any], ...]] = {
    "roles": FOOTBALL_ROLE_CATEGORIES,
    "ball": BALL_CATEGORIES,
}


def validate_split_registry(
    path: str | Path, *, expected_task: str
) -> dict[str, str]:
    registry_path = Path(path).expanduser().resolve()
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    _categories_for_task(expected_task)
    if data.get("annotation_task") != expected_task:
        raise ValueError(
            f"Split registry task must be {expected_task!r}, got "
            f"{data.get('annotation_task')!r}"
        )
    splits = data.get("splits")
    if not isinstance(splits, dict) or set(splits) != {"train", "valid", "test"}:
        raise ValueError("Split registry must contain exactly train, valid, and test")
    schema_version = data.get("schema_version", "1.0")
    if schema_version not in {"1.0", "2.0"}:
        raise ValueError("Split registry schema_version must be '1.0' or '2.0'")
    batch_mode_splits = {
        split
        for split, record in splits.items()
        if isinstance(record, dict) and "batches" in record
    }
    if schema_version == "1.0" and batch_mode_splits:
        raise ValueError("Split registry schema 1.0 cannot contain batches lists")
    if schema_version == "2.0" and batch_mode_splits != set(splits):
        raise ValueError(
            "Split registry schema 2.0 requires batches lists for every split"
        )
    hashes: dict[str, str] = {}
    identities: dict[tuple[str, str], str] = {}
    for split, record in splits.items():
        if not isinstance(record, dict):
            raise TypeError(f"Split {split!r} must be an object")
        batches = record.get("batches")
        if batches is None:
            batch_records = [record]
            require_parent_identity = False
        else:
            if not isinstance(batches, list) or not batches:
                raise ValueError(f"Split {split!r} batches must be a non-empty list")
            if not all(isinstance(item, dict) for item in batches):
                raise TypeError(f"Every batch in split {split!r} must be an object")
            batch_records = batches
            require_parent_identity = True

        split_batches: set[str] = set()
        first_source_hash: str | None = None
        for index, batch in enumerate(batch_records):
            source_hash = batch.get("source_sha256")
            if (
                not isinstance(source_hash, str)
                or len(source_hash) != 64
                or any(character not in "0123456789abcdefABCDEF" for character in source_hash)
            ):
                raise ValueError(
                    f"Split {split!r} batch {index + 1} needs a hexadecimal source_sha256"
                )
            source_hash = source_hash.lower()
            if first_source_hash is None:
                first_source_hash = source_hash
            batch_dir = batch.get("batch_dir")
            if isinstance(batch_dir, str):
                batch_key = batch_dir.replace("\\", "/").strip().casefold()
                if batch_key in split_batches:
                    raise ValueError(f"Split {split!r} repeats annotation batch {batch_dir!r}")
                split_batches.add(batch_key)

            parent_hash = batch.get("parent_source_sha256")
            match_id = batch.get("source_match_id")
            if require_parent_identity:
                if (
                    not isinstance(parent_hash, str)
                    or len(parent_hash) != 64
                    or any(
                        character not in "0123456789abcdefABCDEF"
                        for character in parent_hash
                    )
                ):
                    raise ValueError(
                        f"Split {split!r} batch {index + 1} needs a hexadecimal "
                        "parent_source_sha256"
                    )
                if not isinstance(match_id, str) or not match_id.strip():
                    raise ValueError(
                        f"Split {split!r} batch {index + 1} needs source_match_id"
                    )

            batch_identities = [("sha256", source_hash)]
            if isinstance(parent_hash, str):
                batch_identities.append(("sha256", parent_hash.lower()))
            if isinstance(match_id, str) and match_id.strip():
                batch_identities.append(("source_match_id", match_id.strip().casefold()))
            for identity in batch_identities:
                previous_split = identities.get(identity)
                if previous_split is not None and previous_split != split:
                    raise ValueError(
                        "Dataset leakage: one source match appears in multiple splits"
                    )
                identities[identity] = split

        if first_source_hash is None:  # Defensive; empty batch lists are rejected above.
            raise ValueError(f"Split {split!r} has no source batches")
        hashes[split] = first_source_hash
    return hashes


def _categories_for_task(task: str) -> tuple[dict[str, Any], ...]:
    try:
        return ANNOTATION_CATEGORIES[task]
    except KeyError as exc:
        raise ValueError(f"Unsupported annotation task: {task!r}") from exc


def _source_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def annotation_frame_indices(
    *, frame_count: int, fps: float, interval_seconds: float, maximum_images: int | None
) -> list[int]:
    if frame_count < 1 or fps <= 0:
        raise ValueError("Video must report a positive frame count and frame rate")
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be greater than zero")
    if maximum_images is not None and maximum_images < 1:
        raise ValueError("maximum_images must be at least one")

    step = max(1, round(interval_seconds * fps))
    indices = list(range(0, frame_count, step))
    return indices if maximum_images is None else indices[:maximum_images]


def _finite_number(value: object, *, field: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


def _sha256_value(value: object, *, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in value)
    ):
        raise ValueError(f"{field} must be a 64-character hexadecimal SHA-256")
    return value.lower()


def annotation_frame_selections(
    *, frame_count: int, fps: float, sampling_plan: dict[str, Any]
) -> list[dict[str, Any]]:
    """Resolve a targeted sampling plan into ordered, de-duplicated frame requests."""
    if frame_count < 1 or fps <= 0:
        raise ValueError("Video must report a positive frame count and frame rate")
    if not isinstance(sampling_plan, dict):
        raise TypeError("Sampling plan must be a JSON object")

    allowed_fields = {
        "schema_version",
        "source_match_id",
        "source_sha256",
        "parent_source_video",
        "parent_source_sha256",
        "segments",
        "timestamps",
    }
    unknown_fields = set(sampling_plan) - allowed_fields
    if unknown_fields:
        raise ValueError(f"Unknown sampling-plan fields: {sorted(unknown_fields)}")
    if sampling_plan.get("schema_version") != "1.0":
        raise ValueError("Sampling plan schema_version must be '1.0'")
    source_match_id = sampling_plan.get("source_match_id")
    if not isinstance(source_match_id, str) or not source_match_id.strip():
        raise ValueError("Sampling plan needs a non-empty source_match_id")

    segments = sampling_plan.get("segments", [])
    timestamps = sampling_plan.get("timestamps", [])
    if not isinstance(segments, list):
        raise TypeError("Sampling-plan segments must be a list")
    if not isinstance(timestamps, list):
        raise TypeError("Sampling-plan timestamps must be a list")
    if not segments and not timestamps:
        raise ValueError("Sampling plan needs at least one segment or timestamp")

    selections_by_frame: dict[int, list[dict[str, str]]] = {}
    selection_ids: set[str] = set()
    duration_seconds = frame_count / fps

    def validate_identity(value: object, *, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string")
        normalized = value.strip()
        if normalized in selection_ids:
            raise ValueError(f"Sampling-plan selection id is duplicated: {normalized!r}")
        selection_ids.add(normalized)
        return normalized

    def add_selection(frame_index: int, selection: dict[str, str]) -> None:
        selections_by_frame.setdefault(frame_index, []).append(selection)

    for segment_number, raw_segment in enumerate(segments, start=1):
        if not isinstance(raw_segment, dict):
            raise TypeError(f"Sampling segment {segment_number} must be an object")
        allowed_segment_fields = {
            "id",
            "start_seconds",
            "end_seconds",
            "interval_seconds",
            "reason",
        }
        unknown_segment_fields = set(raw_segment) - allowed_segment_fields
        if unknown_segment_fields:
            raise ValueError(
                f"Unknown fields in sampling segment {segment_number}: "
                f"{sorted(unknown_segment_fields)}"
            )
        segment_id = validate_identity(
            raw_segment.get("id"), field=f"Sampling segment {segment_number} id"
        )
        reason = raw_segment.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Sampling segment {segment_id!r} needs a non-empty reason")
        start_seconds = _finite_number(
            raw_segment.get("start_seconds"),
            field=f"Sampling segment {segment_id!r} start_seconds",
        )
        end_seconds = _finite_number(
            raw_segment.get("end_seconds"),
            field=f"Sampling segment {segment_id!r} end_seconds",
        )
        interval_seconds = _finite_number(
            raw_segment.get("interval_seconds"),
            field=f"Sampling segment {segment_id!r} interval_seconds",
        )
        if start_seconds < 0 or end_seconds <= start_seconds:
            raise ValueError(
                f"Sampling segment {segment_id!r} must have 0 <= start_seconds < end_seconds"
            )
        if end_seconds > duration_seconds + 1e-9:
            raise ValueError(
                f"Sampling segment {segment_id!r} ends beyond the source video"
            )
        if interval_seconds <= 0:
            raise ValueError(
                f"Sampling segment {segment_id!r} interval_seconds must be positive"
            )

        start_frame = min(frame_count - 1, round(start_seconds * fps))
        end_frame = min(frame_count, math.ceil(end_seconds * fps))
        step = max(1, round(interval_seconds * fps))
        if start_frame >= end_frame or start_frame >= frame_count:
            raise ValueError(f"Sampling segment {segment_id!r} selects no source frames")
        selection = {
            "type": "segment",
            "id": segment_id,
            "reason": reason.strip(),
        }
        for frame_index in range(start_frame, end_frame, step):
            add_selection(frame_index, selection)

    for timestamp_number, raw_timestamp in enumerate(timestamps, start=1):
        if not isinstance(raw_timestamp, dict):
            raise TypeError(f"Sampling timestamp {timestamp_number} must be an object")
        allowed_timestamp_fields = {"id", "timestamp_seconds", "reason"}
        unknown_timestamp_fields = set(raw_timestamp) - allowed_timestamp_fields
        if unknown_timestamp_fields:
            raise ValueError(
                f"Unknown fields in sampling timestamp {timestamp_number}: "
                f"{sorted(unknown_timestamp_fields)}"
            )
        timestamp_id = validate_identity(
            raw_timestamp.get("id"), field=f"Sampling timestamp {timestamp_number} id"
        )
        reason = raw_timestamp.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Sampling timestamp {timestamp_id!r} needs a non-empty reason")
        timestamp_seconds = _finite_number(
            raw_timestamp.get("timestamp_seconds"),
            field=f"Sampling timestamp {timestamp_id!r} timestamp_seconds",
        )
        if timestamp_seconds < 0 or timestamp_seconds >= duration_seconds:
            raise ValueError(f"Sampling timestamp {timestamp_id!r} is outside the source video")
        frame_index = min(frame_count - 1, round(timestamp_seconds * fps))
        add_selection(
            frame_index,
            {
                "type": "timestamp",
                "id": timestamp_id,
                "reason": reason.strip(),
            },
        )

    return [
        {
            "frame_index": frame_index,
            "sampling_selections": selections_by_frame[frame_index],
        }
        for frame_index in sorted(selections_by_frame)
    ]


def prepare_annotation_batch(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    interval_seconds: float = 2.0,
    maximum_images: int | None = 30,
    task: str = "roles",
    sampling_plan: str | Path | None = None,
) -> Path:
    """Extract a reviewable image batch and a task-specific COCO template."""
    categories = _categories_for_task(task)
    source = Path(video_path).expanduser().resolve()
    target = Path(output_dir).expanduser().resolve()
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"Annotation batch directory is not empty: {target}")

    metadata = probe_video(source)
    source_sha256 = _source_hash(source)
    plan_path: Path | None = None
    plan_data: dict[str, Any] | None = None
    plan_sha256: str | None = None
    plan_provenance: dict[str, str] = {}
    if sampling_plan is None:
        frame_requests = [
            {"frame_index": frame_index}
            for frame_index in annotation_frame_indices(
                frame_count=metadata.frame_count,
                fps=metadata.fps,
                interval_seconds=interval_seconds,
                maximum_images=maximum_images,
            )
        ]
    else:
        if task != "ball":
            raise ValueError("A sampling plan is currently supported only for ball batches")
        plan_path = Path(sampling_plan).expanduser().resolve()
        try:
            plan_bytes = plan_path.read_bytes()
        except FileNotFoundError as exc:
            raise ValueError(f"Sampling plan does not exist: {plan_path}") from exc
        try:
            loaded_plan = json.loads(plan_bytes)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Sampling plan is invalid JSON: {exc}") from exc
        if not isinstance(loaded_plan, dict):
            raise TypeError("Sampling plan must be a JSON object")
        plan_data = loaded_plan
        expected_source_sha256 = plan_data.get("source_sha256")
        if expected_source_sha256 is not None and _sha256_value(
            expected_source_sha256, field="Sampling-plan source_sha256"
        ) != source_sha256:
            raise ValueError("Sampling-plan source_sha256 does not match the input video")
        declared_parent_video = plan_data.get("parent_source_video")
        declared_parent_sha256 = plan_data.get("parent_source_sha256")
        if (declared_parent_video is None) != (declared_parent_sha256 is None):
            raise ValueError(
                "Sampling plan must provide parent_source_video and "
                "parent_source_sha256 together"
            )
        if declared_parent_sha256 is None:
            parent_source_sha256 = source_sha256
            parent_source_relation = "input_is_parent"
        else:
            parent_source_sha256 = _sha256_value(
                declared_parent_sha256,
                field="Sampling-plan parent_source_sha256",
            )
            parent_source_relation = (
                "input_is_parent"
                if parent_source_sha256 == source_sha256
                else "declared_parent"
            )
        parent_source_video = declared_parent_video
        if parent_source_video is None:
            parent_source_video = str(source)
        elif not isinstance(parent_source_video, str) or not parent_source_video.strip():
            raise ValueError("Sampling-plan parent_source_video must be a non-empty string")
        plan_provenance = {
            "source_match_id": str(plan_data.get("source_match_id", "")).strip(),
            "parent_source_video": parent_source_video,
            "parent_source_sha256": parent_source_sha256,
            "parent_source_relation": parent_source_relation,
        }
        frame_requests = annotation_frame_selections(
            frame_count=metadata.frame_count,
            fps=metadata.fps,
            sampling_plan=plan_data,
        )
        plan_sha256 = hashlib.sha256(plan_bytes).hexdigest()
    images_dir = target / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"OpenCV could not open video: {source}")

    images: list[dict[str, Any]] = []
    try:
        for image_id, frame_request in enumerate(frame_requests, start=1):
            frame_index = int(frame_request["frame_index"])
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Could not decode requested source frame {frame_index}")
            timestamp = frame_index / metadata.fps
            filename = f"frame-{frame_index:08d}-{timestamp:010.3f}s.jpg"
            if not cv2.imwrite(str(images_dir / filename), frame):
                raise RuntimeError(f"Could not write annotation image: {filename}")
            images.append(
                {
                    "id": image_id,
                    "file_name": filename,
                    "width": metadata.width,
                    "height": metadata.height,
                    "source_frame_index": frame_index,
                    "source_timestamp_seconds": timestamp,
                    **(
                        {"ball_visibility": "unreviewed"}
                        if task == "ball"
                        else {}
                    ),
                    **(
                        {
                            "sampling_selections": frame_request[
                                "sampling_selections"
                            ],
                            "sampling_selection_ids": [
                                selection["id"]
                                for selection in frame_request["sampling_selections"]
                            ],
                            "sampling_reasons": list(
                                dict.fromkeys(
                                    selection["reason"]
                                    for selection in frame_request[
                                        "sampling_selections"
                                    ]
                                )
                            ),
                        }
                        if "sampling_selections" in frame_request
                        else {}
                    ),
                }
            )
    finally:
        capture.release()

    coco = {
        "info": {
            "description": f"Football Vision Analyzer {task} pilot (UNREVIEWED)",
            "annotation_status": "unreviewed",
            "annotation_task": task,
            "source_sha256": source_sha256,
            **plan_provenance,
            **(
                {"sampling_plan_sha256": plan_sha256}
                if plan_sha256 is not None
                else {}
            ),
        },
        "licenses": [],
        "images": images,
        "annotations": [],
        "categories": list(categories),
    }
    annotation_path = target / "annotations.coco.json"
    annotation_path.write_text(json.dumps(coco, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": "1.0",
        "status": "unreviewed",
        "annotation_task": task,
        "source_video": str(source),
        "source_sha256": coco["info"]["source_sha256"],
        "image_count": len(images),
        "classes": [category["name"] for category in categories],
        "excluded_from_classes": (
            ["coach", "staff", "substitute", "spectator"]
            if task == "roles"
            else ["boot", "sock", "field_marking", "advertising", "discarded_object"]
        ),
        "annotation_file": str(annotation_path),
        **(
            {"sampling_interval_seconds": interval_seconds}
            if plan_data is None
            else {
                "sampling_mode": "plan",
                "sampling_plan": str(plan_path),
                "sampling_plan_sha256": plan_sha256,
                "sampling_plan_definition": plan_data,
                "sampling_segment_count": len(plan_data.get("segments", [])),
                "explicit_timestamp_count": len(plan_data.get("timestamps", [])),
                **plan_provenance,
            }
        ),
    }
    (target / "batch-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return target


def prelabel_annotation_batch(
    batch_dir: str | Path,
    *,
    detector: Detector | None = None,
    detector_config: DetectorConfig | None = None,
    threshold: float = 0.15,
    maximum_proposals_per_image: int | None = None,
    replace_unreviewed: bool = False,
) -> dict[str, int]:
    """Add task-specific COCO proposals without claiming that labels are reviewed."""
    target = Path(batch_dir).expanduser().resolve()
    annotation_path = target / "annotations.coco.json"
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    task = str(data.get("info", {}).get("annotation_task", "roles"))
    _categories_for_task(task)
    existing_annotations = data.get("annotations", [])
    if existing_annotations:
        safely_replaceable = (
            data.get("info", {}).get("annotation_status") == "unreviewed"
            and all(item.get("proposal_status") for item in existing_annotations)
        )
        if not replace_unreviewed or not safely_replaceable:
            raise ValueError("Annotation file is not empty; refusing to replace existing labels")
    if maximum_proposals_per_image is not None and maximum_proposals_per_image < 1:
        raise ValueError("maximum_proposals_per_image must be at least one")
    if task == "ball" and maximum_proposals_per_image is None:
        maximum_proposals_per_image = 3
    if detector is not None and detector_config is not None:
        raise ValueError("Provide either detector or detector_config, not both")
    prelabel_provenance: dict[str, Any] = {}
    ball_proposal_status = "unreviewed_generic_ball"
    if detector_config is not None:
        if task != "ball":
            raise ValueError("A custom detector_config is supported only for ball prelabels")
        if detector_config.checkpoint_path is None:
            raise ValueError("Ball prelabel detector_config needs a trained checkpoint_path")
        if detector_config.expected_class_names != ["ball"]:
            raise ValueError(
                "Ball prelabel checkpoint must declare expected_class_names ['ball']"
            )
        if set(detector_config.class_map) != {0}:
            raise ValueError("Ball prelabel checkpoint must map only runtime class ID 0")
        checkpoint = Path(detector_config.checkpoint_path).expanduser().resolve()
        if not checkpoint.is_file():
            raise ValueError(f"Ball prelabel checkpoint does not exist: {checkpoint}")
        detector_config = replace(
            detector_config,
            checkpoint_path=str(checkpoint),
            threshold=threshold,
            class_map={0: "ball_proposal"},
            class_thresholds={0: threshold},
        )
        prelabel_provenance = {
            "source_class_id": 0,
            "proposal_status": "unreviewed_trained_ball",
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": _source_hash(checkpoint),
            "expected_class_names": ["ball"],
            "inference_resolution": detector_config.inference_resolution,
        }
        from football_vision.detection.rfdetr import RFDETRDetector

        detector = RFDETRDetector(detector_config)
        ball_proposal_status = "unreviewed_trained_ball"
    if detector is None:
        from football_vision.detection.rfdetr import RFDETRDetector

        source_class_id = 37 if task == "ball" else 1
        proposal_label = "ball_proposal" if task == "ball" else "person_proposal"
        detector = RFDETRDetector(
            DetectorConfig(
                backend="rfdetr",
                model_size="small",
                threshold=threshold,
                class_map={source_class_id: proposal_label},
                tiled_class_ids=[source_class_id] if task == "ball" else [],
                tile_rows=2,
                tile_columns=2,
                tile_overlap_ratio=0.20,
            )
        )
        prelabel_provenance = {
            "source_class_id": source_class_id,
            "proposal_status": (
                "unreviewed_generic_ball"
                if task == "ball"
                else "unreviewed_generic_person"
            ),
            "checkpoint_path": None,
            "checkpoint_sha256": None,
            "expected_class_names": [],
            "inference_resolution": None,
        }

    annotations: list[dict[str, Any]] = []
    for image_record in data.get("images", []):
        image_path = target / "images" / image_record["file_name"]
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"Could not read annotation image: {image_path}")
        proposals = detector.detect(
            frame,
            frame_index=int(image_record["source_frame_index"]),
            timestamp_seconds=float(image_record["source_timestamp_seconds"]),
        )
        if task == "ball":
            proposals = class_aware_nms(proposals, iou_threshold=0.30)
            proposals = sorted(
                proposals, key=lambda item: item.confidence, reverse=True
            )[:maximum_proposals_per_image]
        for proposal in proposals:
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_record["id"],
                    "category_id": 1,
                    "bbox": [
                        proposal.bbox.x1,
                        proposal.bbox.y1,
                        proposal.bbox.width,
                        proposal.bbox.height,
                    ],
                    "area": proposal.bbox.width * proposal.bbox.height,
                    "iscrowd": 0,
                    "score": proposal.confidence,
                    "proposal_status": (
                        ball_proposal_status if task == "ball" else "unreviewed_generic_person"
                    ),
                }
            )
    data["annotations"] = annotations
    data.setdefault("info", {})["annotation_status"] = "unreviewed"
    data["info"]["prelabel_model"] = detector.name
    data["info"]["prelabel_threshold"] = threshold
    data["info"]["prelabel_detector"] = prelabel_provenance
    annotation_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    manifest_path = target / "batch-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["prelabel_model"] = detector.name
    manifest["prelabel_threshold"] = threshold
    manifest["prelabel_detector"] = prelabel_provenance
    manifest["proposal_count"] = len(annotations)
    manifest["proposal_policy"] = (
        {
            "class_aware_nms_iou": 0.30,
            "maximum_per_image": maximum_proposals_per_image,
            "status": "unreviewed",
        }
        if task == "ball"
        else {"status": "unreviewed"}
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"images": len(data.get("images", [])), "proposals": len(annotations)}


def validate_coco_file(
    path: str | Path,
    *,
    require_reviewed: bool = True,
    task: str = "roles",
    allow_negative_only: bool = False,
) -> dict[str, int]:
    annotation_path = Path(path).expanduser().resolve()
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    categories = _categories_for_task(task)
    recorded_task = data.get("info", {}).get("annotation_task")
    if recorded_task is not None and recorded_task != task:
        raise ValueError(
            f"Annotation task is {recorded_task!r}, but {task!r} was requested"
        )
    expected = {(item["id"], item["name"]) for item in categories}
    actual = {(item.get("id"), item.get("name")) for item in data.get("categories", [])}
    if actual != expected or len(data.get("categories", [])) != len(expected):
        raise ValueError(f"Categories must be exactly {sorted(expected)}")
    if require_reviewed and data.get("info", {}).get("annotation_status") != "reviewed":
        raise ValueError("Annotations are not marked reviewed; training is blocked")

    images = data.get("images", [])
    image_ids = [item.get("id") for item in images]
    if (not images or any(not isinstance(value, int) or isinstance(value, bool)
                          for value in image_ids)
            or len(image_ids) != len(set(image_ids))):
        raise ValueError("Dataset must contain images with unique IDs")
    for image in images:
        if any(not isinstance(image.get(key), int) or isinstance(image.get(key), bool)
               or image[key] <= 0 for key in ("width", "height")):
            raise ValueError(f"Image {image['id']} must have positive integer dimensions")
    valid_image_ids = set(image_ids)
    images_by_id = {item["id"]: item for item in images}
    valid_categories = {item["id"] for item in categories}
    annotation_ids: set[int] = set()
    class_counts = {item["name"]: 0 for item in categories}
    names_by_id = {item["id"]: item["name"] for item in categories}
    ball_counts_by_image: dict[int, int] = {}
    for annotation in data.get("annotations", []):
        annotation_id = annotation.get("id")
        if (not isinstance(annotation_id, int) or isinstance(annotation_id, bool)
                or annotation_id in annotation_ids):
            raise ValueError("Every annotation must have a unique integer ID")
        annotation_ids.add(annotation_id)
        image_id = annotation.get("image_id")
        if isinstance(image_id, bool) or image_id not in valid_image_ids:
            raise ValueError(f"Annotation {annotation_id} references an unknown image")
        category_id = annotation.get("category_id")
        if isinstance(category_id, bool) or category_id not in valid_categories:
            raise ValueError(f"Annotation {annotation_id} uses an unsupported class")
        bbox = annotation.get("bbox")
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                       and math.isfinite(value) for value in bbox)
            or bbox[0] < 0
            or bbox[1] < 0
            or bbox[2] <= 0
            or bbox[3] <= 0
        ):
            raise ValueError(f"Annotation {annotation_id} has an invalid COCO bbox")
        image = images_by_id[image_id]
        if bbox[0] + bbox[2] > image["width"] or bbox[1] + bbox[3] > image["height"]:
            raise ValueError(f"Annotation {annotation_id} extends outside its image")
        expected_area = float(bbox[2] * bbox[3])
        area = annotation.get("area")
        if area is not None and (
            not isinstance(area, (int, float))
            or isinstance(area, bool)
            or not math.isfinite(area)
            or abs(float(area) - expected_area) > max(1.0, expected_area * 0.01)
        ):
            raise ValueError(f"Annotation {annotation_id} area does not match its bbox")
        if require_reviewed and annotation.get("proposal_status") is not None:
            raise ValueError(
                f"Annotation {annotation_id} is still an unreviewed model proposal"
            )
        if task == "ball":
            ball_counts_by_image[image_id] = ball_counts_by_image.get(image_id, 0) + 1
            if require_reviewed and ball_counts_by_image[image_id] > 1:
                raise ValueError(
                    f"Image {image_id} has more than one active-match-ball annotation"
                )
        class_counts[names_by_id[category_id]] += 1
    if task == "ball" and require_reviewed:
        for image in images:
            image_id = image["id"]
            visibility = image.get("ball_visibility")
            if image.get("review_status") != "reviewed":
                raise ValueError(f"Image {image_id} has not been reviewed")
            if visibility not in BALL_REVIEWED_STATES:
                raise ValueError(
                    f"Image {image_id} has invalid ball_visibility {visibility!r}"
                )
            annotation_count = ball_counts_by_image.get(image_id, 0)
            if visibility in BALL_VISIBLE_STATES and annotation_count != 1:
                raise ValueError(
                    f"Image {image_id} is marked {visibility!r} but does not have one ball box"
                )
            if visibility in BALL_NOT_VISIBLE_STATES and annotation_count != 0:
                raise ValueError(
                    f"Image {image_id} is marked {visibility!r} but has a ball box"
                )
    if allow_negative_only and (
        task != "ball" or not require_reviewed
        or data.get("info", {}).get("annotation_kind") != "reviewed_hard_negative_crops"
        or annotation_ids
        or any(image.get("ball_visibility") != "out_of_frame" for image in images)
    ):
        raise ValueError("Negative-only batches require explicitly reviewed ball-absent crops")
    identity_only = (
        task == "ball"
        and data.get("info", {}).get("annotation_kind") == "active_ball_identity_review"
        and data.get("info", {}).get("generic_detector_training_allowed") is False
        and bool(data.get("spare_ball_annotations"))
    )
    if identity_only:
        for spare in data["spare_ball_annotations"]:
            image = images_by_id.get(spare.get("image_id"))
            box = spare.get("bbox")
            if (
                image is None or spare.get("role") != "spare_ball"
                or not isinstance(box, list) or len(box) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)
                or box[0] < 0 or box[1] < 0 or box[2] <= 0 or box[3] <= 0
                or box[0] + box[2] > image["width"]
                or box[1] + box[3] > image["height"]
            ):
                raise ValueError("Invalid spare-ball identity annotation")
    if require_reviewed and not annotation_ids and not allow_negative_only and not identity_only:
        raise ValueError("Reviewed annotations cannot be empty")
    return {"images": len(images), "annotations": len(annotation_ids), **class_counts}
