from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import replace
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

from football_vision.calibration import (
    DynamicPitchRegionFilter,
    PitchRegionFilter,
    fit_pitch_color_profile,
)
from football_vision.classification import (
    GoalkeeperRoleAssigner,
    KitColorTeamClassifier,
    ReciprocalTeamSwapResolver,
)
from football_vision.classification.kit_prototypes import PrototypeKitClassifier
from football_vision.common.config import PipelineConfig
from football_vision.common.schemas import Detection, JobManifest, VideoMetadata
from football_vision.context import CameraMotionCompensator, profile_video
from football_vision.context.camera_motion import SceneCutDetector
from football_vision.detection import class_aware_nms
from football_vision.detection.base import Detector
from football_vision.detection.factory import create_detector
from football_vision.ingestion import iter_video_frames, probe_video
from football_vision.reporting import AnnotatedVideoWriter, TrackTrailRenderer, draw_detections
from football_vision.reporting.video import draw_ball_status
from football_vision.tracking import BallTracker, ByteTrackAdapter
from football_vision.tracking.active_ball import ActiveBallTracker, load_controls
from football_vision.tracking.player_appearance import AppearanceByteTrackAdapter


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _namespace_detections(detections: list[Detection], *, namespace: str) -> list[Detection]:
    """Keep detection IDs unique when independent detector instances are composed."""

    return [
        replace(detection, detection_id=f"{namespace}:{detection.detection_id}")
        for detection in detections
    ]


def _finalize_detections(
    path: Path,
    team_assignments: dict[int, tuple[str, float, bool]],
    role_assignments: dict[int, tuple[str, float]],
    *,
    ball_label: str,
    track_id_resolver: Callable[[int, int], int] | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    temporary = path.with_suffix(path.suffix + ".final")
    team_counts: dict[str, int] = {}
    role_counts: dict[str, int] = {}
    with (
        path.open("r", encoding="utf-8") as source,
        temporary.open("w", encoding="utf-8") as destination,
    ):
        for line in source:
            record = json.loads(line)
            track_id = record.get("track_id")
            is_participant = record.get("label") != ball_label
            if is_participant and track_id is not None and track_id_resolver is not None:
                raw_track_id = int(track_id)
                track_id = track_id_resolver(raw_track_id, int(record["frame_index"]))
                record["raw_track_id"] = raw_track_id
                record["track_id"] = track_id
            if is_participant and track_id is not None and track_id in team_assignments:
                label, confidence, conflict = team_assignments[track_id]
                if conflict and record.get("team_conflict", False):
                    label, confidence = "unknown", 0.0
                record["team_label"] = label
                record["team_confidence"] = confidence
                record["team_conflict"] = conflict
            if is_participant and track_id is not None and track_id in role_assignments:
                role, confidence = role_assignments[track_id]
                record["role"] = role
                record["role_confidence"] = confidence
            if (
                is_participant
                and record.get("field_filter_accepted", True)
                and record["participant_status"] != "off_field"
            ):
                team = record["team_label"]
                role = record["role"]
                team_counts[team] = team_counts.get(team, 0) + 1
                role_counts[role] = role_counts.get(role, 0) + 1
            destination.write(json.dumps(record, sort_keys=True) + "\n")
    temporary.replace(path)
    return team_counts, role_counts


def _iter_detection_batches(path: Path) -> Iterator[tuple[int, list[Detection]]]:
    current_frame: int | None = None
    batch: list[Detection] = []
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            detection = Detection.from_dict(json.loads(line))
            if current_frame is not None and detection.frame_index != current_frame:
                yield current_frame, batch
                batch = []
            current_frame = detection.frame_index
            batch.append(detection)
    if current_frame is not None:
        yield current_frame, batch


def _render_final_video(
    source: Path,
    detections_path: Path,
    annotated_path: Path,
    metadata: VideoMetadata,
    config: PipelineConfig,
    *,
    scene_cut_frames: set[int] | None = None,
    expected_processed_frames: int | None = None,
) -> int:
    trail_renderer = TrackTrailRenderer(
        config.tracking.trail_length,
        config.tracking.trail_smoothing_alpha,
        show_player_trails=config.render.show_player_trails,
        show_ball_trail=config.render.show_ball_trail,
    )
    motion_compensator = (
        CameraMotionCompensator(
            max_points=config.global_analysis.motion_feature_points,
            scene_cut_threshold=config.global_analysis.scene_cut_threshold,
        )
        if config.global_analysis.camera_motion_compensation
        else None
    )
    batches = iter(_iter_detection_batches(detections_path))
    current_batch = next(batches, None)
    scene_cuts = 0
    rendered_frames = 0
    with AnnotatedVideoWriter(
        annotated_path, metadata, config.processing.every_n_frames
    ) as video_writer:
        for packet in iter_video_frames(
            source,
            every_n_frames=config.processing.every_n_frames,
            max_frames=(
                expected_processed_frames
                if expected_processed_frames is not None
                else config.processing.max_frames
            ),
        ):
            detections: list[Detection] = []
            if current_batch is not None and current_batch[0] == packet.frame_index:
                detections = current_batch[1]
                current_batch = next(batches, None)
            render_detections = [
                detection
                for detection in detections
                if detection.field_filter_accepted
                and detection.participant_status != "off_field"
                and (config.render.show_untracked or detection.track_id is not None)
            ]
            motion_update = (
                motion_compensator.update(packet.image) if motion_compensator is not None else None
            )
            if packet.frame_index in (scene_cut_frames or set()) or (
                motion_update is not None and motion_update.scene_cut
            ):
                trail_renderer.reset()
                scene_cuts += 1
            rendered = trail_renderer.draw(
                packet.image,
                detections,
                coord_transform=(
                    motion_update.transformation if motion_update is not None else None
                ),
            )
            rendered = draw_detections(
                rendered,
                render_detections,
                show_confidence=config.render.show_confidence,
            )
            if config.ball_tracking.enabled:
                rendered = draw_ball_status(rendered, render_detections)
            video_writer.write(rendered)
            rendered_frames += 1
    if expected_processed_frames is not None and rendered_frames != expected_processed_frames:
        raise RuntimeError(
            f"Incomplete render: wrote {rendered_frames} of {expected_processed_frames} "
            "analyzed frames; the source could not be decoded consistently on the second pass"
        )
    return scene_cuts


def run_analysis(
    video_path: str | Path,
    config: PipelineConfig,
    *,
    detector: Detector | None = None,
    ball_controls_path: Path | None = None,
) -> Path:
    if config.ball_tracking.require_on_field_start and not config.field_filter.enabled:
        raise ValueError("On-field ball acquisition requires an enabled pitch filter")
    source = Path(video_path).expanduser().resolve()
    metadata = probe_video(source)
    source_hash = sha256_file(source)
    controls = None
    controls_hash = None
    if ball_controls_path is not None:
        if not config.ball_tracking.enabled:
            raise ValueError("Ball controls require enabled ball tracking")
        controls_hash = sha256_file(ball_controls_path)
        controls = load_controls(
            ball_controls_path,
            source_sha256=source_hash,
            width=metadata.width,
            height=metadata.height,
            stride=config.processing.every_n_frames,
            frame_count=min(
                metadata.frame_count,
                config.processing.max_frames * config.processing.every_n_frames
                if config.processing.max_frames
                else metadata.frame_count,
            ),
        )
        if sha256_file(ball_controls_path) != controls_hash:
            raise ValueError("Ball controls changed while loading; retry with a saved snapshot")
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    job_id = f"{timestamp}-{source_hash[:10]}"
    output_root = Path(config.output_root).expanduser().resolve()
    job_dir = output_root / job_id
    suffix = 1
    while job_dir.exists():
        job_dir = output_root / f"{job_id}-{suffix}"
        suffix += 1
    job_dir.mkdir(parents=True)

    manifest_path = job_dir / "manifest.json"
    detections_path = job_dir / "detections.jsonl"
    annotated_path = job_dir / "annotated.mp4"
    global_profile_path = job_dir / "global-profile.json"
    pitch_profile_path = job_dir / "pitch-profile.json"
    manifest = JobManifest(
        job_id=job_dir.name,
        source_video=str(source),
        source_sha256=source_hash,
        status="running",
        video=metadata.to_dict(),
        configuration=config.to_dict(),
    )
    _write_json(manifest_path, manifest.to_dict())

    processed_frames = 0
    raw_detection_count = 0
    tracked_observation_count = 0
    unique_track_ids: set[int] = set()
    raw_ball_candidate_count = 0
    duplicate_detection_count = 0
    ball_observation_count = 0
    ball_visible_frames = 0
    maximum_observed_ball_gap_seconds = 0.0
    previous_ball_timestamp: float | None = None
    missing_ball_run = 0
    maximum_missing_ball_run = 0
    ball_confidences: list[float] = []
    offline_partial_candidates: list[Detection] = []
    offline_on_field_ids: set[str] = set()
    offline_foot_ids: set[str] = set()
    camera_scene_cuts = 0
    scene_cut_frames: set[int] = set()
    scene_cut_detector = (
        SceneCutDetector(config.global_analysis.scene_cut_threshold)
        if config.global_analysis.scene_cut_detection or controls is not None
        else None
    )
    excluded_off_field = 0
    excluded_uncertain_field = 0
    uncertain_field_observations = 0
    try:
        if config.global_analysis.enabled:
            global_profile = profile_video(source, metadata, config.global_analysis)
            _write_json(global_profile_path, global_profile)
            manifest.outputs["global_profile"] = str(global_profile_path)
            manifest.summaries["global_profile"] = global_profile

        selected_detector = detector or create_detector(config.detector)
        manifest.configuration["detector_runtime_name"] = selected_detector.name
        if config.ball_detector is not None and any(
            label != config.ball_tracking.label for label in config.ball_detector.class_map.values()
        ):
            raise ValueError("ball_detector may map only the configured ball_tracking label")
        if config.corroborated_detail.enabled:
            from football_vision.detection.corroborated_detail_detector import (
                CorroboratedDetailDetector,
            )

            selected_ball_detector = CorroboratedDetailDetector.from_config(
                config.ball_detector, config.corroborated_detail
            )
            manifest.warnings.append(
                "Research-only corroborated detail enabled; added observations pass field filtering. Multiple supported objects cause abstention; automatic spare-ball identity is not guaranteed."
            )
        elif config.motion_detail.enabled:
            from football_vision.detection.motion_detail_detector import MotionDetailDetector

            selected_ball_detector = MotionDetailDetector.from_config(
                config.ball_detector, config.motion_detail
            )
            manifest.warnings.append(
                "Experimental research-only motion-detail recovery enabled; no automatic spare-ball identity guarantee."
            )
        else:
            selected_ball_detector = (
                create_detector(config.ball_detector) if config.ball_detector is not None else None
            )
        manifest.configuration["ball_detector_runtime_name"] = (
            selected_ball_detector.name
            if selected_ball_detector is not None
            else "shared-main-detector"
        )
        tracker = None
        if config.tracking.enabled:
            tracker_type = (AppearanceByteTrackAdapter
                            if config.tracking.backend == "bytetrack-appearance"
                            else ByteTrackAdapter)
            tracker = tracker_type(
                config.tracking,
                frame_rate=metadata.fps / config.processing.every_n_frames,
            )
        manifest.configuration["tracker_runtime_name"] = (
            tracker.name if tracker is not None else "disabled"
        )
        ball_tracker = (
            BallTracker(
                config.ball_tracking,
                frame_width=metadata.width,
                frame_height=metadata.height,
            )
            if config.ball_tracking.enabled
            else None
        )
        if controls is not None:
            ball_tracker = ActiveBallTracker(
                config.ball_tracking,
                frame_width=metadata.width,
                frame_height=metadata.height,
                events=controls,
                fps=metadata.fps,
            )
            manifest.configuration["ball_controls"] = {
                "path": str(ball_controls_path.resolve()),
                "sha256": controls_hash,
                "events": controls,
                "provenance": "Human-directed controls, not autonomous detection accuracy",
            }
        manifest.configuration["ball_tracker_runtime_name"] = (
            ball_tracker.name if ball_tracker is not None else "disabled"
        )
        classifier = (
            (PrototypeKitClassifier(config.classification)
             if config.classification.backend == "kit-prototypes"
             else KitColorTeamClassifier(config.classification))
            if config.classification.enabled else None
        )
        identity_resolver = (
            ReciprocalTeamSwapResolver(config.classification)
            if classifier is not None and config.classification.identity_repair_enabled
            else None
        )
        manifest.configuration["classification_runtime_name"] = (
            classifier.name if classifier is not None else "disabled"
        )
        manifest.configuration["identity_repair_runtime_name"] = (
            "reciprocal-team-swap-offline-v1" if identity_resolver is not None else "disabled"
        )
        manifest.configuration["camera_motion_runtime_name"] = (
            "sparse-optical-flow-homography-v1"
            if config.global_analysis.camera_motion_compensation
            else "disabled"
        )
        manifest.configuration["camera_motion_scope"] = "rendering-only"
        if isinstance(tracker, AppearanceByteTrackAdapter):
            manifest.configuration["camera_motion_scope"] = "player-association-and-rendering"
        if config.global_analysis.camera_motion_compensation and not isinstance(tracker, AppearanceByteTrackAdapter):
            manifest.warnings.append(
                "Camera-motion compensation currently stabilizes displayed trail history only. "
                "Player and ball association still use image coordinates; fast pans/zoom "
                "can fragment tracks."
            )
        pitch_filter = None
        if config.field_filter.enabled:
            if config.field_filter.strategy == "manual":
                pitch_filter = PitchRegionFilter(
                    config.field_filter,
                    width=metadata.width,
                    height=metadata.height,
                )
            else:
                pitch_profile = fit_pitch_color_profile(source, metadata, config.field_filter)
                _write_json(pitch_profile_path, pitch_profile.to_dict())
                manifest.outputs["pitch_profile"] = str(pitch_profile_path)
                pitch_filter = DynamicPitchRegionFilter(
                    config.field_filter,
                    pitch_profile,
                    width=metadata.width,
                    height=metadata.height,
                    fps=metadata.fps / config.processing.every_n_frames,
                )
        manifest.configuration["field_filter_runtime_name"] = (
            pitch_filter.name if pitch_filter is not None else "disabled"
        )
        if isinstance(pitch_filter, DynamicPitchRegionFilter):
            manifest.warnings.append(
                "Automatic participant filtering learns turf color from whole-video samples, "
                "then estimates a visible pitch boundary in each frame. It is image geometry, "
                "not metric pitch calibration, and falls back conservatively when confidence "
                "is low. Clearly off-field ball candidates cannot continue the active-ball track."
            )
        elif pitch_filter is not None:
            manifest.warnings.append(
                "Participant filtering uses a configured image polygon, not metric pitch "
                "calibration; detections near its boundary remain uncertain. Clearly off-field "
                "ball candidates cannot continue the active-ball track."
            )
        role_assigner = (
            GoalkeeperRoleAssigner(config.role_classification)
            if config.role_classification.enabled
            else None
        )
        manifest.configuration["role_runtime_name"] = (
            "goal-zone-dwell-v1" if role_assigner is not None else "disabled"
        )
        if role_assigner is not None:
            manifest.warnings.append(
                "Goalkeeper labels are conservative candidates inferred from unusual kit "
                "and configured goal-zone dwell; they are not a trained role prediction."
            )
        if classifier is not None:
            manifest.warnings.append(
                "Kit-color team labels are an experimental configured-color-vs-light "
                "baseline; unknown labels are expected and referee recognition is not "
                "implemented."
            )
        if identity_resolver is not None:
            manifest.warnings.append(
                "Cross-team identity repair is retrospective and only changes IDs when "
                "two confidently classified opposing tracks exchange appearances after "
                "close contact; same-team identity switches remain unresolved."
            )
        if ball_tracker is not None:
            if config.ball_detector is None:
                ball_source = "the shared main detector"
                configured_ball_labels = config.detector.class_map.values()
            elif config.ball_detector.checkpoint_path is not None:
                ball_source = "a separate football-specific RF-DETR checkpoint"
                configured_ball_labels = config.ball_detector.class_map.values()
            else:
                ball_source = "a separate configured detector"
                configured_ball_labels = config.ball_detector.class_map.values()
            manifest.warnings.append(
                f"Ball tracking uses {ball_source} plus motion gating. Missing "
                "observations are left missing rather than invented, so an interrupted "
                "ball trail is expected."
            )
            if config.ball_tracking.label not in configured_ball_labels:
                manifest.warnings.append(
                    "Ball tracking is enabled, but its selected detector does not contain "
                    f"the label {config.ball_tracking.label!r}."
                )
        if config.detector.backend == "demo":
            manifest.warnings.append(
                "Demo detector was used. These detections are for pipeline testing only."
            )
        with ExitStack() as stack:
            detection_file = stack.enter_context(detections_path.open("w", encoding="utf-8"))
            raw_file = None
            if config.processing.save_raw_detections:
                raw_path = job_dir / "raw-detections.jsonl"
                raw_file = stack.enter_context(raw_path.open("w", encoding="utf-8"))
                manifest.outputs["raw_detections"] = str(raw_path)
            for packet in iter_video_frames(
                source,
                every_n_frames=config.processing.every_n_frames,
                max_frames=config.processing.max_frames,
            ):
                if scene_cut_detector is not None and scene_cut_detector.update(packet.image):
                    scene_cut_frames.add(packet.frame_index)
                    camera_scene_cuts += 1
                    previous_ball_timestamp = None
                    if tracker is not None:
                        tracker.reset()
                    if ball_tracker is not None:
                        ball_tracker.reset()
                    if config.motion_detail.enabled:
                        selected_ball_detector.reset()
                    if isinstance(pitch_filter, DynamicPitchRegionFilter):
                        pitch_filter.reset()
                recovered_ball_ids: set[str] = set()
                main_raw_detections = selected_detector.detect(
                    packet.image,
                    frame_index=packet.frame_index,
                    timestamp_seconds=packet.timestamp_seconds,
                )
                if selected_ball_detector is not None:
                    ball_raw_detections = selected_ball_detector.detect(
                        packet.image,
                        frame_index=packet.frame_index,
                        timestamp_seconds=packet.timestamp_seconds,
                    )
                    if config.corroborated_detail.enabled:
                        recovered_ball_ids = {
                            f"ball:{identifier}" for identifier in
                            getattr(selected_ball_detector,"last_recovered_detection_ids",set())
                        }
                    main_raw_detections = _namespace_detections(
                        main_raw_detections, namespace="main"
                    )
                    ball_raw_detections = _namespace_detections(
                        ball_raw_detections, namespace="ball"
                    )
                    main_detections = class_aware_nms(
                        main_raw_detections,
                        iou_threshold=config.detector.nms_iou_threshold,
                    )
                    ball_detections = class_aware_nms(
                        ball_raw_detections,
                        iou_threshold=config.ball_detector.nms_iou_threshold,
                    )
                    raw_detections = [*main_raw_detections, *ball_raw_detections]
                    postprocessed_detections = sorted(
                        [*main_detections, *ball_detections],
                        key=lambda detection: detection.detection_id,
                    )
                else:
                    raw_detections = main_raw_detections
                    postprocessed_detections = class_aware_nms(
                        raw_detections,
                        iou_threshold=config.detector.nms_iou_threshold,
                    )
                if raw_file is not None:
                    raw_file.write(
                        json.dumps(
                            {
                                "frame_index": packet.frame_index,
                                "timestamp_seconds": packet.timestamp_seconds,
                                "detections": [item.to_dict() for item in raw_detections],
                            }
                        )
                        + "\n"
                    )
                duplicate_detection_count += len(raw_detections) - len(postprocessed_detections)
                ball_candidates = [
                    detection
                    for detection in postprocessed_detections
                    if detection.label == config.ball_tracking.label
                ]
                participant_candidates = [
                    detection
                    for detection in postprocessed_detections
                    if detection.label != config.ball_tracking.label
                ]
                accepted_participant_ids = {
                    detection.detection_id for detection in participant_candidates
                }
                rejected_participant_candidates: list[Detection] = []
                allowed_ball_start_ids = None
                allowed_ball_tracking_ids = None
                if pitch_filter is not None:
                    (
                        accepted_field_candidates,
                        rejected_field_candidates,
                    ) = pitch_filter.partition(
                        [*participant_candidates, *ball_candidates],
                        frame=packet.image,
                        timestamp_seconds=packet.timestamp_seconds,
                    )
                    accepted_participant_candidates = [
                        item for item in accepted_field_candidates
                        if item.label != config.ball_tracking.label
                    ]
                    rejected_participant_candidates = [
                        item for item in rejected_field_candidates
                        if item.label != config.ball_tracking.label
                    ]
                    # Boundary-uncertain balls may continue an existing track, but
                    # only positively on-field balls may start a new one.
                    allowed_ball_tracking_ids = {
                        item.detection_id for item in accepted_field_candidates
                        if item.label == config.ball_tracking.label
                        and (item.detection_id not in recovered_ball_ids or item.participant_status == "on_field")
                    }
                    if config.ball_tracking.require_on_field_start:
                        allowed_ball_start_ids = {
                            item.detection_id for item in accepted_field_candidates
                            if item.label == config.ball_tracking.label
                            and item.participant_status == "on_field"
                        }
                    accepted_participant_candidates = [
                        replace(item, field_filter_accepted=True)
                        for item in accepted_participant_candidates
                    ]
                    rejected_participant_candidates = [
                        replace(item, field_filter_accepted=False)
                        for item in rejected_participant_candidates
                    ]
                    accepted_participant_ids = {
                        detection.detection_id for detection in accepted_participant_candidates
                    }
                    participant_candidates = sorted(
                        [
                            *accepted_participant_candidates,
                            *rejected_participant_candidates,
                        ],
                        key=lambda detection: detection.detection_id,
                    )
                tracked_participant_detections = (
                    tracker.update(
                        participant_candidates,
                        timestamp_seconds=packet.timestamp_seconds,
                        **({"frame": packet.image}
                           if isinstance(tracker, AppearanceByteTrackAdapter) else {}),
                    )
                    if tracker is not None
                    else participant_candidates
                )
                participant_detections = [
                    detection
                    for detection in tracked_participant_detections
                    if detection.detection_id in accepted_participant_ids
                ]
                rejected_detections = [
                    detection
                    for detection in tracked_participant_detections
                    if detection.detection_id not in accepted_participant_ids
                ]
                tracked_detection_ids = {
                    detection.detection_id for detection in tracked_participant_detections
                }
                rejected_detections.extend(
                    detection
                    for detection in rejected_participant_candidates
                    if detection.detection_id not in tracked_detection_ids
                )
                if config.corroborated_detail.partial_contact_offline_confirmation and ball_tracker is not None:
                    contact_people = [item for item in participant_candidates if item.field_filter_accepted]
                    offline_on_field_ids.update(allowed_ball_start_ids or set())
                    offline_foot_ids.update(d.detection_id for d in ball_candidates
                        if ball_tracker._is_in_player_foot_zone(d, contact_people))
                    valid = ball_tracker._valid_candidates(ball_candidates, contact_people, packet.timestamp_seconds)
                    offline_partial_candidates.extend(replace(d, participant_status="on_field", field_filter_accepted=True)
                        for d in valid if "-partial-contact-" in d.detection_id
                        and d.detection_id in (allowed_ball_start_ids or set())
                        and d.detection_id not in offline_foot_ids
                        and any(p.bbox.x1 <= (d.bbox.x1 + d.bbox.x2) / 2 <= p.bbox.x2
                            and p.bbox.y1 <= (d.bbox.y1 + d.bbox.y2) / 2 <= p.bbox.y2
                            and ((d.bbox.y1 + d.bbox.y2) / 2 - p.bbox.y1) / p.bbox.height
                            <= config.ball_tracking.player_overlap_upper_body_fraction for p in contact_people))
                ball_detections = (
                    ball_tracker.update(
                        ball_candidates,
                        timestamp_seconds=packet.timestamp_seconds,
                        participant_detections=[
                            item for item in participant_candidates if item.field_filter_accepted
                        ],
                        allowed_start_ids=allowed_ball_start_ids,
                        allowed_tracking_ids=allowed_ball_tracking_ids,
                    )
                    if ball_tracker is not None
                    else ball_candidates
                )
                if classifier is not None and identity_resolver is not None:
                    identity_resolver.observe(
                        participant_detections,
                        {
                            detection.detection_id: classifier.measure(packet.image, detection)
                            for detection in participant_detections
                        },
                    )
                if classifier is not None:
                    participant_detections = classifier.classify(
                        packet.image, participant_detections
                    )
                if role_assigner is not None:
                    for detection in participant_detections:
                        role_assigner.observe(
                            detection,
                            width=metadata.width,
                            height=metadata.height,
                        )
                detections = [*participant_detections, *ball_detections]
                output_detections = [*detections, *rejected_detections]
                for detection in output_detections:
                    detection_file.write(json.dumps(detection.to_dict(), sort_keys=True) + "\n")
                for detection in detections:
                    if detection.track_id is not None:
                        unique_track_ids.add(detection.track_id)
                processed_frames += 1
                raw_detection_count += len(raw_detections)
                raw_ball_candidate_count += sum(
                    detection.label == config.ball_tracking.label for detection in raw_detections
                )
                ball_observation_count += len(ball_detections)
                if ball_detections:
                    missing_ball_run = 0
                    ball_visible_frames += 1
                    current_ball_timestamp = packet.timestamp_seconds
                    if previous_ball_timestamp is not None:
                        maximum_observed_ball_gap_seconds = max(
                            maximum_observed_ball_gap_seconds,
                            current_ball_timestamp - previous_ball_timestamp,
                        )
                    previous_ball_timestamp = current_ball_timestamp
                    ball_confidences.extend(detection.confidence for detection in ball_detections)
                else:
                    missing_ball_run += 1
                    maximum_missing_ball_run = max(maximum_missing_ball_run, missing_ball_run)
                excluded_off_field += sum(
                    item.participant_status == "off_field" for item in rejected_detections
                )
                excluded_uncertain_field += sum(
                    item.participant_status == "uncertain" for item in rejected_detections
                )
                uncertain_field_observations += sum(
                    detection.participant_status == "uncertain" for detection in output_detections
                )
                tracked_observation_count += sum(
                    detection.track_id is not None for detection in detections
                )

        if processed_frames == 0:
            raise RuntimeError("No frames could be decoded from the video")
        expected_frames = (
            len(range(0, metadata.frame_count, config.processing.every_n_frames))
            if metadata.frame_count > 0
            else None
        )
        if expected_frames is not None and config.processing.max_frames is not None:
            expected_frames = min(expected_frames, config.processing.max_frames)
        if expected_frames is not None and processed_frames < expected_frames:
            manifest.warnings.append(
                f"Partial decode: processed {processed_frames} of {expected_frames} expected "
                "sampled frames. The source may be truncated/corrupt or its frame-count "
                "metadata inaccurate; this result must not be treated as complete coverage."
            )
        team_assignments = classifier.final_track_assignments() if classifier is not None else {}
        if identity_resolver is not None:
            identity_resolver.finalize()
            team_assignments = identity_resolver.repair_team_assignments(team_assignments)
        role_assignments = (
            role_assigner.assign(
                team_assignments,
                track_id_resolver=(
                    identity_resolver.resolve if identity_resolver is not None else None
                ),
            )
            if role_assigner is not None
            else {}
        )
        if isinstance(classifier, PrototypeKitClassifier):
            role_assignments.update(classifier.final_role_assignments())
        if config.corroborated_detail.partial_contact_offline_confirmation:
            from football_vision.tracking.partial_offline import confirm_partial_body_observations

            original_text = detections_path.read_text(encoding="utf-8")
            original_rows = [Detection.from_dict(json.loads(line)) for line in original_text.splitlines()]
            enhanced, offline_report = confirm_partial_body_observations(original_rows, offline_partial_candidates,
                on_field_ids=offline_on_field_ids, foot_ids=offline_foot_ids, cut_frames=scene_cut_frames)
            _write_json(job_dir / "partial-offline-confirmation.json", offline_report)
            _write_json(job_dir / "partial-offline-candidates.json", [d.to_dict() for d in offline_partial_candidates])
            manifest.outputs["partial_offline_confirmation"] = str(job_dir / "partial-offline-confirmation.json")
            manifest.summaries["partial_offline_confirmation"] = offline_report
            delta = offline_report["added_observed_positions"] - offline_report["suppressed_foot_outliers"]
            if offline_report["added_observed_positions"] or offline_report["suppressed_foot_outliers"]:
                backup = job_dir / "detections.forward-only.jsonl"
                with backup.open("x", encoding="utf-8") as handle:
                    handle.write(original_text)
                manifest.outputs["forward_only_detections"] = str(backup)
                temporary = job_dir / "detections.offline.tmp.jsonl"
                with temporary.open("x", encoding="utf-8") as handle:
                    for row in enhanced:
                        handle.write(json.dumps(row.to_dict(), sort_keys=True) + "\n")
                temporary.replace(detections_path)
                tracked_observation_count += delta
                ball_rows = [d for d in enhanced if d.label == config.ball_tracking.label and d.track_id is not None]
                ball_observation_count = len(ball_rows)
                visible = {d.frame_index for d in ball_rows}
                ball_visible_frames = len(visible)
                ball_confidences = [d.confidence for d in ball_rows]
                times = sorted({d.timestamp_seconds for d in ball_rows})
                maximum_observed_ball_gap_seconds = max((b - a for a, b in pairwise(times)), default=0.)
                missing_ball_run = maximum_missing_ball_run = 0
                for index in range(processed_frames):
                    if index * config.processing.every_n_frames in visible:
                        missing_ball_run = 0
                    else:
                        missing_ball_run += 1
                        maximum_missing_ball_run = max(maximum_missing_ball_run, missing_ball_run)
            manifest.warnings.append(
                "Offline partial confirmation uses future observations; only actual detected positions are added. Forward-only records are retained when changed."
            )
        team_label_counts, role_counts = _finalize_detections(
            detections_path,
            team_assignments,
            role_assignments,
            ball_label=config.ball_tracking.label,
            track_id_resolver=(
                identity_resolver.resolve if identity_resolver is not None else None
            ),
        )
        if config.render.enabled:
            _render_final_video(
                source,
                detections_path,
                annotated_path,
                metadata,
                config,
                scene_cut_frames=scene_cut_frames,
                expected_processed_frames=processed_frames,
            )
        manifest.status = "succeeded"
        manifest.counters = {
            "processed_frames": processed_frames,
            "detections": raw_detection_count,
            "tracked_observations": tracked_observation_count,
            "unique_tracks": len(unique_track_ids),
            "camera_scene_cuts": camera_scene_cuts,
            "excluded_off_field_observations": excluded_off_field,
            "excluded_uncertain_field_observations": excluded_uncertain_field,
            "rejected_field_observations": excluded_off_field + excluded_uncertain_field,
            "uncertain_field_observations": uncertain_field_observations,
            "raw_ball_candidates": raw_ball_candidate_count,
            "suppressed_duplicate_detections": duplicate_detection_count,
            "ball_observations": ball_observation_count,
            "ball_visible_frames": ball_visible_frames,
            "ball_observed_frame_fraction": ball_visible_frames / processed_frames,
            "maximum_missing_ball_run_frames": maximum_missing_ball_run,
            "maximum_missing_ball_run_processed_frames": maximum_missing_ball_run,
            "maximum_missing_ball_run_seconds": round(
                maximum_missing_ball_run * config.processing.every_n_frames / metadata.fps, 3
            ),
            "maximum_observed_ball_gap_seconds": round(maximum_observed_ball_gap_seconds, 3),
            "sampling_interval_frames": config.processing.every_n_frames,
        }
        manifest.summaries["team_label_counts"] = team_label_counts
        manifest.summaries["decode_coverage"] = {
            "expected_processed_frames": expected_frames,
            "actual_processed_frames": processed_frames,
            "matches_advertised_frame_count": (
                processed_frames == expected_frames if expected_frames is not None else None
            ),
            "expected_count_basis": "container frame count and configured sampling/limit",
        }
        manifest.summaries["scene_cut_frames"] = sorted(scene_cut_frames)
        if config.motion_detail.enabled:
            manifest.summaries["motion_detail"] = {
                "research_only": True,
                "observed_recoveries_not_estimates": True,
                **selected_ball_detector.statistics,
            }
        if config.corroborated_detail.enabled:
            manifest.summaries["corroborated_detail"] = {
                "research_only":True,
                "partial_contact_enabled":config.corroborated_detail.partial_contact_enabled,
                "observed_recoveries_not_estimates":True,
                "on_field_start_required":True,
                "uncertain_boundary_recoveries_rejected":True,
                "recovery_counts_are_pre_field_filter":True,
                **selected_ball_detector.statistics,
            }
        manifest.summaries["role_counts"] = role_counts
        manifest.summaries["ball_tracking"] = {
            "observed": bool(ball_confidences),
            "mean_confidence": (
                sum(ball_confidences) / len(ball_confidences) if ball_confidences else None
            ),
            "minimum_confidence": min(ball_confidences) if ball_confidences else None,
            "maximum_confidence": max(ball_confidences) if ball_confidences else None,
            "interpolated_observations": 0,
        }
        manifest.summaries["final_team_assignments"] = {
            str(track_id): {
                "label": label,
                "confidence": confidence,
                "mixed_evidence": conflict,
            }
            for track_id, (label, confidence, conflict) in team_assignments.items()
        }
        manifest.summaries["role_assignments"] = {
            str(track_id): {"role": role, "confidence": confidence}
            for track_id, (role, confidence) in role_assignments.items()
        }
        if identity_resolver is not None:
            manifest.summaries["identity_repair"] = identity_resolver.diagnostics()
        if isinstance(pitch_filter, DynamicPitchRegionFilter):
            manifest.summaries["dynamic_pitch_filter"] = pitch_filter.diagnostics()
        manifest.outputs["detections"] = str(detections_path)
        if config.processing.save_raw_detections:
            manifest.summaries["raw_detections_sha256"] = sha256_file(
                job_dir / "raw-detections.jsonl"
            )
        if config.render.enabled:
            manifest.outputs["annotated_video"] = str(annotated_path)
    except Exception as exc:
        manifest.status = "failed"
        manifest.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _write_json(manifest_path, manifest.to_dict())

    return job_dir
