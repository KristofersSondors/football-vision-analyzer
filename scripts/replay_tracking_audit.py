"""CPU-only postprocessing replay of saved detector/tracker observations.

This is not detector inference, tracker re-evaluation, or an accuracy benchmark.
Source records and videos are read only; each run writes a new audit directory.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import cv2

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
from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.context.camera_motion import SceneCutDetector
from football_vision.ingestion import iter_video_frames, probe_video
from football_vision.pipeline import _finalize_detections, _render_final_video, sha256_file


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _ball_signature(detection: Detection) -> tuple[object, ...]:
    return (
        detection.detection_id, detection.frame_index, detection.timestamp_seconds,
        detection.track_id, detection.confidence, detection.bbox,
    )


def replay(args: argparse.Namespace) -> Path:
    job = args.source_job.resolve()
    previous_path = job / "manifest.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    if previous["status"] != "succeeded":
        raise ValueError("Only a successfully completed source job can be replayed")
    source = Path(previous["source_video"])
    metadata = probe_video(source)
    if sha256_file(source) != previous["source_sha256"]:
        raise ValueError("Source video does not match the saved job checksum")
    config = load_config(args.config)
    processed_count = previous["counters"]["processed_frames"]
    previous_processing = previous["configuration"]["processing"]
    if config.processing.every_n_frames != previous_processing["every_n_frames"]:
        raise ValueError("Replay sampling must match the source job")
    if config.processing.max_frames not in (None, processed_count):
        raise ValueError("Replay frame limit must match the source job")
    config = replace(config, processing=replace(config.processing, max_frames=processed_count))
    source_records_path = job / "detections.jsonl"
    records = [
        Detection.from_dict(json.loads(line))
        for line in source_records_path.read_text(encoding="utf-8").splitlines()
    ]
    if len({item.detection_id for item in records}) != len(records):
        raise ValueError("Source detection IDs must be unique")
    by_frame: dict[int, list[Detection]] = defaultdict(list)
    for detection in records:
        by_frame[detection.frame_index].append(detection)
    expected_frames = {
        index * config.processing.every_n_frames for index in range(processed_count)
    }
    if not set(by_frame).issubset(expected_frames):
        raise ValueError("Saved detections contain frames outside the replay interval")

    output = args.output_root.resolve() / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = output / "manifest.json"
    manifest: dict[str, object] = {
        "status": "running",
        "kind": "cpu-postprocessing-replay",
        "source_job": str(job),
        "source_manifest_sha256": sha256_file(previous_path),
        "source_records_sha256": sha256_file(source_records_path),
        "source_video": str(source),
        "source_sha256": previous["source_sha256"],
        "configuration": config.to_dict(),
        "configuration_path": str(args.config.resolve()),
        "configuration_sha256": sha256_file(args.config),
        "command": sys.argv,
        "python": sys.version,
        "ffmpeg": str(args.ffmpeg.resolve()),
        "reused_detector": previous["configuration"].get("detector_runtime_name"),
        "reused_ball_detector": previous["configuration"].get("ball_detector_runtime_name"),
        "reused_ball_checkpoint": previous["configuration"].get("ball_detector", {}).get(
            "checkpoint_path"
        ),
        "limitations": [
            "Reuses saved v3 detector boxes, raw person track IDs and emitted ball observations.",
            "No detector inference, GPU work, model training or new ball tracking is performed.",
            "This is not an independent accuracy test or evidence of perfect tracking.",
            "Missing ball observations and original detector/tracker errors remain unchanged.",
            "Team colors and fixed goal-zone role assignments remain heuristic.",
            "Camera-cut reset behavior requires new tracking; this replay refuses detected cuts.",
        ],
    }
    project = Path(__file__).resolve().parents[1]
    code_paths = [Path(__file__).resolve()]
    for folder in ("calibration", "classification", "common", "reporting", "ingestion"):
        code_paths.extend(sorted((project / "src/football_vision" / folder).glob("*.py")))
    code_paths.extend([
        project / "src/football_vision/pipeline.py",
        project / "src/football_vision/context/camera_motion.py",
    ])
    code_hashes = {str(path.relative_to(project)): sha256_file(path) for path in code_paths}
    manifest["code_sha256"] = code_hashes
    _write_json(manifest_path, manifest)
    try:
        classifier = KitColorTeamClassifier(config.classification)
        resolver = ReciprocalTeamSwapResolver(config.classification)
        role_assigner = GoalkeeperRoleAssigner(config.role_classification)
        field_filter = None
        if config.field_filter.enabled:
            if config.field_filter.strategy == "manual":
                field_filter = PitchRegionFilter(
                    config.field_filter, width=metadata.width, height=metadata.height
                )
            else:
                profile = fit_pitch_color_profile(source, metadata, config.field_filter)
                _write_json(output / "pitch-profile.json", profile.to_dict())
                field_filter = DynamicPitchRegionFilter(
                    config.field_filter, profile, width=metadata.width, height=metadata.height,
                    fps=metadata.fps / config.processing.every_n_frames,
                )
        cuts = SceneCutDetector(config.global_analysis.scene_cut_threshold)
        detections_path = output / "detections.jsonl"
        replayed_frames = 0
        rejected_counts: Counter[str] = Counter()
        with detections_path.open("w", encoding="utf-8") as destination:
            for packet in iter_video_frames(
                source, every_n_frames=config.processing.every_n_frames,
                max_frames=processed_count,
            ):
                if cuts.update(packet.image):
                    raise ValueError(
                        f"Detected a cut at frame {packet.frame_index}; run fresh tracking"
                    )
                balls = [
                    item for item in by_frame[packet.frame_index]
                    if item.label == config.ball_tracking.label
                ]
                people = [
                    replace(
                        item,
                        track_id=item.raw_track_id if item.raw_track_id is not None else item.track_id,
                        raw_track_id=None, team_label="unknown", team_confidence=0,
                        team_conflict=False, role="player", role_confidence=0,
                        participant_status="unfiltered", field_filter_accepted=True,
                    )
                    for item in by_frame[packet.frame_index]
                    if item.label != config.ball_tracking.label
                ]
                accepted, rejected = (
                    field_filter.partition(
                        people, frame=packet.image, timestamp_seconds=packet.timestamp_seconds
                    )
                    if field_filter is not None else (people, [])
                )
                rejected = [replace(item, field_filter_accepted=False) for item in rejected]
                rejected_counts.update(item.participant_status for item in rejected)
                if config.classification.enabled:
                    resolver.observe(
                        accepted,
                        {item.detection_id: classifier.measure(packet.image, item) for item in accepted},
                    )
                    accepted = classifier.classify(packet.image, accepted)
                if config.role_classification.enabled:
                    for item in accepted:
                        role_assigner.observe(item, width=metadata.width, height=metadata.height)
                for item in sorted([*accepted, *rejected, *balls], key=lambda item: item.detection_id):
                    destination.write(json.dumps(item.to_dict(), sort_keys=True) + "\n")
                replayed_frames += 1
                if replayed_frames % 100 == 0:
                    print(f"Replayed {replayed_frames}/{processed_count} frames", flush=True)
        if replayed_frames != processed_count:
            raise RuntimeError("Decoded frame count does not match the saved job")
        assignments = (
            resolver.repair_team_assignments(classifier.final_track_assignments())
            if config.classification.enabled else {}
        )
        roles = (
            role_assigner.assign(assignments, track_id_resolver=resolver.resolve)
            if config.role_classification.enabled else {}
        )
        teams, role_counts = _finalize_detections(
            detections_path, assignments, roles, ball_label=config.ball_tracking.label,
            track_id_resolver=resolver.resolve if config.classification.enabled else None,
        )
        finalized = [
            Detection.from_dict(json.loads(line))
            for line in detections_path.read_text(encoding="utf-8").splitlines()
        ]
        original_balls = sorted(
            _ball_signature(item) for item in records if item.label == config.ball_tracking.label
        )
        replayed_balls = sorted(
            _ball_signature(item) for item in finalized if item.label == config.ball_tracking.label
        )
        if original_balls != replayed_balls or len(finalized) != len(records):
            raise RuntimeError("Replay changed record count or saved ball observations")
        original_measurements = {
            item.detection_id: (item.frame_index, item.timestamp_seconds, item.confidence, item.bbox)
            for item in records
        }
        replayed_measurements = {
            item.detection_id: (item.frame_index, item.timestamp_seconds, item.confidence, item.bbox)
            for item in finalized
        }
        if original_measurements != replayed_measurements:
            raise RuntimeError("Replay changed saved detector measurements")
        annotated = output / "annotated.mp4"
        print("Rendering fixed postprocessing preview", flush=True)
        _render_final_video(source, detections_path, annotated, metadata, config, scene_cut_frames=set())
        h264 = output / "football-vision-france-audit-replay-h264.mp4"
        subprocess.run(
            [str(args.ffmpeg.resolve()), "-hide_banner", "-loglevel", "error", "-n",
             "-i", str(annotated), "-an", "-c:v", "libx264", "-crf", "20", "-preset", "fast",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(h264)],
            check=True,
        )
        capture = cv2.VideoCapture(str(h264))
        decoded_output = 0
        try:
            while capture.read()[0]:
                decoded_output += 1
        finally:
            capture.release()
        if decoded_output != processed_count:
            raise RuntimeError("Rendered output does not contain all replayed frames")
        rendered_people = [
            item for item in finalized
            if item.label != config.ball_tracking.label and item.field_filter_accepted
            and item.participant_status != "off_field"
            and (config.render.show_untracked or item.track_id is not None)
        ]
        if code_hashes != {str(path.relative_to(project)): sha256_file(path) for path in code_paths}:
            raise RuntimeError("Replay source code changed during execution; rerun for provenance")
        manifest.update({
            "status": "succeeded", "processed_frames": replayed_frames,
            "decoded_h264_frames": decoded_output, "saved_records": len(records),
            "replayed_records": len(finalized), "unchanged_ball_observations": len(replayed_balls),
            "scene_cut_frames": [], "rejected_participant_observations": dict(rejected_counts),
            "accepted_team_counts": teams, "accepted_role_counts": role_counts,
            "rendered_team_counts": dict(Counter(item.team_label for item in rendered_people)),
            "rendered_role_counts": dict(Counter(item.role for item in rendered_people)),
            "final_team_assignments": assignments, "role_assignments": roles,
            "identity_repair": resolver.diagnostics(),
            "outputs": {
                path.name: {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
                for path in (detections_path, annotated, h264)
            },
        })
        if isinstance(field_filter, DynamicPitchRegionFilter):
            manifest["pitch_filter"] = field_filter.diagnostics()
        report = (
            "# France–USA CPU audit replay\n\n"
            "This preview reuses saved v3 detector boxes, person track IDs and emitted ball "
            "observations. It reruns the current participant filter, team/role classification, "
            "finalization and renderer. It is **not new trained-model inference or an "
            "independent accuracy test**. The original job is preserved.\n\n"
            f"Source job: `{job}`\n\n"
            f"Verified: {replayed_frames} source frames and {decoded_output} decoded H264 frames; "
            f"all {len(records)} records retained; all {len(replayed_balls)} emitted ball "
            "observations preserved exactly. No camera cuts were detected.\n\n"
            f"Rejected participant observations: {dict(rejected_counts)}.\n\n"
            f"Accepted team observations (including untracked): {teams}.\n\n"
            f"Rendered team observations: {dict(Counter(item.team_label for item in rendered_people))}.\n\n"
            f"Rendered roles: {dict(Counter(item.role for item in rendered_people))}.\n\n"
            "Goalkeeper labels remain fixed goal-zone hypotheses. Separate goalkeeper tracklets "
            "are not a claim of re-identifying the same individual. Unknown team labels preserve "
            "unresolved evidence. Missing balls, missed people and original tracker errors remain. "
            "The saved ball observations have not been revalidated against ground truth.\n\n"
            "`manifest.json` records source/config/code/output checksums and label counts. "
            "The reusable entry point is `scripts/replay_tracking_audit.py --help`.\n"
        )
        (output / "PROVENANCE.md").write_text(report, encoding="utf-8")
    except Exception as exc:
        manifest.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        _write_json(manifest_path, manifest)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-job", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/audit-replay-france"))
    parser.add_argument("--ffmpeg", type=Path, required=True)
    args = parser.parse_args()
    if not args.ffmpeg.is_file():
        parser.error("--ffmpeg must name an installed executable")
    print(replay(args), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
