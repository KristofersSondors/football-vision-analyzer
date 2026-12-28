"""Experimental second-pass crop inference on short gaps in a completed tracking job.

Original observations are immutable. No annotations are loaded. This is not new
player tracking and does not change the default detector or train a model.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import UTC, datetime
from math import hypot
from pathlib import Path

from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.context.camera_motion import SceneCutDetector
from football_vision.detection import create_detector
from football_vision.ingestion import iter_video_frames, probe_video
from football_vision.pipeline import _render_final_video, sha256_file
from football_vision.tracking.active_ball import load_controls
from football_vision.tracking.ball_recovery import (
    BallRecoveryConfig,
    bounded_gaps,
    recover_frame,
    supported_recoveries,
)


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> Path:
    job = args.source_job.resolve()
    manifest_path = job / "manifest.json"
    original = json.loads(manifest_path.read_text(encoding="utf-8"))
    if original["status"] != "succeeded":
        raise ValueError("Source job must have succeeded")
    if original.get("kind") in {"experimental-ball-gap-recovery", "guided-ball-gap-recovery"}:
        raise ValueError("Use the original job, not recovered boxes as new recovery anchors")
    source = Path(original["source_video"])
    if sha256_file(source) != original["source_sha256"]:
        raise ValueError("Source video checksum changed")
    metadata = probe_video(source)
    config = load_config(args.config)
    count = (
        original.get("processed_frames")
        if original.get("kind") == "cpu-postprocessing-replay"
        else original.get("counters", {}).get("processed_frames")
    )
    if type(count) is not int or count < 1:
        raise ValueError("Source job must declare a positive processed frame count")
    stride = config.processing.every_n_frames
    if stride != original["configuration"]["processing"]["every_n_frames"]:
        raise ValueError("Sampling must match source job")
    if config.processing.max_frames not in (None, count):
        raise ValueError("Frame limit must match source job")
    if config.ball_detector is None or not config.ball_tracking.enabled:
        raise ValueError("Separate ball detector and ball tracking are required")
    if (
        config.ball_tracking.label != "ball"
        or set(config.ball_detector.class_map.values()) != {"ball"}
        or config.ball_detector.checkpoint_path is None
    ):
        raise ValueError("Recovery requires a checkpoint trained with the ball-only class map")
    config = replace(config, processing=replace(config.processing, max_frames=count))
    recovery = BallRecoveryConfig(
        crop_size=args.crop_size,
        crop_width_ratio=getattr(args, "crop_width_ratio", None),
        maximum_gap_seconds=getattr(args, "maximum_gap_seconds", 0.6),
        minimum_confidence=getattr(args, "minimum_confidence", 0.74),
        minimum_anchor_confidence=getattr(args, "minimum_anchor_confidence", None),
    )
    checkpoint = Path(config.ball_detector.checkpoint_path)
    source_records = job / "detections.jsonl"
    records = [
        Detection.from_dict(json.loads(line))
        for line in source_records.read_text(encoding="utf-8").splitlines()
    ]
    if len({item.detection_id for item in records}) != len(records):
        raise ValueError("Source detection IDs must be unique")
    if any(
        item.frame_index % stride or not 0 <= item.frame_index < count * stride for item in records
    ):
        raise ValueError("Source observations lie outside the analyzed interval")
    if any(
        abs(item.timestamp_seconds - item.frame_index / metadata.fps) > 1e-5 for item in records
    ):
        raise ValueError("Source timestamps differ from the video sampling clock")
    balls = [item for item in records if item.label == "ball"]
    guided = (
        original.get("kind") == "guided-ball-replay"
        or bool(original["configuration"].get("ball_controls"))
        or any(
            item.detection_id.startswith(("manual-active-", "assistant-active-"))
            for item in records
        )
    )
    controls_path = job / "active-ball-controls.json"
    controls_hash, controls = None, {}
    if guided:
        if not controls_path.is_file():
            raise ValueError("Guided recovery requires an exported controls snapshot")
        controls_hash = sha256_file(controls_path)
        if controls_hash != original.get("controls_sha256"):
            raise ValueError("Guided controls snapshot checksum changed")
        controls = load_controls(
            controls_path,
            source_sha256=original["source_sha256"],
            width=metadata.width,
            height=metadata.height,
            stride=stride,
            frame_count=count * stride,
        )
    if any(
        not item.field_filter_accepted or item.participant_status == "off_field" for item in balls
    ):
        raise ValueError("Source ball observations must be display eligible")
    output = args.output_root.resolve() / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=False)
    project = Path(__file__).resolve().parents[1]
    code_paths = [Path(__file__).resolve(), *sorted((project / "src").rglob("*.py"))]
    manifest = {
        "schema_version": "1.0",
        "status": "running",
        "kind": "guided-ball-gap-recovery" if guided else "experimental-ball-gap-recovery",
        "source_job": str(job),
        "source_manifest_sha256": sha256_file(manifest_path),
        "source_records_sha256": sha256_file(source_records),
        "source_video": str(source),
        "source_sha256": original["source_sha256"],
        "video": metadata.to_dict(),
        "configuration": config.to_dict(),
        "recovery_configuration": asdict(recovery),
        "checkpoint_sha256": sha256_file(checkpoint),
        "command": sys.argv,
        "code_sha256": {str(path.relative_to(project)): sha256_file(path) for path in code_paths},
        "limitations": [
            "Reuses original player tracks and ball observations unchanged.",
            "New boxes are actual crop detections, not interpolated observations.",
            "Original wrong anchors may still cause wrong recovery; inspect and evaluate.",
            "Not independent testing or evidence of perfect tracking.",
        ],
    }
    if guided:
        manifest["configuration"]["ball_controls"] = {
            "path": str(controls_path),
            "sha256": controls_hash,
            "provenance": "User/assistant-guided recovery; excluded from autonomous evaluation",
        }
        write_json(
            output / "active-ball-controls.json",
            json.loads(controls_path.read_text(encoding="utf-8")),
        )
        manifest["controls_sha256"] = sha256_file(output / "active-ball-controls.json")
    write_json(output / "manifest.json", manifest)
    try:
        cuts = set()
        cut_detector = SceneCutDetector(config.global_analysis.scene_cut_threshold)
        decoded = 0
        for packet in iter_video_frames(source, every_n_frames=stride, max_frames=count):
            decoded += 1
            if cut_detector.update(packet.image):
                cuts.add(packet.frame_index)
        if decoded != count:
            raise RuntimeError("Source decode count no longer matches completed job")
        # An explicit lost control forbids propagation across that boundary.
        barriers = cuts | {index for index, event in controls.items() if event["action"] == "lost"}
        gaps = bounded_gaps(balls, stride=stride, cuts=barriers, config=recovery)
        frame_gap = {
            index: number
            for number, (left, right) in enumerate(gaps)
            for index in range(left.frame_index + stride, right.frame_index, stride)
        }
        print(f"Examining {len(frame_gap)} missing frames in {len(gaps)} bounded gaps", flush=True)
        detector_config = replace(
            config.ball_detector,
            threshold=recovery.minimum_confidence,
            class_thresholds={
                key: recovery.minimum_confidence for key in config.ball_detector.class_map
            },
            tiled_class_ids=[],
        )
        detector = create_detector(detector_config) if frame_gap else None
        proposals = defaultdict(list)
        examined = 0
        with (output / "crop-candidates.jsonl").open("w", encoding="utf-8") as evidence:
            for packet in iter_video_frames(source, every_n_frames=stride, max_frames=count):
                number = frame_gap.get(packet.frame_index)
                if number is None:
                    continue
                left, right = gaps[number]
                selected, candidates = recover_frame(
                    packet.image,
                    detector=detector,
                    left=left,
                    right=right,
                    frame_index=packet.frame_index,
                    timestamp_seconds=packet.timestamp_seconds,
                    config=recovery,
                )
                evidence.write(
                    json.dumps(
                        {
                            "frame_index": packet.frame_index,
                            "anchors": [left.frame_index, right.frame_index],
                            "proposed_id": selected.detection_id if selected else None,
                            "candidates": [item.to_dict() for item in candidates],
                        }
                    )
                    + "\n"
                )
                if selected is not None:
                    proposals[number].append(selected)
                examined += 1
                if examined % 20 == 0:
                    print(f"Crop inference {examined}/{len(frame_gap)}", flush=True)
        if examined != len(frame_gap):
            raise RuntimeError("Incomplete crop inference decode")
        added = []
        for number, (left, right) in enumerate(gaps):
            added.extend(
                supported_recoveries(
                    proposals[number],
                    left=left,
                    right=right,
                    stride=stride,
                    diagonal=hypot(metadata.width, metadata.height),
                    config=recovery,
                )
            )
        merged = sorted([*records, *added], key=lambda item: (item.frame_index, item.detection_id))
        if len({item.detection_id for item in merged}) != len(merged):
            raise ValueError("Recovery detection IDs collide with source observations")
        detections_path = output / "detections.jsonl"
        with detections_path.open("w", encoding="utf-8") as destination:
            for item in merged:
                destination.write(json.dumps(item.to_dict(), sort_keys=True) + "\n")
        present = {item.frame_index for item in [*balls, *added]}
        maximum_missing = current_missing = 0
        for index in range(0, count * stride, stride):
            current_missing = 0 if index in present else current_missing + 1
            maximum_missing = max(maximum_missing, current_missing)
        manifest["counters"] = {
            "processed_frames": count,
            "original_ball_observations": len(balls),
            "recovered_ball_observations": len(added),
            "crop_inference_frames": examined,
            "ball_observation_count": len(balls) + len(added),
            "ball_observed_frame_fraction": len(present) / count,
            "maximum_missing_ball_run_processed_frames": maximum_missing,
            "maximum_missing_ball_run_seconds": maximum_missing * stride / metadata.fps,
        }
        manifest["recovered_frame_indices"] = sorted(item.frame_index for item in added)
        manifest["scene_cut_frames"] = sorted(cuts)
        if not args.no_render:
            print("Rendering observed-only trails", flush=True)
            _render_final_video(
                source,
                detections_path,
                output / "annotated.mp4",
                metadata,
                config,
                scene_cut_frames=cuts,
                expected_processed_frames=count,
            )
        manifest["records_sha256"] = sha256_file(detections_path)
        if manifest["code_sha256"] != {
            str(path.relative_to(project)): sha256_file(path) for path in code_paths
        }:
            raise RuntimeError("Recovery source code changed during execution")
        if (
            sha256_file(source_records) != manifest["source_records_sha256"]
            or sha256_file(manifest_path) != manifest["source_manifest_sha256"]
            or sha256_file(source) != manifest["source_sha256"]
            or sha256_file(checkpoint) != manifest["checkpoint_sha256"]
        ):
            raise RuntimeError("Recovery inputs changed during execution")
        if guided and sha256_file(controls_path) != controls_hash:
            raise RuntimeError("Guided controls changed during execution")
        manifest["status"] = "succeeded"
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        raise
    finally:
        write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest["counters"], indent=2), flush=True)
    print(f"Output: {output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-job", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/audit-recovery-ball"))
    crop = parser.add_mutually_exclusive_group()
    crop.add_argument("--crop-size", type=int, default=512)
    crop.add_argument(
        "--crop-width-ratio",
        type=float,
        help="Scale the square search crop with source video width, e.g. 0.4",
    )
    parser.add_argument(
        "--maximum-gap-seconds",
        type=float,
        default=0.6,
        help="Experimental anchor-gap limit; no interpolation is emitted",
    )
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument(
        "--minimum-confidence",
        type=float,
        default=0.74,
        help="Minimum actual crop-detection confidence",
    )
    parser.add_argument(
        "--minimum-anchor-confidence",
        type=float,
        help="Independent endpoint confidence; defaults to detection threshold",
    )
    run(parser.parse_args())
