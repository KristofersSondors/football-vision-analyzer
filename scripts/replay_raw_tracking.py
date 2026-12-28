"""Replay unmodified cached model predictions through new tracking settings.

Restricted to fixed-camera, manually bounded, unclassified development jobs.
No model inference is performed; source and prediction hashes bind each replay.
"""

import argparse
import inspect
import json
import math
from dataclasses import replace
from pathlib import Path

from evaluate_soccertrack_sample import evaluate

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.detection import class_aware_nms
from football_vision.tracking import BallTracker, ByteTrackAdapter
from football_vision.training.integrity import sha256_file


def replay(source_job, config_path, output, sample):
    original = json.loads((source_job / "manifest.json").read_text(encoding="utf-8"))
    config = load_config(config_path)
    if original["status"] != "succeeded" or original["configuration"].get("ball_controls"):
        raise ValueError("Only completed autonomous raw-prediction jobs can be replayed")
    if (
        config.classification.enabled
        or config.role_classification.enabled
        or config.global_analysis.enabled
    ):
        raise ValueError("Replay does not support team, role or global analysis")
    if config.field_filter.enabled and config.field_filter.strategy != "manual":
        raise ValueError("Replay supports only fixed manual pitch boundaries")
    if config.ball_tracking.require_on_field_start and not config.field_filter.enabled:
        raise ValueError("On-field acquisition requires a pitch boundary")
    if not config.tracking.enabled or not config.ball_tracking.enabled:
        raise ValueError("Replay requires both trackers enabled")
    if config.ball_detector is None or config.ball_tracking.label != "ball":
        raise ValueError("Replay requires a separate ball detector with label 'ball'")
    if set(config.detector.class_map.values()) != {"player"} or set(
        config.ball_detector.class_map.values()
    ) != {"ball"}:
        raise ValueError("Replay supports only player and ball detector labels")
    for key in ("scene_cut_detection", "scene_cut_threshold"):
        if (
            config.to_dict()["global_analysis"][key]
            != original["configuration"]["global_analysis"][key]
        ):
            raise ValueError("Replay must preserve scene-cut settings")
    cut_frames = set(original["summaries"]["scene_cut_frames"])
    for key in ("detector", "ball_detector"):
        old = dict(original["configuration"][key])
        new = dict(config.to_dict()[key])
        old.pop("nms_iou_threshold", None)
        new.pop("nms_iou_threshold", None)
        # JSON keys are strings, whereas dataclass class maps use integers.
        if json.loads(json.dumps(new)) != old:
            raise ValueError(f"Replay cannot change cached {key} inference settings")
    old_processing = original["configuration"]["processing"]
    if (
        config.processing.every_n_frames != old_processing["every_n_frames"]
        or config.processing.max_frames != old_processing["max_frames"]
    ):
        raise ValueError("Replay must preserve source frame sampling")
    if sha256_file(Path(original["source_video"])) != original["source_sha256"]:
        raise ValueError("Source video changed")
    raw_path = source_job / "raw-detections.jsonl"
    raw_hash = sha256_file(raw_path)
    if raw_hash != original["summaries"]["raw_detections_sha256"]:
        raise ValueError("Raw prediction checksum mismatch")
    video = original["video"]
    pitch = PitchRegionFilter(config.field_filter, width=video["width"], height=video["height"])
    people_tracker = ByteTrackAdapter(
        config.tracking, frame_rate=video["fps"] / config.processing.every_n_frames
    )
    ball_tracker = BallTracker(
        config.ball_tracking, frame_width=video["width"], frame_height=video["height"]
    )
    output.mkdir(parents=True, exist_ok=False)
    state = {
        "status": "running",
        "kind": "raw-prediction-tracker-replay",
        "source_video": original["source_video"],
        "source_sha256": original["source_sha256"],
        "video": video,
        "configuration": config.to_dict(),
        "source_job": str(source_job.resolve()),
        "raw_detections_sha256": raw_hash,
        "source_manifest_sha256": sha256_file(source_job / "manifest.json"),
        "replay_script_sha256": sha256_file(Path(__file__)),
        "implementation_sha256": {
            "ball_tracker": sha256_file(Path(inspect.getfile(BallTracker))),
            "player_tracker": sha256_file(Path(inspect.getfile(ByteTrackAdapter))),
            "config": sha256_file(Path(inspect.getfile(load_config))),
        },
        "counters": {"processed_frames": 0},
    }
    try:
        with (
            raw_path.open(encoding="utf-8") as source,
            (output / "detections.jsonl").open("x", encoding="utf-8") as destination,
        ):
            for line in source:
                batch = json.loads(line)
                index = state["counters"]["processed_frames"]
                if batch["frame_index"] != index * config.processing.every_n_frames:
                    raise ValueError("Missing, duplicate or reordered raw frame")
                records = [Detection.from_dict(item) for item in batch["detections"]]
                if any(
                    item.track_id is not None or item.frame_index != batch["frame_index"]
                    for item in records
                ):
                    raise ValueError("Expected raw, untracked observations for this frame")
                timestamp = batch["timestamp_seconds"]
                if not math.isfinite(timestamp) or not math.isclose(
                    timestamp, batch["frame_index"] / video["fps"], abs_tol=1e-6
                ):
                    raise ValueError("Raw timestamp does not match source frame timing")
                if any(
                    d.label not in {"player", "ball"} or d.timestamp_seconds != timestamp
                    for d in records
                ):
                    raise ValueError("Unsupported label or inconsistent raw observation timestamp")
                if batch["frame_index"] in cut_frames:
                    people_tracker.reset()
                    ball_tracker.reset()
                people = class_aware_nms(
                    [d for d in records if d.label == "player"],
                    iou_threshold=config.detector.nms_iou_threshold,
                )
                balls = class_aware_nms(
                    [d for d in records if d.label == "ball"],
                    iou_threshold=config.ball_detector.nms_iou_threshold,
                )
                accepted, rejected = (
                    pitch.partition(people) if config.field_filter.enabled else (people, [])
                )
                accepted = [replace(d, field_filter_accepted=True) for d in accepted]
                rejected = [replace(d, field_filter_accepted=False) for d in rejected]
                tracked = people_tracker.update(
                    sorted(accepted + rejected, key=lambda d: d.detection_id),
                    timestamp_seconds=timestamp,
                )
                known = {d.detection_id for d in tracked}
                retained_rejections = [d for d in rejected if d.detection_id not in known]
                start_ids = None
                tracking_ids = None
                if config.field_filter.enabled:
                    on_field, _ = pitch.partition(balls)
                    tracking_ids = {d.detection_id for d in on_field}
                if config.ball_tracking.require_on_field_start:
                    start_ids = {
                        d.detection_id for d in on_field if d.participant_status == "on_field"
                    }
                selected = ball_tracker.update(
                    balls,
                    timestamp_seconds=timestamp,
                    participant_detections=accepted,
                    allowed_start_ids=start_ids,
                    allowed_tracking_ids=tracking_ids,
                )
                for detection in tracked + retained_rejections + selected:
                    destination.write(json.dumps(detection.to_dict()) + "\n")
                state["counters"]["processed_frames"] += 1
        if state["counters"]["processed_frames"] != original["counters"]["processed_frames"]:
            raise ValueError("Incomplete raw prediction cache")
        state["status"] = "succeeded"
    except BaseException as exc:
        state.update(status="failed", error=str(exc))
        raise
    finally:
        (output / "manifest.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    metrics = evaluate(output, sample)
    (output / "player-development-evaluation.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in metrics.items() if k != "track_ids_per_ground_truth_player"}, indent=2
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-job", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    args = parser.parse_args()
    replay(args.source_job, args.config, args.output, args.sample)
