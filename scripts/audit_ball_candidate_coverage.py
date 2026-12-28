"""Diagnose missing markers from a completed raw-cache job, without ground-truth claims."""

import argparse
import json
from pathlib import Path

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import BallTrackingConfig, FieldFilterConfig
from football_vision.common.schemas import Detection
from football_vision.tracking import BallTracker
from football_vision.training.integrity import sha256_file


def audit(job):
    manifest = json.loads((job / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "succeeded":
        raise ValueError("Audit requires a completed job")
    raw_path = job / "raw-detections.jsonl"
    if sha256_file(raw_path) != manifest["summaries"]["raw_detections_sha256"]:
        raise ValueError("Raw predictions changed")
    config = manifest["configuration"]
    field = FieldFilterConfig(**config["field_filter"])
    if not field.enabled or field.strategy != "manual":
        raise ValueError("This diagnostic requires a manual pitch boundary")
    ball = BallTrackingConfig(**config["ball_tracking"])
    video = manifest["video"]
    pitch = PitchRegionFilter(field, width=video["width"], height=video["height"])
    tracker = BallTracker(ball, frame_width=video["width"], frame_height=video["height"])
    records_path = job / "detections.jsonl"
    selected = {
        d["frame_index"]
        for d in map(json.loads, records_path.read_text().splitlines())
        if d["label"] == ball.label
        and d["track_id"] is not None
        and d["field_filter_accepted"]
        and d["participant_status"] != "off_field"
    }
    categories = {
        key: []
        for key in (
            "selected",
            "no_valid_candidate",
            "no_certain_on_field_candidate",
            "unselected_with_on_field_candidate",
        )
    }
    frames = []
    stride = config["processing"]["every_n_frames"]
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        batch = json.loads(line)
        index = batch["frame_index"]
        if index != len(frames) * stride:
            raise ValueError("Raw cache frame ordering is incomplete")
        raw = [Detection.from_dict(d) for d in batch["detections"]]
        people, _ = pitch.partition([d for d in raw if d.label != ball.label])
        # Older raw caches omit the batch timestamp. Empty legacy batches have
        # no candidates, so their fallback time cannot affect this static check.
        timestamp = batch.get("timestamp_seconds", raw[0].timestamp_seconds if raw else 0.0)
        candidates = tracker._valid_candidates(
            [d for d in raw if d.label == ball.label], people, timestamp_seconds=timestamp
        )
        inside, _ = pitch.partition(candidates)
        certain = [d for d in inside if d.participant_status == "on_field"]
        if index in selected:
            category = "selected"
        elif not candidates:
            category = "no_valid_candidate"
        elif not certain:
            category = "no_certain_on_field_candidate"
        else:
            category = "unselected_with_on_field_candidate"
        categories[category].append(index)
        frames.append(
            {
                "frame_index": index,
                "category": category,
                "valid_candidates": len(candidates),
                "certain_on_field_candidates": len(certain),
            }
        )
    if len(frames) != manifest["counters"]["processed_frames"]:
        raise ValueError("Raw cache coverage differs from the completed job")
    return {
        "source_job": str(job.resolve()),
        "source_sha256": manifest["source_sha256"],
        "raw_sha256": sha256_file(raw_path),
        "detections_sha256": sha256_file(records_path),
        "counts": {k: len(v) for k, v in categories.items()},
        "frame_indices": categories,
        "frames": frames,
        "limitations": [
            "Candidate availability is not correct-ball availability or accuracy.",
            "Off-field candidates can validly continue an established ball track.",
            "Geometry check uses raw participant boxes; this is a diagnostic, not an exact tracker replay.",
            "Tracker history is not replayed; continuation-only occlusion allowances are not measured.",
            "No labels are loaded or created. Unselected does not mean the ball is absent.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.job)
    with (args.job / "ball-candidate-coverage.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result["counts"], indent=2))
