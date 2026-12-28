"""Controlled CPU-only continuation or challenger diagnostic, with exact baseline replay."""

import argparse
import json
from dataclasses import replace

from diagnose_clip_misses import AUDIT, JOB, LABELS, ROOT, iou

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.detection import class_aware_nms
from football_vision.tracking import BallTracker
from football_vision.training.integrity import _verify_review_export, sha256_file


def main(challenger=False, output_prefix=None):
    manifest = json.loads((JOB / "manifest.json").read_text())
    path = JOB / "raw-detections.jsonl"
    assert sha256_file(path) == manifest["summaries"]["raw_detections_sha256"]
    _verify_review_export(LABELS)
    audit = json.loads(AUDIT.read_text())
    assert sha256_file(LABELS) == audit["reviewed_labels_sha256"]
    data = json.loads(LABELS.read_text())
    boxes = {a["image_id"]: a["bbox"] for a in data["annotations"]}
    excluded = set(audit["identity_recheck_frames"] + audit["tightness_recheck_frames"])
    truth = {
        i["source_frame_index"]: boxes[i["id"]]
        for i in data["images"]
        if i["id"] in boxes and i["source_frame_index"] not in excluded
    }
    config = load_config(ROOT / "configs/soccertrack-117092-low-floor.json")
    old_settings = dict(manifest["configuration"]["ball_tracking"])
    old_settings.setdefault("challenger_recovery_enabled", False)
    assert config.to_dict()["ball_tracking"] == old_settings
    video = manifest["video"]
    pitch = PitchRegionFilter(config.field_filter, width=video["width"], height=video["height"])
    prepared = []
    for row in map(json.loads, path.read_text().splitlines()):
        ds = [Detection.from_dict(d) for d in row["detections"]]
        people = class_aware_nms([d for d in ds if d.label == "player"], iou_threshold=0.3)
        balls = class_aware_nms([d for d in ds if d.label == "ball"], iou_threshold=0.3)
        accepted, _ = pitch.partition(people)
        on_field, _ = pitch.partition(balls)
        ids = {d.detection_id for d in on_field if d.participant_status == "on_field"}
        prepared.append((row, balls, accepted, ids))
    original = {
        d["frame_index"]: d["detection_id"]
        for d in map(json.loads, (JOB / "detections.jsonl").read_text().splitlines())
        if d["label"] == "ball" and d["track_id"] is not None
    }
    reports = []
    settings = (
        ((0.3, False), (0.3, True)) if challenger else ((0.3, False), (0.5, False), (0.74, False))
    )
    prefix = output_prefix or (
        "human-crops-challenger" if challenger else "human-crops-continuation"
    )
    for floor, recovery in settings:
        tracker = BallTracker(
            replace(
                config.ball_tracking,
                minimum_confidence=floor,
                challenger_recovery_enabled=recovery,
                foot_zone_reacquisition_minimum_confidence=max(
                    floor, config.ball_tracking.foot_zone_reacquisition_minimum_confidence
                ),
            ),
            frame_width=video["width"],
            frame_height=video["height"],
        )
        chosen = {}
        for row, balls, people, ids in prepared:
            if row["frame_index"] in manifest["summaries"]["scene_cut_frames"]:
                tracker.reset()
            selected = tracker.update(
                balls,
                timestamp_seconds=row["timestamp_seconds"],
                participant_detections=people,
                allowed_start_ids=ids,
            )
            if selected:
                chosen[row["frame_index"]] = selected[0].to_dict()
        if (
            floor == 0.3
            and not recovery
            and {f: d["detection_id"] for f, d in chosen.items()} != original
        ):
            raise ValueError("Baseline replay does not reproduce original; stop comparison")
        matched = sum(
            f in chosen and iou(chosen[f]["bbox"], box) >= 0.5 for f, box in truth.items()
        )
        wrong = sum(f in chosen and iou(chosen[f]["bbox"], box) < 0.5 for f, box in truth.items())
        reports.append(
            {
                "continuation_floor": floor,
                "challenger_recovery": recovery,
                "matched": matched,
                "missed": len(truth) - matched,
                "wrong_boxes": wrong,
                "marker_frames_not_accuracy": len(chosen),
            }
        )
        if recovery:
            with (ROOT / "outputs/reports" / f"{prefix}-selected-v2.json").open("x") as h:
                json.dump(list(chosen.values()), h, indent=2)
    result = {
        "baseline_exactly_reproduced": True,
        "results": reports,
        "raw_sha256": sha256_file(path),
        "labels_sha256": sha256_file(LABELS),
        "production_changed": False,
        "tracker_sha256": sha256_file(ROOT / "src/football_vision/tracking/ball.py"),
        "experiment": "challenger recovery" if challenger else "continuation confidence floor",
        "limitations": "Post-hoc experiment on one training clip, not generalization. 120 positive frames scored. No predictions/interpolation inserted.",
    }
    with (ROOT / "outputs/reports" / f"{prefix}-probe-v2.json").open("x") as h:
        json.dump(result, h, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenger", action="store_true")
    args = parser.parse_args()
    main(challenger=args.challenger)
