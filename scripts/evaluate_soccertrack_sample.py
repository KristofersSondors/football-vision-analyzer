"""Development-only frame matching for imported SoccerTrack MOT clips."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from football_vision.training.integrity import sha256_file


def match_boxes(truth, predicted, threshold=0.5):
    """Maximize valid match count, then IoU, without reusing any box."""
    if len(truth) == 0 or len(predicted) == 0:
        return []
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    top = np.maximum(truth[:, None, :2], predicted[None, :, :2])
    bottom = np.minimum(truth[:, None, 2:], predicted[None, :, 2:])
    intersection = np.prod(np.maximum(0, bottom - top), axis=2)
    areas_a = np.prod(truth[:, 2:] - truth[:, :2], axis=1)
    areas_b = np.prod(predicted[:, 2:] - predicted[:, :2], axis=1)
    iou = intersection / np.maximum(areas_a[:, None] + areas_b[None, :] - intersection, 1e-12)
    valid = iou >= threshold
    score = valid * (min(len(truth), len(predicted)) + 1 + iou)
    a, b = linear_sum_assignment(-score)
    return [(int(i), int(j)) for i, j in zip(a, b) if valid[i, j]]


def evaluate(job, sample, *, frame_start=0, frame_end=None):
    manifest = json.loads((job / "manifest.json").read_text(encoding="utf-8"))
    imported = json.loads((sample / "import-manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "succeeded" or manifest["source_sha256"] != imported["video_sha256"]:
        raise ValueError("Expected a completed job using the imported video")
    if manifest["configuration"].get("ball_controls"):
        raise ValueError("Guided jobs are not autonomous evaluations")
    labels = sample / "117092.txt"
    if sha256_file(labels) != imported["labels_sha256"]:
        raise ValueError("Labels changed after import")
    rows = np.loadtxt(labels, delimiter=",")
    by_frame = defaultdict(list)
    ball_frames = set()
    for line in (job / "detections.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if not record["field_filter_accepted"] or record["participant_status"] == "off_field":
            continue
        if record["track_id"] is None:
            continue
        if record["label"] == "player":
            by_frame[record["frame_index"]].append(record)
        elif record["label"] == "ball":
            ball_frames.add(record["frame_index"])
    stride = manifest["configuration"]["processing"]["every_n_frames"]
    count = manifest["counters"]["processed_frames"]
    stop = count * stride if frame_end is None else frame_end
    if (
        type(frame_start) is not int
        or type(stop) is not int
        or not 0 <= frame_start < stop <= count * stride
    ):
        raise ValueError("Evaluation frame interval is outside processed coverage")
    frames = [f for f in range(0, count * stride, stride) if frame_start <= f < stop]
    if not frames:
        raise ValueError("Evaluation interval contains no sampled frames")
    tp = fp = fn = switches = 0
    last = {}
    identities = defaultdict(set)
    frame_counts = []
    for frame in frames:
        gt = rows[rows[:, 0] == frame]
        if len(gt) != 22:
            raise ValueError(f"Incomplete ground truth at {frame}")
        predictions = by_frame[frame]
        boxes = [[r["bbox"][k] for k in ("x1", "y1", "x2", "y2")] for r in predictions]
        truth = gt[:, 2:6].copy()
        truth[:, 2:] += truth[:, :2]
        matches = match_boxes(truth, boxes)
        tp += len(matches)
        fp += len(predictions) - len(matches)
        fn += len(gt) - len(matches)
        frame_counts.append(len(matches))
        for i, j in matches:
            identity = int(gt[i, 1])
            track = predictions[j]["track_id"]
            previous = last.get(identity)
            if previous and previous[0] == frame - stride and previous[1] != track:
                switches += 1
            last[identity] = (frame, track)
            identities[identity].add(track)
    return {
        "job": str(job.resolve()),
        "processed_frames": count,
        "evaluated_frames": len(frames),
        "frame_interval": {"start_inclusive": frame_start, "end_exclusive": stop},
        "protocol": "One-to-one maximum-cardinality IoU>=0.5 matching, tracked/display-eligible people only",
        "source_sha256": manifest["source_sha256"],
        "labels_sha256": imported["labels_sha256"],
        "matched_player_boxes": tp,
        "missed_player_boxes": fn,
        "unmatched_person_boxes": fp,
        "player_box_recall": tp / (tp + fn),
        "matched_fraction_of_person_predictions": tp / (tp + fp) if tp + fp else None,
        "mean_matched_players_per_frame": float(np.mean(frame_counts)),
        "consecutive_matched_frame_id_changes": switches,
        "track_ids_per_ground_truth_player": {str(i): sorted(identities[i]) for i in range(1, 23)},
        "ball_marker_frames": len(ball_frames.intersection(frames)),
        "limitations": [
            "Development sample from publisher training split; not an independent benchmark.",
            "Unmatched people can include referees or staff, which the supplied labels omit.",
            "ID-change count is a simple consecutive-frame diagnostic, not HOTA or IDF1.",
            "Ball marker coverage is NOT ball accuracy; no ball ground truth is supplied.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--frame-start", type=int, default=0)
    parser.add_argument("--frame-end", type=int)
    args = parser.parse_args()
    result = evaluate(args.job, args.sample, frame_start=args.frame_start, frame_end=args.frame_end)
    suffix = (
        f"-{args.frame_start}-{args.frame_end if args.frame_end is not None else 'end'}"
        if args.frame_start or args.frame_end is not None
        else ""
    )
    output = args.job / f"player-development-evaluation{suffix}.json"
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))
