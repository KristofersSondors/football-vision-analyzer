"""Freeze the next check, measure baseline identity metrics and locate switch examples."""

import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from evaluate_soccertrack_sample import match_boxes

from football_vision.common.schemas import Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.pipeline import sha256_file

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/player-tracking/deliverables-v1/night-selected-job"
OUT = ROOT / "outputs/player-tracking/identity-audit-v1"
LABELS = ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt"
TRACKEVAL = ROOT / "outputs/dependencies/TrackEval"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "frozen-check-plan.json").write_text(
        json.dumps(
            {
                "development_frames": [0, 250],
                "confirmation_frames": [1500, 1750],
                "match": "117092",
                "endpoint_convention": "end-exclusive",
                "limits": "Confirmation is a separate time segment from the same publisher-training "
                "match, not an unseen game. Do not tune on its identity scores. "
                "Candidate must retain all existing detector boxes/confidences.",
            },
            indent=2,
        )
    )
    gt = np.loadtxt(LABELS, delimiter=",")
    truth = defaultdict(list)
    for frame, identity, x, y, w, h, *_ in gt:
        if frame < 250:
            truth[int(frame)].append((int(identity), [x, y, x + w, y + h]))
    records = [
        Detection.from_dict(json.loads(line))
        for line in (BASE / "detections.jsonl").read_text().splitlines()
    ]
    metrics = evaluate_identities(records, truth, list(range(250)), trackeval_root=TRACKEVAL)
    metrics["trackeval_revision"] = subprocess.check_output(
        ["git", "-C", str(TRACKEVAL), "rev-parse", "HEAD"], text=True
    ).strip()
    metrics["labels_sha256"] = sha256_file(LABELS)
    metrics["predictions_sha256"] = sha256_file(BASE / "detections.jsonl")
    grouped = defaultdict(list)
    for d in records:
        if d.track_id is not None:
            grouped[d.frame_index].append(d)
    last, switches = {}, []
    for frame in range(250):
        predictions = grouped[frame]
        matches = match_boxes(
            [b for _, b in truth[frame]],
            [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in predictions],
        )
        for i, j in matches:
            person = truth[frame][i][0]
            d = predictions[j]
            if person in last and last[person][1] != d.track_id:
                old_frame, old_id = last[person]
                switches.append(
                    {
                        "frame": frame,
                        "last_frame": old_frame,
                        "gt_id": person,
                        "old_track_id": old_id,
                        "new_track_id": d.track_id,
                        "detection_id": d.detection_id,
                    }
                )
            last[person] = (frame, d.track_id)
    (OUT / "baseline-metrics.json").write_text(json.dumps(metrics, indent=2))
    (OUT / "switch-events-evaluation-only.json").write_text(json.dumps(switches, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)
    print("Switch audit examples:", switches[:12], flush=True)


if __name__ == "__main__":
    main()
