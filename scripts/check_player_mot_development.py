"""Evaluate association changes against existing publisher player annotations."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
from evaluate_soccertrack_sample import evaluate

from football_vision.common.config import TrackingConfig
from football_vision.common.schemas import Detection
from football_vision.pipeline import sha256_file
from football_vision.tracking import ByteTrackAdapter
from football_vision.tracking.player_appearance import AppearanceByteTrackAdapter

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/soccertrack-117092-baseline/20260906T193026Z-a6e2d315b6"
SAMPLE = ROOT / "data/external/soccertrack-v2/117092-mot"
OUT = ROOT / "outputs/player-tracking/soccertrack-association-v1"
VIDEO = Path("data/local/117092.mp4")


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((BASE / "manifest.json").read_text())
    if sha256_file(VIDEO) != manifest["source_sha256"]:
        raise ValueError("Video checksum does not match saved detector input")
    grouped = defaultdict(list)
    for line in (BASE / "detections.jsonl").read_text().splitlines():
        d = Detection.from_dict(json.loads(line))
        grouped[d.frame_index].append(d)
    old_settings = manifest["configuration"]["tracking"]
    config = TrackingConfig(**old_settings)
    trackers = {
        "baseline_replayed": ByteTrackAdapter(config, frame_rate=25),
        "camera_appearance": AppearanceByteTrackAdapter(config, frame_rate=25),
    }
    outputs = {name: [] for name in trackers}
    cap = cv2.VideoCapture(str(VIDEO))
    try:
        for index in range(250):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Missing source frame {index}")
            candidates = [
                replace(d, track_id=None, raw_track_id=None)
                for d in grouped[index]
                if d.label != "ball"
            ]
            for name, tracker in trackers.items():
                kwargs = {"frame": frame} if name == "camera_appearance" else {}
                outputs[name].extend(
                    d.to_dict()
                    for d in tracker.update(candidates, timestamp_seconds=index / 25, **kwargs)
                )
            if index % 50 == 0:
                print(f"Checked {index}/250 source frames", flush=True)
    finally:
        cap.release()
    report = {}
    for name, rows in outputs.items():
        target = OUT / name
        target.mkdir()
        (target / "detections.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        state = dict(manifest)
        state["video"] = dict(manifest["video"], path=str(VIDEO))
        (target / "manifest.json").write_text(json.dumps(state, indent=2))
        result = evaluate(target, SAMPLE)
        (target / "evaluation.json").write_text(json.dumps(result, indent=2))
        report[name] = result
    new = trackers["camera_appearance"]
    report["provenance"] = {
        "cached_detections_sha256": sha256_file(BASE / "detections.jsonl"),
        "video_sha256": manifest["source_sha256"],
        "motion_updates": new.motion_updates,
        "motion_resets": new.motion_resets,
        "limits": "Existing 250-frame development excerpt; not held-out final test. "
        "Identical saved detector boxes in both arms; no new inference/training. "
        "Publisher labels used only by evaluator, never tracker. "
        "Unmatched boxes are not proven false positives: labels omit officials.",
    }
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                k: {
                    m: v[m]
                    for m in [
                        "matched_player_boxes",
                        "missed_player_boxes",
                        "consecutive_matched_frame_id_changes",
                    ]
                }
                for k, v in report.items()
                if k != "provenance"
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
