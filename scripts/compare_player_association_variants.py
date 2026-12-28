"""Cached high-detail detections: controlled association/fusion development comparison."""

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
from evaluate_soccertrack_sample import evaluate

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.detection import class_aware_nms
from football_vision.detection.postprocess import fuse_overlapping_detections
from football_vision.pipeline import sha256_file
from football_vision.tracking import ByteTrackAdapter
from football_vision.tracking.player_appearance import AppearanceByteTrackAdapter

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/player-high-detail-night/20261028T095128Z-a6e2d315b6"
SAMPLE = ROOT / "data/external/soccertrack-v2/117092-mot"
OUT = ROOT / "outputs/player-tracking/night-association-variants-v1"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    gate = PitchRegionFilter(config.field_filter, width=3840, height=1906)
    trackers, rows = {}, defaultdict(list)
    for name in ["standard-nms", "standard-fusion", "camera-shirt-nms", "camera-shirt-fusion"]:
        kind = AppearanceByteTrackAdapter if name.startswith("camera") else ByteTrackAdapter
        trackers[name] = kind(config.tracking, frame_rate=25)
    cap = cv2.VideoCapture(manifest["video"]["path"])
    try:
        for line in (SOURCE / "raw-detections.jsonl").read_text().splitlines():
            item = json.loads(line)
            index = item["frame_index"]
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Missing frame {index}")
            raw = [replace(Detection.from_dict(r), track_id=None) for r in item["detections"]]
            accepted, _ = gate.partition(raw)
            selected = {
                "nms": class_aware_nms(accepted, iou_threshold=0.5),
                "fusion": fuse_overlapping_detections(accepted, iou_threshold=0.5),
            }
            for name, tracker in trackers.items():
                kwargs = {"frame": frame} if name.startswith("camera") else {}
                rows[name].extend(
                    d.to_dict()
                    for d in tracker.update(
                        selected[name.split("-")[-1]], timestamp_seconds=index / 25, **kwargs
                    )
                )
            if index % 50 == 0:
                print(f"Association variants {index}/250", flush=True)
    finally:
        cap.release()
    report = {}
    for name, data in rows.items():
        target = OUT / name
        target.mkdir()
        (target / "detections.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
        state = dict(manifest)
        state["job_id"] = name
        state["outputs"] = {"detections": str(target / "detections.jsonl")}
        state["summaries"] = {"development_variant": name}
        (target / "manifest.json").write_text(json.dumps(state, indent=2))
        report[name] = evaluate(target, SAMPLE)
        (target / "evaluation.json").write_text(json.dumps(report[name], indent=2))
    report["provenance"] = {
        "raw_sha256": sha256_file(SOURCE / "raw-detections.jsonl"),
        "limits": "Development comparison on same 250 frames after sparse-frame detector "
        "exploration. Not independent confirmation. No new inference or training. "
        "ID changes should not be interpreted without matched coverage.",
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
                        "unmatched_person_boxes",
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
