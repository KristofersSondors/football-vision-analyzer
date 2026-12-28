"""Apply the pre-existing, fixed-camera pitch boundary equally to both detail arms."""

import json
from pathlib import Path

import numpy as np
from evaluate_soccertrack_sample import match_boxes

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.detection import class_aware_nms
from football_vision.pipeline import sha256_file

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/player-tracking/night-detail-probe-v1"
OUT = ROOT / "outputs/player-tracking/night-detail-gated-v1"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    config_path = ROOT / "configs/soccertrack-117092-guarded.json"
    config = load_config(config_path)
    gate = PitchRegionFilter(config.field_filter, width=3840, height=1906)
    truth = np.loadtxt(ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt", delimiter=",")
    cache = json.loads((SOURCE / "raw-cache.json").read_text())
    reports = {}
    selected_cache = []
    for name in ["full896", "tiled896"]:
        for threshold in [0.2, 0.35, 0.5]:
            counts = {"matched": 0, "missed": 0, "unmatched_people": 0, "off_field_removed": 0}
            for item in cache:
                raw = [
                    Detection.from_dict(r)
                    for r in item["detections"]
                    if r["confidence"] >= threshold
                    and (name == "tiled896" or "-tile" not in r["detection_id"])
                ]
                accepted, rejected = gate.partition(raw)
                chosen = class_aware_nms(accepted, iou_threshold=0.5)
                gt = truth[truth[:, 0] == item["frame_index"], 2:6].copy()
                gt[:, 2:] += gt[:, :2]
                boxes = [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in chosen]
                matches = match_boxes(gt, boxes)
                counts["matched"] += len(matches)
                counts["missed"] += len(gt) - len(matches)
                counts["unmatched_people"] += len(chosen) - len(matches)
                counts["off_field_removed"] += len(rejected)
                if name == "tiled896" and threshold == 0.35:
                    selected_cache.append(
                        {
                            "frame_index": item["frame_index"],
                            "detections": [d.to_dict() for d in chosen],
                        }
                    )
            counts["recall"] = counts["matched"] / (counts["matched"] + counts["missed"])
            counts["matched_fraction"] = counts["matched"] / (
                counts["matched"] + counts["unmatched_people"]
            )
            reports[f"{name}-{threshold}"] = counts
    (OUT / "comparison.json").write_text(
        json.dumps(
            {
                "variants": reports,
                "pitch_config_sha256": sha256_file(config_path),
                "raw_cache_sha256": sha256_file(SOURCE / "raw-cache.json"),
                "limits": "Same fixed manual pitch boundary used for both arms; developed before "
                "this comparison, not fitted to these GT boxes. 50 correlated development "
                "frames only. Unmatched people may include officials. Not ID accuracy.",
            },
            indent=2,
        )
    )
    (OUT / "selected-cache.json").write_text(json.dumps(selected_cache))
    print(json.dumps(reports, indent=2), flush=True)


if __name__ == "__main__":
    main()
