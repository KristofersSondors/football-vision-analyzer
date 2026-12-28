"""Inspect unmatched native-view additions; GT remains evaluation-only."""

import json
from pathlib import Path

import cv2
import numpy as np
from benchmark_day_player_pitch import configuration
from benchmark_native_player_details import OUT, THRESHOLDS
from benchmark_player_motion_candidates import load_batches
from benchmark_player_runtime_memory import prepare_observations
from inspect_player_detection_errors import match

from football_vision.calibration import PitchRegionFilter
from football_vision.common.schemas import Detection


def main():
    folder = OUT / "static/day-validation-118575"
    target = OUT / "addition-audit"
    target.mkdir(exist_ok=False)
    plan = json.loads((OUT / "locked-plan.json").read_text())
    spec = plan["sources"]["day-validation-118575"]
    raw = load_batches(Path(spec["raw"]))
    config = configuration()
    field = PitchRegionFilter(config.field_filter, width=4096, height=1080)
    gt = np.loadtxt(spec["labels"], delimiter=",")
    cases = []
    for line in (folder / "native-observations.jsonl").read_text().splitlines():
        row = json.loads(line)
        frame = row["frame_index"]
        native = [
            Detection.from_dict(d)
            for d in row["detections"]
            if d["confidence"] >= THRESHOLDS["native-065"]
        ]
        baseline = prepare_observations(raw[frame], config, field_filter=field)
        combined = prepare_observations(raw[frame] + native, config, field_filter=field)
        truth = gt[gt[:, 0] == frame]
        boxes = np.column_stack([truth[:, 2:4], truth[:, 2:4] + truth[:, 4:6]])
        matched = set(match(boxes, combined).values())
        for i, detection in enumerate(combined):
            if "native" not in detection.detection_id or i in matched:
                continue
            if any(
                abs(c["frame"] - frame) < 30
                and np.linalg.norm(
                    np.asarray(c["center"])
                    - np.array([(detection.bbox.x1 + detection.bbox.x2) / 2, detection.bbox.y2])
                )
                < 80
                for c in cases
            ):
                continue
            cases.append(
                {
                    "frame": frame,
                    "detection": detection.to_dict(),
                    "center": [(detection.bbox.x1 + detection.bbox.x2) / 2, detection.bbox.y2],
                    "baseline": [d.to_dict() for d in baseline],
                    "truth": boxes.tolist(),
                }
            )
            if len(cases) >= 16:
                break
        if len(cases) >= 16:
            break
    capture = cv2.VideoCapture(spec["video"])
    tiles = []
    try:
        for case in cases:
            capture.set(cv2.CAP_PROP_POS_FRAMES, case["frame"])
            ok, image = capture.read()
            if not ok:
                raise ValueError("Cannot decode native addition case")
            cx, cy = case["center"]
            left, top = int(np.clip(cx - 180, 0, 4096 - 360)), int(np.clip(cy - 120, 0, 1080 - 220))
            crop = image[top : top + 220, left : left + 360].copy()
            for row in case["baseline"]:
                b = row["bbox"]
                cv2.rectangle(
                    crop,
                    (round(b["x1"] - left), round(b["y1"] - top)),
                    (round(b["x2"] - left), round(b["y2"] - top)),
                    (0, 220, 0),
                    1,
                )
            for box in case["truth"]:
                cv2.rectangle(
                    crop,
                    (round(box[0] - left), round(box[1] - top)),
                    (round(box[2] - left), round(box[3] - top)),
                    (255, 255, 0),
                    1,
                )
            b = case["detection"]["bbox"]
            cv2.rectangle(
                crop,
                (round(b["x1"] - left), round(b["y1"] - top)),
                (round(b["x2"] - left), round(b["y2"] - top)),
                (220, 0, 255),
                2,
            )
            tile = np.full((260, 380, 3), 20, np.uint8)
            tile[32:252, 10:370] = crop
            cv2.putText(
                tile,
                f"f{case['frame']} unmatched native {case['detection']['confidence']:.2f}",
                (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (240, 240, 240),
                1,
            )
            tiles.append(tile)
    finally:
        capture.release()
    while len(tiles) % 4:
        tiles.append(np.full((260, 380, 3), 20, np.uint8))
    cv2.imwrite(
        str(target / "unmatched-native.jpg"),
        np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]),
    )
    (target / "cases-evaluation-only.json").write_text(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
