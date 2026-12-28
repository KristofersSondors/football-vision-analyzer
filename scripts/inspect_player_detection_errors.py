"""Evaluation-only detection-stage audit; never supplies truth to a tracker."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from benchmark_day_player_pitch import configuration
from benchmark_player_motion_candidates import load_batches
from scipy.optimize import linear_sum_assignment

from football_vision.calibration import PitchRegionFilter
from football_vision.common.config import load_config
from football_vision.common.schemas import Detection
from football_vision.detection import class_aware_nms
from football_vision.evaluation.player_identity import box_iou_matrix
from football_vision.pipeline import sha256_file

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/player-tracking"
OUT = BASE / "small-player-audit-v1"


def match(truth, detections):
    overlaps = box_iou_matrix(
        np.asarray(truth),
        np.asarray([[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in detections]),
    )
    # Cardinality first, overlap second, with invalid edges excluded from reward.
    scores = np.where(overlaps >= 0.5, 1000 + overlaps, 0)
    rows, cols = linear_sum_assignment(scores, maximize=True)
    return {int(a): int(b) for a, b in zip(rows, cols, strict=True) if overlaps[a, b] >= 0.5}


def main():
    OUT.mkdir(exist_ok=False)
    runtime = BASE / "runtime-memory-v1"
    plan = json.loads((runtime / "locked-plan.json").read_text())
    clips = ["first", "exposed-5750", "day-validation-118575"]
    report, cases = {}, []
    for clip in clips:
        spec = plan["sources"][clip]
        config = (
            configuration()
            if clip.startswith("day")
            else load_config(ROOT / "configs/player-high-detail-night.json")
        )
        width, height = (4096, 1080) if clip.startswith("day") else (3840, 1906)
        field = PitchRegionFilter(config.field_filter, width=width, height=height)
        batches = load_batches(runtime / clip / "inputs/raw-detections.jsonl")
        predictions = defaultdict(list)
        prediction_path = (
            BASE / "day-pitch-calibration-v1/screen/pitch-bytetrack.jsonl"
            if clip.startswith("day")
            else runtime / clip / "bytetrack/detections.jsonl"
        )
        for line in prediction_path.read_text().splitlines():
            d = Detection.from_dict(json.loads(line))
            if d.track_id is not None:
                predictions[d.frame_index].append(d)
        gt = np.loadtxt(spec["labels"], delimiter=",")
        summary, groups, seen = Counter(), defaultdict(Counter), set()
        for frame, raw in sorted(batches.items()):
            truth = gt[gt[:, 0] == frame]
            boxes = np.column_stack([truth[:, 2:4], truth[:, 2:4] + truth[:, 4:6]])
            overlap = box_iou_matrix(boxes, boxes)
            np.fill_diagonal(overlap, 0)
            nms = class_aware_nms(raw, iou_threshold=0.4)
            accepted, _ = field.partition(nms)
            matched = {
                name: match(boxes, rows)
                for name, rows in [
                    ("raw", raw),
                    ("nms", nms),
                    ("pitch", accepted),
                    ("tracked", predictions[frame]),
                ]
            }
            for i, row in enumerate(truth):
                size = (
                    "height<40" if row[5] < 40 else "height40-79" if row[5] < 80 else "height>=80"
                )
                crowd = "overlap>=.1" if overlap[i].max() >= 0.1 else "separate"
                cause = next(
                    (
                        stage
                        for stage in ["raw", "nms", "pitch", "tracked"]
                        if i not in matched[stage]
                    ),
                    "matched",
                )
                summary[cause] += 1
                groups[f"{size}/{crowd}"][cause] += 1
                key = (cause, int(row[1]))
                if cause != "matched" and frame % 25 == 0 and key not in seen and len(seen) < 12:
                    seen.add(key)
                    cases.append(
                        {
                            "clip": clip,
                            "frame": frame,
                            "identity": int(row[1]),
                            "truth_box": boxes[i].tolist(),
                            "cause": cause,
                            "size": size,
                            "video": spec["video"],
                            "raw": [d.to_dict() for d in raw],
                        }
                    )
        report[clip] = {
            "stage_miss_diagnostic": dict(summary),
            "size_overlap_cohorts": {k: dict(v) for k, v in groups.items()},
            "labels_sha256": sha256_file(Path(spec["labels"])),
        }
    tiles = []
    for case in cases:
        capture = cv2.VideoCapture(case["video"])
        capture.set(cv2.CAP_PROP_POS_FRAMES, case["frame"])
        ok, image = capture.read()
        capture.release()
        if not ok:
            raise ValueError("Cannot decode audit source frame")
        box = case["truth_box"]
        x = int(np.clip((box[0] + box[2]) / 2 - 200, 0, image.shape[1] - 400))
        y = int(np.clip((box[1] + box[3]) / 2 - 110, 0, image.shape[0] - 220))
        crop = image[y : y + 220, x : x + 400].copy()
        for row in case["raw"]:
            b = row["bbox"]
            if b["x2"] < x or b["x1"] > x + 400 or b["y2"] < y or b["y1"] > y + 220:
                continue
            cv2.rectangle(
                crop,
                (round(b["x1"] - x), round(b["y1"] - y)),
                (round(b["x2"] - x), round(b["y2"] - y)),
                (0, 160, 255),
                1,
            )
        cv2.rectangle(
            crop,
            (round(box[0] - x), round(box[1] - y)),
            (round(box[2] - x), round(box[3] - y)),
            (255, 255, 0),
            1,
        )
        tile = np.full((272, 420, 3), 20, np.uint8)
        tile[42:262, 10:410] = crop
        cv2.putText(
            tile,
            f"{case['clip']} f{case['frame']} {case['cause']}",
            (10, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (240, 240, 240),
            1,
        )
        cv2.putText(
            tile,
            "cyan=GT audit only; orange=actual raw",
            (10, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (240, 240, 240),
            1,
        )
        tiles.append(tile)
    while len(tiles) % 4:
        tiles.append(np.full((272, 420, 3), 20, np.uint8))
    if tiles:
        cv2.imwrite(
            str(OUT / "native-miss-examples.jpg"),
            np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]),
        )
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    (OUT / "cases-evaluation-only.json").write_text(json.dumps(cases, indent=2))
    print(
        json.dumps({c: r["stage_miss_diagnostic"] for c, r in report.items()}, indent=2), flush=True
    )


if __name__ == "__main__":
    main()
