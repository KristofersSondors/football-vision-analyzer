"""Check a one-observation reproduction discrepancy without changing the audit."""

import json
from collections import Counter, defaultdict
from dataclasses import replace

import cv2
import torch
from diagnose_focused_player_regression import OUT, plan
from expanded_player_detector import write
from fit_hard_player_detector import checked
from prepare_hard_player_detector import OUT as PRIOR
from prepare_hard_player_detector import detector_config

from football_vision.common.schemas import Detection
from football_vision.detection import class_aware_nms
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.player_detection_diagnostics import (
    complete_detection_counts,
    player_detection_counts,
)
from football_vision.pipeline import sha256_file


def main():
    p = plan()
    model = next(r for r in p["models"] if r["epoch"] == 3)
    folder = OUT / "reproduction-probe-v1"
    folder.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    data = json.loads((PRIOR / "dataset/valid/_annotations.coco.json").read_text())
    images = {r["id"]: r for r in data["images"]}
    annotations = defaultdict(list)
    for row in data["annotations"]:
        x, y, w, h = row["bbox"]
        annotations[row["image_id"]].append([x, y, x + w, y + h])

    def score(records):
        result, by_image = Counter(), {}
        for record in records:
            image = images[record["image_id"]]
            measured = class_aware_nms(
                [Detection.from_dict(r) for r in record["detections"]], iou_threshold=0.4
            )
            counts = player_detection_counts(
                annotations[image["id"]],
                [[r.bbox.x1, r.bbox.y1, r.bbox.x2, r.bbox.y2, r.confidence] for r in measured],
                threshold=0.35,
                width=image["width"],
                height=image["height"],
            )
            result.update(counts)
            by_image[image["id"]] = dict(counts)
        return complete_detection_counts(result), by_image

    cache = OUT / "raw/epoch-03-r896.jsonl"
    previous = [json.loads(line) for line in cache.read_text().splitlines()]
    cached, cached_by_image = score(previous)
    results = {"cached_low_floor": cached}
    changes = {}
    for label, floor in [("fresh_high_floor", 0.35), ("fresh_low_floor", 0.05)]:
        detector = RFDETRDetector(
            replace(
                detector_config(checked()),
                checkpoint_path=model["checkpoint"],
                inference_resolution=896,
                threshold=floor,
                class_thresholds={0: floor},
            )
        )
        records = []
        for image in data["images"]:
            pixels = cv2.imread(str(PRIOR / "dataset/valid" / image["file_name"]))
            rows = detector.detect(
                pixels,
                frame_index=image["source_frame"],
                timestamp_seconds=image["source_frame"] / 25,
            )
            records.append(
                {
                    "image_id": image["id"],
                    "file_name": image["file_name"],
                    "detections": [r.to_dict() for r in rows],
                }
            )
        write(folder / f"{label}.json", records)
        counts, by_image = score(records)
        results[label] = counts
        changes[label] = [
            {
                "image_id": identity,
                "file_name": images[identity]["file_name"],
                "cached": cached_by_image[identity],
                "fresh": counts,
            }
            for identity, counts in by_image.items()
            if counts != cached_by_image[identity]
        ]
        print(label, json.dumps(counts), flush=True)
        del detector
        torch.cuda.empty_cache()
    original = json.loads((PRIOR / "crop-selection.json").read_text())["results"]["3"][
        "thresholds"
    ]["0.35"]
    write(
        folder / "report.json",
        {
            "original": original,
            "repetitions": results,
            "per_image_changes_from_cache": changes,
            "checkpoint_sha256": model["sha256"],
            "cache_sha256": sha256_file(cache),
            "all_frozen_plans_unchanged": True,
            "default_changed": False,
        },
    )


if __name__ == "__main__":
    main()
