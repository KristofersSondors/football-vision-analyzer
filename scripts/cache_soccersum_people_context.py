"""Cache independent pretrained COCO person detections; never use truth to gate balls."""

import json

import cv2
from stage_soccersum_evaluation import DEST, OUT

from football_vision.common.config import DetectorConfig
from football_vision.detection import create_detector
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


def main():
    path = OUT / "people-context-896.predictions.json"
    if path.exists():
        raise ValueError("Output already exists")
    coco = json.loads((DEST / "coco/valid/_annotations.coco.json").read_text())
    detector = create_detector(
        DetectorConfig(
            backend="rfdetr",
            model_size="small",
            inference_resolution=896,
            threshold=0.35,
            class_map={1: "player"},
        )
    )
    result = []
    for im in coco["images"]:
        if im["source_sequence"].startswith("2021-"):
            continue
        px = cv2.imread(str(DEST / "coco/valid" / im["file_name"]))
        for d in detector.detect(px, frame_index=im["id"], timestamp_seconds=0):
            b = d.bbox
            result.append(
                {
                    "image_id": im["id"],
                    "score": d.confidence,
                    "bbox": [b.x1, b.y1, b.width, b.height],
                }
            )
        if im["id"] % 50 == 0:
            print("People context frame", im["id"], flush=True)
    _write_json_atomic(path, result)
    _write_json_atomic(
        OUT / "people-context-896.manifest.json",
        {
            "source_annotations_sha256": sha256_file(DEST / "coco/valid/_annotations.coco.json"),
            "predictions_sha256": sha256_file(path),
            "pretrained_coco": True,
            "uses_ground_truth_people": False,
            "resolution": 896,
            "confidence": 0.35,
        },
    )


if __name__ == "__main__":
    main()
