"""Validate new sample batches without reading held-out data or promoting proposals."""

import json
from pathlib import Path

import cv2

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore

ROOT = Path(__file__).resolve().parents[1]


def main():
    results = []
    for name in ("france", "soccertrack"):
        batch = ROOT / f"data/annotations/ball-next-{name}-20260910"
        source = batch / "annotations.coco.json"
        data = json.loads(source.read_text())
        audit = json.loads((batch / "sampling-audit.json").read_text())
        validate_coco_file(source, task="ball", require_reviewed=False)
        times = []
        for old in audit["compared_training_labels"]:
            path = Path(old["path"])
            if sha256_file(path) != old["sha256"]:
                raise ValueError("Previous training labels changed during preparation")
            old_data = json.loads(path.read_text())
            times.extend(i["source_timestamp_seconds"] for i in old_data["images"])
        expected_count = 48 if name == "france" else 52
        if (
            data["info"]["annotation_status"] != "unreviewed"
            or len(data["images"]) != expected_count
        ):
            raise ValueError("Unexpected unreviewed image count")
        minimum_gap = min(
            abs(i["source_timestamp_seconds"] - t) for i in data["images"] for t in times
        )
        if minimum_gap < 2:
            raise ValueError("Samples overlap existing training moments")
        files = []
        for item in data["images"]:
            path = batch / "images" / item["file_name"]
            pixels = cv2.imread(str(path))
            if pixels is None or pixels.shape[:2] != (item["height"], item["width"]):
                raise ValueError("Sample dimensions or decode are invalid")
            files.append({"image_id": item["id"], "sha256": sha256_file(path)})
        session = BallAnnotationReviewStore(batch).session_payload()
        if len(session["items"]) != expected_count:
            raise ValueError("Review interface cannot load all samples")
        results.append(
            {
                "batch": str(batch),
                "frames": expected_count,
                "proposals": len(data["annotations"]),
                "images_without_proposals": sum(not i["proposals"] for i in session["items"]),
                "minimum_gap_from_previous_training_seconds": minimum_gap,
                "annotation_sha256": sha256_file(source),
                "images": files,
                "unique_image_files": len({f["sha256"] for f in files}),
                "human_review_required": True,
                "test_data_read": False,
            }
        )
    output = ROOT / "outputs/sample-round-20260910/verification.json"
    with output.open("x", encoding="utf-8") as handle:
        json.dump(
            {"status": "ready_for_human_review", "training_started": False, "batches": results},
            handle,
            indent=2,
        )
    print(json.dumps([{k: v for k, v in r.items() if k != "images"} for r in results], indent=2))


if __name__ == "__main__":
    main()
