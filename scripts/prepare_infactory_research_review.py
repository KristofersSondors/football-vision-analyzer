"""Stage licensed external football frames as unreviewed, source-grouped batches."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import cv2

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/external/infactory-ai-ball-tracking-research-v1"
DEST = ROOT / "data/annotations/infactory-research-review-v1"
REVISION = "75854a5837dd3302cbb1843355ecc1a6f124f818"
CLIPS = {
    "2e3b6c35-72de-4135-8fab-d55ff4a6eb23": (588, "continuous_holdout_pending_review"),
    "b0558318-3605-4d54-9930-41c77fd4b20a": (160, "train_candidate_pending_review"),
    "0f8fc039-1fc2-4cd5-ae78-3dcd0f7cc7e1": (243, "train_candidate_pending_review"),
}


def _label_boxes(path: Path, width: int, height: int) -> list[list[float]]:
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if len(values) != 5 or values[0] != "0":
            raise ValueError(f"Unexpected published label in {path}")
        cx, cy, bw, bh = map(float, values[1:])
        if not all(0 <= value <= 1 for value in (cx, cy, bw, bh)) or bw <= 0 or bh <= 0:
            raise ValueError(f"Invalid published normalized box in {path}")
        x1, y1 = max(0.0, (cx - bw / 2) * width), max(0.0, (cy - bh / 2) * height)
        x2, y2 = min(float(width), (cx + bw / 2) * width), min(float(height), (cy + bh / 2) * height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Degenerate published box in {path}")
        boxes.append([x1, y1, x2 - x1, y2 - y1])
    if not boxes:
        raise ValueError(f"Visible frame has no published box: {path}")
    return boxes


def _rows() -> dict[str, list[dict[str, str]]]:
    with (SOURCE / "metadata.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    grouped = {clip: [] for clip in CLIPS}
    for row in rows:
        if row["video_source"] in grouped:
            grouped[row["video_source"]].append(row)
    for clip, (expected, _) in CLIPS.items():
        subset = sorted(grouped[clip], key=lambda item: int(item["frame_index"]))
        if len(subset) != expected or [int(item["frame_index"]) for item in subset] != list(range(expected)):
            raise ValueError(f"Clip {clip} is not a complete consecutive indexed sample")
        grouped[clip] = subset
    return grouped


def _stage_clip(clip: str, rows: list[dict[str, str]], intent: str) -> dict:
    batch = DEST / clip
    if batch.exists():
        raise FileExistsError(f"Refusing to overwrite review batch: {batch}")
    image_dir = batch / "images"
    image_dir.mkdir(parents=True)
    digest = hashlib.sha256(f"{REVISION}:{clip}".encode())
    images, annotations, drafts = [], [], {}
    for row in rows:
        relative = Path(row["file_path"])
        if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("data",):
            raise ValueError(f"Unsafe published path: {relative}")
        source_image = (SOURCE / relative).resolve()
        if not source_image.is_file() or SOURCE.resolve() not in source_image.parents:
            raise FileNotFoundError(source_image)
        frame = cv2.imread(str(source_image))
        if frame is None:
            raise ValueError(f"Cannot read published frame: {source_image}")
        height, width = frame.shape[:2]
        image_id = len(images) + 1
        visibility = row["visibility"]
        if visibility not in {"visible", "not_visible"}:
            raise ValueError(f"Unexpected visibility: {visibility}")
        images.append({
            "id": image_id, "file_name": source_image.name, "width": width,
            "height": height, "source_frame_index": int(row["frame_index"]),
            "ball_visibility": "unreviewed", "published_visibility": visibility,
        })
        os.link(source_image, image_dir / source_image.name)
        digest.update(row["file_path"].encode())
        digest.update(sha256_file(source_image).encode())
        if visibility == "visible":
            label = source_image.with_suffix(".txt")
            if not label.is_file():
                raise FileNotFoundError(label)
            digest.update(label.read_bytes())
            boxes = _label_boxes(label, width, height)
            if len(boxes) != int(row["bboxes_count"]):
                raise ValueError(f"Published box count mismatch: {label}")
            proposal_ids = []
            for box in boxes:
                proposal_id = len(annotations) + 1
                proposal_ids.append(proposal_id)
                annotations.append({
                    "id": proposal_id, "image_id": image_id, "category_id": 1,
                    "bbox": box, "area": box[2] * box[3], "iscrowd": 0,
                    "proposal_status": "published_unverified",
                })
            if len(boxes) == 1:
                drafts[str(image_id)] = {
                    "visibility": "visible_unspecified", "bbox": boxes[0],
                    "source_annotation_id": proposal_ids[0],
                    "reason": "Published single ball box; verify active-match-ball identity and exact position.",
                }
        else:
            if int(row["bboxes_count"]) != 0:
                raise ValueError(f"Published negative has nonzero boxes: {source_image}")
            drafts[str(image_id)] = {
                "visibility": "occluded", "bbox": None, "source_annotation_id": None,
                "reason": "Publisher says only 'not visible'. This hidden-ball choice is provisional; switch to outside picture, or draw a missed visible ball, as needed.",
            }
    source_hash = digest.hexdigest()
    annotation_path = batch / "annotations.coco.json"
    _write_json_atomic(annotation_path, {
        "info": {
            "annotation_task": "ball", "annotation_status": "unreviewed",
            "source_dataset": "infactory-ai/ball-tracking", "source_revision": REVISION,
            "source_sha256": source_hash, "parent_source_sha256": source_hash,
            "source_match_id": f"infactory-anonymized-{clip}",
            "declared_license": "CC BY-NC 4.0", "noncommercial_research_only": True,
            "training_admitted": False, "intended_split": intent,
            "published_labels_individually_verified": False,
            "note": "Published boxes are proposals, not active-ball truth. Multiple boxes require explicit selection. Publisher's not_visible category does not distinguish occluded from outside picture.",
        },
        "licenses": [], "images": images, "annotations": annotations,
        "categories": [{"id": 1, "name": "ball"}],
    })
    validate_coco_file(annotation_path, task="ball", require_reviewed=False)
    _write_json_atomic(batch / "review-drafts.json", {
        "schema_version": "1.0", "annotation_task": "ball",
        "source_annotations_sha256": sha256_file(annotation_path),
        "author": "published_labels_import_unverified",
        "human_approved": False,
        "method": "Single published ball boxes and provisional nonvisible choices; multiple-box frames deliberately undecided. Every frame needs human review.",
        "drafts": drafts,
    })
    BallAnnotationReviewStore(batch)
    return {
        "clip": clip, "intent": intent, "frames": len(images),
        "published_visible_frames": sum(item["published_visibility"] == "visible" for item in images),
        "published_nonvisible_frames": sum(item["published_visibility"] == "not_visible" for item in images),
        "multiple_box_frames": sum(count > 1 for count in Counter(a["image_id"] for a in annotations).values()),
        "drafts": len(drafts), "source_sha256": source_hash,
        "review_batch": batch.relative_to(ROOT).as_posix(),
    }


def main() -> None:
    if not (SOURCE / "LICENSE").is_file() or "NonCommercial" not in (SOURCE / "LICENSE").read_text(encoding="utf-8"):
        raise ValueError("Expected noncommercial license is missing")
    groups = _rows()
    if DEST.exists():
        raise FileExistsError(f"Refusing to overwrite research review root: {DEST}")
    DEST.mkdir(parents=True)
    results = []
    for clip, (_expected, intent) in CLIPS.items():
        results.append(_stage_clip(clip, groups[clip], intent))
    _write_json_atomic(DEST / "staging-manifest.json", {
        "source_dataset": "infactory-ai/ball-tracking", "source_revision": REVISION,
        "declared_license": "CC BY-NC 4.0", "noncommercial_research_only": True,
        "not_training_admitted": True,
        "anonymized_uuid_not_proof_of_match_disjointness": True,
        "clips": results,
    })
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
