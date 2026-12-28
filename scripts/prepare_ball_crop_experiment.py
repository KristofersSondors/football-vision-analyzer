"""Make a train-only small-ball crop experiment from frozen reviewed images."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import cv2

from football_vision.training.dataset import validate_coco_file, validate_split_registry
from football_vision.training.integrity import sha256_file
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/processed/football-ball-hf-clip-group-v1"
BASE_REGISTRY = ROOT / "data/annotations/hf-martinjolif-clip-group-v1/training-splits.json"
BASE_CONFIG = ROOT / "configs/training/rfdetr-small-hf-clip-group-v1.json"
DEST = ROOT / "data/annotations/ball-crops-train-v1"
DATASET = ROOT / "data/processed/football-ball-crops-v1"
CONFIG = ROOT / "configs/training/rfdetr-small-ball-crops-v1.json"
CHECKPOINTS = ROOT / "models/checkpoints/rfdetr-small-ball-crops-v1"
EXPECTED_BASE_TRAIN = "6c0a0068e3e83e0ca453ca9d493e983977d83824fd985d6751768650864b4e85"
EXPECTED_BASE_VALID = "55146daa7f2ab71431a83b2523d0f51976f4fb43ac3c313981662584ac266260"
VERSION = "train-only-centered-crops-v1"


def _crop_origin(width: int, height: int, side: int, box: list[float], key: str) -> tuple[int, int]:
    cx = box[0] + box[2] / 2
    cy = box[1] + box[3] / 2
    digest = hashlib.sha256(key.encode()).digest()
    jitter_x = (int.from_bytes(digest[:2], "big") / 65535 - 0.5) * side * 0.3
    jitter_y = (int.from_bytes(digest[2:4], "big") / 65535 - 0.5) * side * 0.3
    x = round(max(0, min(width - side, cx - side / 2 + jitter_x)))
    y = round(max(0, min(height - side, cy - side / 2 + jitter_y)))
    x = max(math.ceil(max(0, box[0] + box[2] - side)), min(x, math.floor(box[0])))
    y = max(math.ceil(max(0, box[1] + box[3] - side)), min(y, math.floor(box[1])))
    return x, y


def _make_batch(parent: str, source: dict, rows: list[tuple[dict, dict | None]]) -> dict:
    source_hash = hashlib.sha256(f"{VERSION}:{parent}".encode()).hexdigest()
    batch = DEST / source_hash[:12]
    image_dir = batch / "images"
    image_dir.mkdir(parents=True)
    images, annotations = [], []
    for image, annotation in rows:
        original = BASE / "train" / image["file_name"]
        pixels = cv2.imread(str(original))
        if pixels is None or pixels.shape[:2] != (image["height"], image["width"]):
            raise ValueError(f"Unreadable or dimension-mismatched source image: {original}")
        width, height = image["width"], image["height"]
        side = min(width, height) // 2
        if side < 320:
            continue
        if annotation is None:
            digest = hashlib.sha256(image["file_name"].encode()).digest()
            x = int.from_bytes(digest[:2], "big") % (width - side + 1)
            y = int.from_bytes(digest[2:4], "big") % (height - side + 1)
        else:
            box = annotation["bbox"]
            if box[2] > side or box[3] > side:
                continue
            x, y = _crop_origin(width, height, side, box, image["file_name"])
            if not (x <= box[0] and y <= box[1] and box[0] + box[2] <= x + side and box[1] + box[3] <= y + side):
                raise AssertionError("Crop truncates reviewed ball")
        crop = pixels[y : y + side, x : x + side]
        name = f"crop-{image['id']:06d}-{x}-{y}.jpg"
        if not cv2.imwrite(str(image_dir / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Could not write {name}")
        new_id = len(images) + 1
        images.append({
            "id": new_id, "file_name": name, "width": side, "height": side,
            "ball_visibility": image["ball_visibility"], "review_status": "reviewed",
            "derived_from_train_image": image["file_name"], "crop_xywh": [x, y, side, side],
            "review_source": "geometric_crop_of_reviewed_full_frame",
        })
        if annotation is not None:
            box = annotation["bbox"]
            new_box = [box[0] - x, box[1] - y, box[2], box[3]]
            annotations.append({
                "id": len(annotations) + 1, "image_id": new_id, "category_id": 1,
                "bbox": new_box, "area": box[2] * box[3], "iscrowd": 0,
            })
    if not images or not annotations:
        raise ValueError(f"No usable positive crops for {parent}")
    info = {
        "annotation_task": "ball", "annotation_status": "reviewed", "source_sha256": source_hash,
        "parent_source_sha256": parent, "source_match_id": source["source_match_id"],
        "review_tool": VERSION,
        "note": "Derived geometrically from frozen train-side reviewed full frames; no new human review claimed.",
    }
    _write_json_atomic(batch / "annotations.reviewed.coco.json", {
        "info": info, "licenses": [], "images": images, "annotations": annotations,
        "categories": [{"id": 1, "name": "ball"}],
    })
    summary = validate_coco_file(batch / "annotations.reviewed.coco.json", task="ball")
    return {
        "batch_dir": batch.relative_to(ROOT).as_posix(),
        "source_sha256": source_hash, "parent_source_sha256": parent,
        "source_match_id": source["source_match_id"], "images": summary["images"],
        "review_status": "reviewed", "reviewed_annotations": summary["annotations"],
        "reviewed_negatives": summary["images"] - summary["annotations"],
    }


def main() -> None:
    for path in (DEST, DATASET, CONFIG, CHECKPOINTS):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing experiment: {path}")
    if sha256_file(BASE / "train" / "_annotations.coco.json") != EXPECTED_BASE_TRAIN:
        raise ValueError("Frozen train annotations changed")
    if sha256_file(BASE / "valid" / "_annotations.coco.json") != EXPECTED_BASE_VALID:
        raise ValueError("Frozen validation annotations changed")
    base = json.loads((BASE / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))
    registry = json.loads(BASE_REGISTRY.read_text(encoding="utf-8"))
    validate_split_registry(BASE_REGISTRY, expected_task="ball")
    sources = base["info"]["source_batches"]
    by_prefix = {item["output_prefix"]: item for item in sources}
    by_image = {item["image_id"]: item for item in base["annotations"]}
    selected: dict[str, list[tuple[dict, dict | None]]] = defaultdict(list)
    for image in base["images"]:
        visibility = image["ball_visibility"]
        key = image["file_name"]
        digest = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
        keep = (
            visibility == "visible_partial"
            or visibility == "visible_blurred" and digest % 3 == 0
            or visibility == "visible_clear" and digest % 8 == 0
            or visibility in {"occluded", "out_of_frame"} and digest % 3 == 0
        )
        if not keep:
            continue
        source = next((item for prefix, item in by_prefix.items() if key.startswith(prefix + "-")), None)
        if source is None:
            raise ValueError(f"No train source identity for {key}")
        selected[source["parent_source_sha256"]].append((image, by_image.get(image["id"])))
    source_by_parent = {item["parent_source_sha256"]: item for item in sources}
    DEST.mkdir(parents=True)
    records = [
        _make_batch(parent, source_by_parent[parent], rows)
        for parent, rows in sorted(selected.items())
        if any(annotation is not None for _, annotation in rows)
    ]
    registry["splits"]["train"]["batches"].extend(records)
    registry_path = DEST / "training-splits.json"
    _write_json_atomic(registry_path, registry)
    manifest = materialize_reviewed_ball_dataset(
        registry_path, DATASET, project_root=ROOT, splits=("train", "valid")
    )
    if manifest["splits"]["valid"]["output_annotations_sha256"] != EXPECTED_BASE_VALID:
        raise AssertionError("Validation split changed")
    config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    config.update(
        dataset_dir=DATASET.relative_to(ROOT).as_posix(),
        split_registry=registry_path.relative_to(ROOT).as_posix(),
        output_dir=CHECKPOINTS.relative_to(ROOT).as_posix(),
        initial_checkpoint="models/checkpoints/rfdetr-small-hf-clip-group-v1/checkpoint_best_total.pth",
        initial_checkpoint_sha256=sha256_file(ROOT / "models/checkpoints/rfdetr-small-hf-clip-group-v1/checkpoint_best_total.pth"),
        epochs=2,
    )
    config["experiment"] = {
        "name": "ball-crops-train-v1",
        "hypothesis": "Train-side reviewed small-ball crops improve tiny/partly-visible recall without excessive false balls.",
        "data_policy": "Derived train-only crops; original match identities retained. Chelsea valid frozen. Watford test excluded.",
        "evaluation_policy": "Compare Chelsea and external clip-group holdout; no automatic promotion.",
        "budget": "Two local CUDA epochs; no cloud charge.",
    }
    _write_json_atomic(CONFIG, config)
    print(json.dumps({
        "crop_batches": len(records),
        "crop_images": sum(item["images"] for item in records),
        "crop_positives": sum(item["reviewed_annotations"] for item in records),
        "train_images": manifest["splits"]["train"]["images"],
        "valid_sha256": manifest["splits"]["valid"]["output_annotations_sha256"],
        "config": str(CONFIG),
    }, indent=2))


if __name__ == "__main__":
    main()
