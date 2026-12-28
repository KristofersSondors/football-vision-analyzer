"""Derive train-only close-ups from 33 screened, human-reviewed partial balls.

No pseudo-labels or held-out images. The two crop sizes are correlated views of
the original frames, not additional independent observations.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import _verify_review_export, sha256_file, verify_frozen_dataset
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
BASE_REGISTRY = ROOT / "data/annotations/contact-negative-corrections-3-v1/training-splits.json"
CLEAN = ROOT / "data/annotations/diverse-partial-clean-35-experiment-v1"
SOURCE_REVIEW = ROOT / "data/annotations/diverse-partial-review-50-20260929-v2"
DEST = ROOT / "data/annotations/clean-partial-crops-66-v1"
DATASET = ROOT / "data/processed/football-ball-clean-partial-crops-66-v1"
MATCHES = ("afa-olaine-v-fs-metta", "france-v-united-states-2019-wwc")
SIZES = (320, 640)


def crop_bounds(box: list[float], width: int, height: int, size: int, key: int) -> tuple[int, int]:
    x, y, w, h = map(float, box)
    if not (0 <= x < x + w <= width and 0 <= y < y + h <= height) or max(w, h) >= size:
        raise ValueError("Invalid parent ball box or crop size")
    if min(width, height) < size:
        raise ValueError("Parent image smaller than requested crop")
    # Offset the ball within the crop so the network cannot learn a centered-ball shortcut.
    horizontal = size * (0.30 + (key % 5) * 0.10)
    vertical = size * (0.30 + (key % 3) * 0.15)
    left = max(0, min(width - size, int(x + w / 2 - horizontal)))
    top = max(0, min(height - size, int(y + h / 2 - vertical)))
    if not (left <= x and top <= y and x + w <= left + size and y + h <= top + size):
        raise ValueError("Crop would truncate a reviewed ball")
    return left, top


def main() -> None:
    if DEST.exists() or DATASET.exists():
        raise FileExistsError("Never overwrite frozen crop labels or dataset")
    registry = json.loads(BASE_REGISTRY.read_text(encoding="utf-8"))
    clean_registry = json.loads((CLEAN / "training-splits.json").read_text(encoding="utf-8"))
    if registry["splits"]["valid"] != clean_registry["splits"]["valid"] or registry["splits"]["test"] != clean_registry["splits"]["test"]:
        raise ValueError("Held-out split metadata differs")
    existing = {row["batch_dir"] for row in registry["splits"]["train"]["batches"]}
    for match in MATCHES:
        parent = CLEAN / match
        clean_labels = parent / "annotations.reviewed.coco.json"
        label_path = SOURCE_REVIEW / "annotations.reviewed.coco.json"
        _verify_review_export(clean_labels)
        _verify_review_export(label_path)
        original = json.loads(clean_labels.read_text(encoding="utf-8"))
        source = json.loads(label_path.read_text(encoding="utf-8"))
        source_images = {int(image["id"]): image for image in source["images"]}
        source_annotations = {int(a["image_id"]): a for a in source["annotations"]}
        if original["info"]["source_match_id"] != match:
            raise ValueError("Parent match identity mismatch")
        parent_record = next(row for row in clean_registry["splits"]["train"]["batches"]
                             if row["batch_dir"] == parent.relative_to(ROOT).as_posix())
        if parent_record["batch_dir"] in existing:
            raise ValueError("Clean partial parent already in baseline registry")
        registry["splits"]["train"]["batches"].append(parent_record)
        existing.add(parent_record["batch_dir"])

        target = DEST / match
        (target / "images").mkdir(parents=True)
        by_image = {int(a["image_id"]): a for a in original["annotations"]}
        images, annotations, provenance = [], [], []
        for item in original["images"]:
            if item["ball_visibility"] != "visible_partial":
                continue
            annotation = by_image.get(int(item["id"]))
            if annotation is None:
                raise ValueError("Reviewed partial ball has no box")
            if (source_images.get(int(item["id"])) != item
                    or source_annotations.get(int(item["id"])) != annotation):
                raise ValueError("Screened parent differs from human-reviewed source")
            parent_file = parent / "images" / item["file_name"]
            pixels = cv2.imread(str(parent_file))
            if pixels is None or pixels.shape[:2] != (item["height"], item["width"]):
                raise ValueError("Parent image missing or dimensions changed")
            x, y, w, h = annotation["bbox"]
            for size in SIZES:
                left, top = crop_bounds(annotation["bbox"], item["width"], item["height"],
                                        size, int(item["source_frame_index"]))
                image_id = len(images) + 1
                name = f"partial-{int(item['source_frame_index']):09d}-{size}.png"
                crop = pixels[top:top+size, left:left+size]
                if not cv2.imwrite(str(target / "images" / name), crop):
                    raise RuntimeError("Could not save derived crop")
                image = copy.deepcopy(item)
                image.update(id=image_id, file_name=name, width=size, height=size,
                             parent_image_id=item["id"], source_crop_xywh=[left, top, size, size],
                             derivation="lossless_crop_of_screened_human_partial_label")
                images.append(image)
                new_annotation = copy.deepcopy(annotation)
                new_annotation.update(id=len(annotations)+1, image_id=image_id,
                                      bbox=[x-left, y-top, w, h], area=w*h)
                annotations.append(new_annotation)
                provenance.append({"image_id": image_id, "parent_image_id": item["id"],
                                   "parent_frame": item["source_frame_index"],
                                   "parent_image_sha256": sha256_file(parent_file),
                                   "crop_sha256": sha256_file(target / "images" / name),
                                   "crop_xywh": [left, top, size, size]})
        if not images:
            raise ValueError("No screened partial positives")
        audit_path = target / "selection-audit.json"
        _write_json_atomic(audit_path, {"identity_recheck_frames": [],
                                        "tightness_recheck_frames": [],
                                        "purpose": "Training augmentation of already-screened partial positives",
                                        "crop_sizes": list(SIZES), "crops": provenance,
                                        "independent_observations": False})
        info = {key: original["info"][key] for key in
                ("source_sha256", "parent_source_sha256", "source_match_id")}
        info.update(annotation_task="ball", annotation_status="reviewed",
                    derived_human_review={"labels_path": str(label_path),
                                          "labels_sha256": sha256_file(label_path),
                                          "state_sha256": sha256_file(SOURCE_REVIEW / "review-state.json"),
                                          "audit_path": str(audit_path),
                                          "audit_sha256": sha256_file(audit_path)},
                    limitations="Correlated deterministic crops, not independent new labels")
        derived_labels = target / "annotations.reviewed.coco.json"
        _write_json_atomic(derived_labels, {"info": info, "images": images,
                                            "annotations": annotations,
                                            "categories": original["categories"]})
        _verify_review_export(derived_labels)
        validate_coco_file(derived_labels, task="ball", require_reviewed=True)
        record = {key: info[key] for key in
                  ("source_sha256", "parent_source_sha256", "source_match_id")}
        record.update(batch_dir=target.relative_to(ROOT).as_posix(), images=len(images),
                      review_status="reviewed", reviewed_annotations=len(annotations),
                      reviewed_negatives=0)
        registry["splits"]["train"]["batches"].append(record)
        print(f"{match}: {len(images)} crops from {len(images)//2} screened partial balls", flush=True)

    registry_path = DEST / "training-splits.json"
    _write_json_atomic(registry_path, registry)
    manifest = materialize_reviewed_ball_dataset(registry_path, DATASET,
                                                   project_root=ROOT, splits=("train", "valid"))
    verified = verify_frozen_dataset(DATASET, registry_path=registry_path,
                                     project_root=ROOT, task="ball")
    _write_json_atomic(DEST / "preparation-report.json", {
        "status": "dataset_ready_not_trained", "parent_registry_sha256": sha256_file(BASE_REGISTRY),
        "clean_selection_sha256": sha256_file(CLEAN / "selection-audit.json"),
        "materialized_splits": manifest["materialized_splits"],
        "train_images": manifest["splits"]["train"]["images"],
        "valid_images": manifest["splits"]["valid"]["images"],
        "dataset_verified": verified["status"] == "verified",
        "test_materialized": False, "production_changed": False,
        "limitations": "Only 33 independent partial-ball moments; 66 correlated close-up crops. No fresh match validation."})
    print("Frozen crop dataset verified")


if __name__ == "__main__":
    main()
