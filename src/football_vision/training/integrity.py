"""Verify the frozen files actually consumed by a training run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contained_file(root: Path, relative: object) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError("Dataset manifest paths must be non-empty relative POSIX paths")
    path = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"Dataset manifest path escapes its root: {relative!r}")
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"Dataset manifest references a missing or escaped file: {relative!r}")
    return resolved


def _verify_review_export(reviewed_path: Path) -> None:
    """Prevent training an old export after the user corrected a saved decision."""
    data = json.loads(reviewed_path.read_text(encoding="utf-8"))
    info = data.get("info", {})
    if info.get("human_crop_overlay") is not None:
        from football_vision.training.crop_review_overlay import verify_crop_overlay
        verify_crop_overlay(reviewed_path, data)
        return
    overlay = info.get("review_overlay")
    if overlay is not None:
        from football_vision.training.review_overlay import corrected_batch_contents

        parent = Path(overlay["parent_labels_path"]).resolve()
        correction = Path(overlay["correction_labels_path"]).resolve()
        mapping_path = Path(overlay["mapping_path"]).resolve()
        if reviewed_path.resolve() in {parent, correction} or parent == correction:
            raise ValueError("Review overlay has a circular source")
        if (sha256_file(parent) != overlay["parent_labels_sha256"]
                or sha256_file(correction) != overlay["correction_labels_sha256"]
                or sha256_file(correction.parent / "review-state.json") != overlay["correction_state_sha256"]
                or sha256_file(mapping_path) != overlay["mapping_sha256"]):
            raise ValueError("Review overlay source or audit changed")
        _verify_review_export(parent)
        _verify_review_export(correction)
        original = json.loads(parent.read_text(encoding="utf-8"))
        re_review = json.loads(correction.read_text(encoding="utf-8"))
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))["mappings"]
        expected_images, expected_annotations = corrected_batch_contents(
            original, re_review, mapping)
        if (data["images"] != expected_images
                or data["annotations"] != expected_annotations
                or data["categories"] != original["categories"]
                or info.get("source_sha256") != original["info"].get("source_sha256")
                or info.get("source_match_id") != original["info"].get("source_match_id")):
            raise ValueError("Review overlay differs from verified human corrections")
        original_images = {item["id"]: item for item in original["images"]}
        corrected_images = {item["id"]: item for item in re_review["images"]}
        for item in expected_images:
            filename = item["file_name"]
            if sha256_file(_contained_file(reviewed_path.parent / "images", filename)) != sha256_file(
                    _contained_file(parent.parent / "images", filename)):
                raise ValueError("Review overlay image differs from its parent")
        for entry in mapping:
            old = original_images[entry["parent_image_id"]]
            newer = corrected_images[entry["review_image_id"]]
            if sha256_file(_contained_file(parent.parent / "images", old["file_name"])) != sha256_file(
                    _contained_file(correction.parent / "images", newer["file_name"])):
                raise ValueError("Corrected review image differs from original image")
        return
    subset = info.get("review_subset")
    if subset is not None:
        parent = Path(subset["labels_path"]).resolve()
        if parent == reviewed_path.resolve():
            raise ValueError("Review subset cannot reference itself")
        state = parent.parent / "review-state.json"
        audit_path = Path(subset["audit_path"]).resolve()
        if (sha256_file(parent) != subset["labels_sha256"]
                or sha256_file(state) != subset["state_sha256"]
                or sha256_file(audit_path) != subset["audit_sha256"]):
            raise ValueError("Review subset parent or selection audit changed")
        _verify_review_export(parent)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        selected = subset["selected_image_ids"]
        if (not isinstance(selected, list) or not selected
                or len(selected) != len(set(selected))
                or not set(selected).issubset(audit["selected_image_ids"])):
            raise ValueError("Review subset selection is empty or duplicated")
        original = json.loads(parent.read_text(encoding="utf-8"))
        source = info.get("source_sha256")
        expected_images = [item for item in original["images"]
                           if item["id"] in selected and item.get("source_sha256") == source]
        expected_annotations = [item for item in original["annotations"]
                                if item["image_id"] in selected]
        if (len(expected_images) != len(selected)
                or data["images"] != expected_images
                or data["annotations"] != expected_annotations
                or data["categories"] != original["categories"]):
            raise ValueError("Review subset differs from saved human decisions")
        for item in expected_images:
            filename = item["file_name"]
            source_image = _contained_file(parent.parent / "images", filename)
            subset_image = _contained_file(reviewed_path.parent / "images", filename)
            if sha256_file(source_image) != sha256_file(subset_image):
                raise ValueError("Review subset image differs from reviewed original")
        return
    partition = info.get("review_partition")
    if partition is not None:
        parent = Path(partition['labels_path']).resolve()
        if parent == reviewed_path.resolve():
            raise ValueError('Review partition cannot reference itself')
        original = json.loads(parent.read_text(encoding='utf-8'))
        if original.get('info', {}).get('review_partition') is not None:
            raise ValueError('Nested review partitions are unsupported')
        if (sha256_file(parent) != partition['labels_sha256'] or
                sha256_file(parent.parent/'review-state.json') != partition['state_sha256']):
            raise ValueError('Original review changed after partitioning')
        _verify_review_export(parent)
        source = info.get('source_sha256')
        expected = [im for im in original['images'] if im.get('source_sha256') == source]
        ids = {im['id'] for im in expected}
        if (not expected or data['images'] != expected or
                data['annotations'] != [a for a in original['annotations'] if a['image_id'] in ids] or
                data['categories'] != original['categories']):
            raise ValueError('Partition differs from the original reviewed labels')
        for im in expected:
            if sha256_file(_contained_file(reviewed_path.parent/'images', im['file_name'])) != sha256_file(
                    _contained_file(parent.parent/'images', im['file_name'])):
                raise ValueError('Partition image differs from original review')
        return
    derived = info.get("derived_human_review")
    if derived is not None:
        parent = Path(derived['labels_path']).resolve()
        if parent == reviewed_path.resolve():
            raise ValueError('Derived review cannot reference itself')
        if sha256_file(parent) != derived['labels_sha256']:
            raise ValueError('Parent human labels changed after crop export')
        if sha256_file(parent.parent/'review-state.json') != derived['state_sha256']:
            raise ValueError('Parent human review changed after crop export')
        audit_path = Path(derived['audit_path'])
        if sha256_file(audit_path) != derived['audit_sha256']:
            raise ValueError('Crop selection audit changed')
        parent_data = json.loads(parent.read_text(encoding='utf-8'))
        if parent_data.get('info', {}).get('derived_human_review') is not None:
            raise ValueError('Nested derived review is unsupported')
        _verify_review_export(parent)
        parent_images = {i['id']:i for i in parent_data['images']}
        parent_boxes = {a['image_id']:a['bbox'] for a in parent_data['annotations']}
        boxes = {a['image_id']:a['bbox'] for a in data['annotations']}
        audit = json.loads(audit_path.read_text(encoding='utf-8'))
        excluded = set(audit['identity_recheck_frames']+audit['tightness_recheck_frames'])
        for item in data['images']:
            original = parent_images[item['parent_image_id']]
            x,y,w,h = parent_boxes[original['id']]
            left,top,cw,ch = item['source_crop_xywh']
            if (original['source_frame_index'] in excluded
                    or item['source_frame_index'] != original['source_frame_index']
                    or item['ball_visibility'] != original['ball_visibility']
                    or boxes.get(item['id']) != [x-left,y-top,w,h]
                    or (item['width'],item['height']) != (cw,ch)
                    or min(left,top)<0 or left+cw>original['width'] or top+ch>original['height']):
                raise ValueError('Crop is not supported by audited human box')
        return
    if info.get("controls_sha256") is not None:
        from football_vision.training.control_labels import select_training_controls

        batch = reviewed_path.parent
        report = json.loads(_contained_file(batch, "promotion-report.json").read_text(encoding="utf-8"))
        snapshot = json.loads(_contained_file(batch, "controls-source.json").read_text(encoding="utf-8"))
        inputs = [Path(p) for p, value in report["input_sha256"].items()
                  if value == info["controls_sha256"]]
        if len(inputs) != 1 or not inputs[0].is_file() or sha256_file(inputs[0]) != info["controls_sha256"]:
            raise ValueError("Ball controls changed since promotion; export a new training batch")
        if snapshot != json.loads(inputs[0].read_text(encoding="utf-8")):
            raise ValueError("Promoted control snapshot differs from saved controls")
        eligible, _ = select_training_controls(snapshot)
        eligible_by_frame = {item["frame"]:item for item in eligible}
        boxes = {item["image_id"]:item["bbox"] for item in data["annotations"]}
        for image in data["images"]:
            item = eligible_by_frame.get(image["source_frame_index"])
            if (item is None or boxes.get(image["id"]) != item["bbox"]
                    or image.get("review_source") != item["review_source"]):
                raise ValueError("Training box is not supported by current reviewed controls")
        return
    if info.get("review_tool") != "football-vision-ball-review-v1":
        return
    batch = reviewed_path.parent
    state_path = _contained_file(batch, "review-state.json")
    source_path = _contained_file(batch, "annotations.coco.json")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    source_digest = sha256_file(source_path)
    if (state.get("source_annotations_sha256") != source_digest
            or info.get("source_annotations_sha256") != source_digest):
        raise ValueError("Saved review/export proposal provenance checksum mismatch")
    draft_digest = info.get("machine_drafts_sha256")
    if draft_digest is not None:
        draft_path = _contained_file(batch, "review-drafts.json")
        if (state.get("machine_drafts_sha256") != draft_digest
                or sha256_file(draft_path) != draft_digest):
            raise ValueError("Saved review/export machine-draft provenance checksum mismatch")
    reviews = state.get("reviews", {})
    if set(reviews) != {str(item["id"]) for item in data["images"]}:
        raise ValueError("Saved review decisions do not cover the frozen exported frames")
    annotations = {item["image_id"]: item for item in data["annotations"]}
    for image in data["images"]:
        review = reviews[str(image["id"])]
        bbox = annotations.get(image["id"], {}).get("bbox")
        if (review.get("visibility") != image.get("ball_visibility")
                or review.get("bbox") != bbox
                or review.get("spare_balls", []) != image.get("spare_balls", [])
                or review.get("play_state", "unknown") != image.get("play_state", "unknown")
                or review.get("ball_context", "unknown") != image.get("ball_context", "unknown")):
            raise ValueError(
                "Saved review differs from frozen export; finalize and materialize corrections first"
            )
    expected_spares = [
        {"image_id": image["id"], "bbox": box, "role": "spare_ball"}
        for image in data["images"]
        for box in reviews[str(image["id"])].get("spare_balls", [])
    ]
    if data.get("spare_ball_annotations", []) != expected_spares:
        raise ValueError("Saved spare-ball review differs from frozen export")


def verify_frozen_dataset(
    dataset_dir: Path,
    *,
    registry_path: Path,
    project_root: Path,
    task: str,
    splits: tuple[str, ...] = ("train", "valid"),
) -> dict[str, Any]:
    """Check checksums, provenance, decoded image sizes and cross-split duplicates.

    Only selected splits are read. A locked test registry entry is metadata; its
    images and annotations are never accessed during development training.
    """
    root = dataset_dir.resolve()
    manifest_path = root / "dataset-manifest.json"
    ledger_path = root / "checksums.sha256"
    if not manifest_path.is_file() or not ledger_path.is_file():
        raise ValueError("Frozen dataset manifest/checksum ledger missing; materialize it first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if manifest.get("annotation_task") != task:
        raise ValueError("Frozen dataset task does not match the training task")
    if manifest.get("source_registry_sha256") != sha256_file(registry_path):
        raise ValueError("Frozen dataset registry checksum mismatch; materialize updated data")
    if not set(splits).issubset(manifest.get("materialized_splits", [])):
        raise ValueError("Requested training split is not in the frozen dataset manifest")

    ledger: dict[str, str] = {}
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        if (not separator or len(digest) != 64
                or any(ch not in "0123456789abcdef" for ch in digest)):
            raise ValueError("Malformed frozen dataset checksum ledger")
        if name in ledger:
            raise ValueError(f"Duplicate checksum ledger entry: {name!r}")
        ledger[name] = digest
    manifest_digest = sha256_file(manifest_path)
    if ledger.get(manifest_path.name) != manifest_digest:
        raise ValueError("Frozen dataset manifest checksum mismatch")

    content_splits: dict[str, str] = {}
    summaries: dict[str, Any] = {}
    checked_names = {manifest_path.name}
    for split in splits:
        record = manifest["splits"][split]
        annotation_name = f"{split}/_annotations.coco.json"
        if record.get("output_annotations") != annotation_name:
            raise ValueError(f"Unexpected {split} annotation path")
        annotation_path = _contained_file(root, annotation_name)
        annotation_digest = sha256_file(annotation_path)
        if (annotation_digest != record.get("output_annotations_sha256")
                or ledger.get(annotation_name) != annotation_digest):
            raise ValueError(f"Frozen {split} annotations checksum mismatch")
        checked_names.add(annotation_name)
        data = json.loads(annotation_path.read_text(encoding="utf-8"))
        images = {item["file_name"]: item for item in data["images"]}
        file_records = record.get("files", [])
        names = [item["file_name"] for item in file_records]
        if (len(images) != len(data["images"]) or len(names) != len(set(names))
                or set(names) != set(images) or record.get("images") != len(images)):
            raise ValueError(f"Frozen {split} image manifest does not match COCO images")
        if record.get("annotations") != len(data["annotations"]):
            raise ValueError(f"Frozen {split} annotation count mismatch")
        for item in file_records:
            relative_name = f"{split}/{item['file_name']}"
            path = _contained_file(root, relative_name)
            digest = sha256_file(path)
            if (item.get("sha256") != digest or ledger.get(relative_name) != digest
                    or item.get("size_bytes") != path.stat().st_size):
                raise ValueError(f"Frozen image checksum/size mismatch: {relative_name}")
            checked_names.add(relative_name)
            previous_split = content_splits.get(digest)
            if previous_split is not None and previous_split != split:
                raise ValueError("Dataset leakage: identical image content across splits")
            content_splits[digest] = split
            decoded = cv2.imread(str(path))
            image = images[item["file_name"]]
            if decoded is None or decoded.shape[:2] != (image["height"], image["width"]):
                raise ValueError(f"Image cannot decode at declared dimensions: {relative_name}")

        registry_record = registry["splits"][split]
        registry_batches = registry_record.get("batches", [registry_record])
        sources = record.get("source_batches", [record])
        if len(sources) != len(registry_batches):
            raise ValueError(f"Frozen {split} source batch count differs from registry")
        for source, declared in zip(sources, registry_batches, strict=True):
            if source.get("source_batch_dir") != declared.get("batch_dir"):
                raise ValueError(f"Frozen {split} source batch differs from registry")
            for key in ("source_sha256", "parent_source_sha256", "source_match_id"):
                if source.get(key) != declared.get(key):
                    raise ValueError(f"Frozen {split} provenance mismatch: {key}")
            reviewed = _contained_file(
                project_root.resolve(),
                f"{declared['batch_dir']}/annotations.reviewed.coco.json",
            )
            if sha256_file(reviewed) != source.get("source_reviewed_annotations_sha256"):
                raise ValueError(f"Reviewed {split} labels changed after dataset freezing")
            _verify_review_export(reviewed)
            sidecar = declared.get("provenance_file")
            if sidecar is not None:
                if (source.get("provenance_file") != sidecar
                        or source.get("provenance_sha256") != declared.get("provenance_sha256")):
                    raise ValueError(f"Frozen {split} provenance sidecar differs from registry")
                sidecar_path = _contained_file(
                    reviewed.parent, sidecar,
                )
                if sha256_file(sidecar_path) != declared.get("provenance_sha256"):
                    raise ValueError(f"Frozen {split} provenance sidecar checksum mismatch")
        summaries[split] = {
            "images_checked": len(images),
            "annotations_sha256": annotation_digest,
            "source_batches_checked": len(sources),
        }
    # Extra selected-split entries can otherwise hide files omitted by the manifest.
    selected_ledger = {
        name for name in ledger
        if name == manifest_path.name or name.split("/", 1)[0] in splits
    }
    if selected_ledger != checked_names:
        raise ValueError("Frozen dataset ledger contains unexpected selected-split files")
    return {
        "status": "verified",
        "manifest_sha256": manifest_digest,
        "checksums_sha256": sha256_file(ledger_path),
        "registry_sha256": sha256_file(registry_path),
        "splits": summaries,
    }
