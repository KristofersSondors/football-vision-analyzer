"""Conservative promotion of exact reviewed controls, never propagated detections."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import cv2

from football_vision.ingestion import probe_video
from football_vision.tracking.active_ball import load_controls, validate_event
from football_vision.training.dataset import (
    BALL_CATEGORIES,
    validate_coco_file,
    validate_split_registry,
)


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def select_training_controls(state: dict) -> tuple[list[dict], list[dict]]:
    """Require current history; interval acceptance never approves a model box."""
    selected, withheld = [], []
    history = state.get("history", [])
    for key, value in sorted(state["events"].items(), key=lambda pair: int(pair[0])):
        frame = int(key)
        event = validate_event(value, width=state["width"], height=state["height"])
        edits = [(i, change) for i, change in enumerate(history) if change.get("frame") == frame]
        reason = None
        approval_index = None
        if event["action"] != "select":
            reason = "lost_control_is_not_a_negative_annotation"
        elif not edits or edits[-1][1].get("after") != value:
            reason = "missing_or_inconsistent_edit_history"
        elif event.get("author") == "assistant":
            approval_id = f"assistant:{frame}"
            approvals = [(i, change) for i, change in enumerate(history)
                         if change.get("queue_id") == approval_id]
            if (state.get("reviews", {}).get(approval_id) != "okay" or not approvals
                    or approvals[-1][1].get("after") != "okay" or approvals[-1][0] <= edits[-1][0]):
                reason = "assistant_box_not_approved_after_latest_edit"
            else:
                approval_index = approvals[-1][0]
                for i, change in enumerate(history):
                    interval = str(change.get("queue_id", "")).split(":")
                    if (i > approval_index and len(interval) == 2
                            and all(part.isdigit() for part in interval)
                            and int(interval[0]) <= frame <= int(interval[1])
                            and change.get("after") in {"needs_label", "uncertain"}):
                        reason = "later_interval_adjustment_requires_confirmation"
        if reason:
            withheld.append({"frame":frame, "reason":reason})
        else:
            selected.append({"frame":frame, "bbox":event["bbox"],
                             "review_source": "human_approved_assistant_control"
                             if event.get("author") == "assistant" else "human_drawn_control",
                             "edit_history_index": edits[-1][0], "approval_history_index":approval_index})
    return selected, withheld


def prepare_control_batch(controls_path: Path, lineage_path: Path, registry_path: Path,
                          output: Path, *, project_root: Path) -> dict:
    """Write a new positive-only training batch; never read the locked test batch."""
    if output.exists():
        raise ValueError("Output must be a new directory")
    if not output.resolve().is_relative_to(project_root.resolve()):
        raise ValueError("Training batch must stay within the project root")
    inputs = {str(p.resolve()):digest(p) for p in (controls_path, lineage_path, registry_path)}
    state = json.loads(controls_path.read_text(encoding="utf-8"))
    lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    validate_split_registry(registry_path, expected_task="ball")
    source = Path(state["source_video"])
    metadata = probe_video(source)
    source_hash = digest(source)
    inputs[str(source.resolve())] = source_hash
    load_controls(controls_path, source_sha256=source_hash, width=metadata.width,
                  height=metadata.height, stride=1, frame_count=metadata.frame_count)
    sample, parent = lineage["sample"], lineage["parent_source"]
    if (sample["sha256"] != source_hash or sample["frames"] != metadata.frame_count
            or abs(sample["fps"] - metadata.fps) > 1e-6
            or (sample["width"],sample["height"]) != (metadata.width, metadata.height)):
        raise ValueError("Lineage does not describe this controls video")
    parent_path = Path(parent["video"])
    parent_hash = digest(parent_path)
    if parent_hash != parent["sha256"]:
        raise ValueError("Parent video checksum changed")
    inputs[str(parent_path.resolve())] = parent_hash
    start = parent["interval_start_seconds"]
    end = parent["interval_end_seconds"]
    if (not all(type(v) in (int,float) and math.isfinite(v) for v in (start,end))
            or start < 0 or abs(end - start - metadata.duration_seconds) > .1):
        raise ValueError("Invalid parent interval")
    matching = [batch for batch in registry["splits"]["train"]["batches"]
                if batch["parent_source_sha256"] == parent_hash]
    if not matching or len({b["source_match_id"] for b in matching}) != 1:
        raise ValueError("Parent must have an established, unambiguous training match identity")
    match_id = matching[0]["source_match_id"]
    for split, entry in registry["splits"].items():
        if split == "train":
            continue
        for batch in entry["batches"]:
            if (batch["source_match_id"].casefold() == match_id.casefold()
                    or {source_hash,parent_hash} & {batch["source_sha256"],batch["parent_source_sha256"]}):
                raise ValueError("Dataset leakage: correction match occurs outside train")
    selected, withheld = select_training_controls(state)
    existing_times, image_hashes = [], set()
    # Only train and validation annotations/images are inspected. Test stays locked.
    for split in ("train", "valid"):
        for batch in registry["splits"][split]["batches"]:
            folder = (project_root / batch["batch_dir"]).resolve()
            path = folder / "annotations.reviewed.coco.json"
            inputs[str(path)] = digest(path)
            data = json.loads(path.read_text(encoding="utf-8"))
            for image in data["images"]:
                name = image["file_name"]
                if Path(name).name != name or "\\" in name or "/" in name:
                    raise ValueError("Unsafe existing image basename")
                image_path = folder / "images" / name
                image_hash = digest(image_path)
                inputs[str(image_path)] = image_hash
                image_hashes.add(image_hash)
                if batch["parent_source_sha256"] == parent_hash:
                    timestamp = (image.get("source_timestamp_seconds")
                                 if batch["source_sha256"] == parent_hash
                                 else image.get("parent_timestamp_seconds"))
                    if type(timestamp) not in (int,float) or not math.isfinite(timestamp):
                        raise ValueError("Same-parent batch lacks a timestamp mapping for duplicate checks")
                    existing_times.append(timestamp)
    deduplicated = []
    for item in selected:
        timestamp = start + item["frame"] / metadata.fps
        if any(abs(timestamp - other) < .5 / metadata.fps for other in existing_times):
            withheld.append({"frame":item["frame"], "reason":"existing_training_timestamp"})
        else:
            deduplicated.append(item)
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    images, annotations = [], []
    capture = cv2.VideoCapture(str(source))
    try:
        for item in deduplicated:
            frame = item["frame"]
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, pixels = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {frame}")
            ok, encoded = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise ValueError("Cannot encode training frame")
            encoded_bytes = encoded.tobytes()
            image_hash = hashlib.sha256(encoded_bytes).hexdigest()
            if image_hash in image_hashes:
                withheld.append({"frame":frame,"reason":"duplicate_image_bytes"})
                continue
            image_hashes.add(image_hash)
            ident = len(images) + 1
            filename = f"frame-{frame:08d}.jpg"
            (output / "images" / filename).write_bytes(encoded_bytes)
            images.append({"id":ident,"file_name":filename,"width":metadata.width,"height":metadata.height,
                           "source_frame_index":frame,"source_timestamp_seconds":frame/metadata.fps,
                           "source_sha256":source_hash,"parent_timestamp_seconds":start+frame/metadata.fps,
                           "parent_source_sha256":parent_hash,"source_match_id":match_id,
                           "review_status":"reviewed","ball_visibility":"visible_unspecified",
                           "visibility_basis":"Exact positive box; no clear/blurred/partial subtype asserted",
                           "review_source":item["review_source"],"controls_revision":state["revision"],
                           "edit_history_index":item["edit_history_index"],
                           "approval_history_index":item["approval_history_index"],"sha256":image_hash})
            box = item["bbox"]
            annotations.append({"id":ident,"image_id":ident,"category_id":1,"bbox":box,
                                "area":box[2]*box[3],"iscrowd":0,"review_source":item["review_source"]})
    finally:
        capture.release()
    if not images:
        raise ValueError("No eligible positive boxes remain")
    info = {"annotation_task":"ball","annotation_status":"reviewed",
            "description":"Exact human controls and explicitly approved assistant controls; positive-only supplement",
            "source_sha256":source_hash,"parent_source_sha256":parent_hash,"source_match_id":match_id,
            "parent_interval_start_seconds":start,"controls_sha256":inputs[str(controls_path.resolve())],
            "controls_revision":state["revision"],"intended_split":"train"}
    data = {"info":info,"licenses":[],"images":images,"annotations":annotations,"categories":BALL_CATEGORIES}
    candidate = output / "annotations.candidate.coco.json"
    candidate.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
    validate_coco_file(candidate, require_reviewed=True, task="ball")
    if any(digest(Path(p)) != expected for p,expected in inputs.items()):
        raise ValueError("An input changed during export; candidate batch not published")
    candidate.rename(output / "annotations.reviewed.coco.json")
    (output / "controls-source.json").write_text(json.dumps(state, indent=2)+"\n",encoding="utf-8")
    report = {"status":"prepared", "images":len(images), "annotations":len(annotations),"negative_images":0,
              "withheld_controls":withheld,"adjustment_flags":{k:v for k,v in state["reviews"].items()
                                                                if v != "okay"},
              "input_sha256":inputs,"locked_test_opened":False,
              "limitations":["Only active-match-ball labels, not exhaustive all-ball detection.",
                             "No propagated/recovered detections promoted.",
                             "Match is train-only; not an independent evaluation clip.",
                             "No inferred negative or visibility-subtype labels."]}
    (output / "promotion-report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    registry["splits"]["train"]["batches"].append({"batch_dir":output.resolve().relative_to(project_root.resolve()).as_posix(),
        "source_sha256":source_hash,"parent_source_sha256":parent_hash,"source_match_id":match_id,
        "images":len(images),"review_status":"reviewed","reviewed_annotations":len(annotations),"reviewed_negatives":0})
    new_registry = output / "training-splits.json"
    new_registry.write_text(json.dumps(registry,indent=2)+"\n",encoding="utf-8")
    validate_split_registry(new_registry, expected_task="ball")
    return report
