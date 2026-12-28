"""Prepare training-only temporal context around existing reviewed ball labels.

Only the central frame inherits a label. Neighbour frames are unlabelled context;
no detections, interpolations or absent-ball guesses become ground truth.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.dataset import validate_coco_file, validate_split_registry
from football_vision.training.integrity import _verify_review_export, sha256_file

OFFSETS = (-4, -2, 0, 2, 4)


def crop_bounds(box, width, height, size=256):
    x, y, w, h = box
    if not all(math.isfinite(v) for v in box) or min(w, h) <= 0:
        raise ValueError("Invalid box")
    if x < 0 or y < 0 or x+w > width or y+h > height:
        raise ValueError("Label exceeds source image")
    side = min(size, width, height)
    if max(w, h) > side:
        raise ValueError("Crop would truncate labelled ball")
    left = max(0, min(width-side, int(x+w/2)-side//2))
    top = max(0, min(height-side, int(y+h/2)-side//2))
    return left, top, side, side


def select_centres(data, per_state=6):
    """Spread selections across the source instead of taking adjacent examples."""
    if type(per_state) is not int or per_state < 1:
        raise ValueError("per_state must be positive")
    boxes = {a["image_id"]: a["bbox"] for a in data["annotations"]}
    selected = []
    for state in ("visible_partial", "visible_blurred", "visible_clear", "visible_stationary"):
        candidates = sorted((i for i in data["images"]
                             if i.get("ball_visibility") == state and i["id"] in boxes),
                            key=lambda i: i["source_frame_index"])
        indices = np.linspace(0, len(candidates)-1, min(per_state, len(candidates)), dtype=int)
        selected.extend((candidates[index], boxes[candidates[index]["id"]]) for index in indices)
    return selected


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def run(args):
    root = Path(__file__).resolve().parents[1]
    registry_path = args.registry.resolve()
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    validate_split_registry(registry_path, expected_task="ball")
    batch = args.batch.resolve()
    relative = batch.relative_to(root).as_posix()
    entries = registry["splits"]["train"].get("batches", [registry["splits"]["train"]])
    declared = next((b for b in entries if b["batch_dir"] == relative), None)
    if declared is None:
        raise ValueError("Only an explicitly registered training batch may be used")
    labels_path = batch / "annotations.reviewed.coco.json"
    validate_coco_file(labels_path, task="ball")
    _verify_review_export(labels_path)
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    info = data["info"]
    source = Path(info["parent_source_video"])
    digest = sha256_file(source)
    if not (digest == info["source_sha256"] == info["parent_source_sha256"]
            == declared["source_sha256"] == declared["parent_source_sha256"]):
        raise ValueError("Pilot requires a verified input-is-parent training source")
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError("Source cannot be opened")
    fps = capture.get(cv2.CAP_PROP_FPS)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "preparing", "kind": "training-temporal-context-pilot",
        "source_video": str(source), "source_sha256": digest, "fps": fps,
        "registry_sha256": sha256_file(registry_path),
        "reviewed_labels_path": str(labels_path), "reviewed_labels_sha256": sha256_file(labels_path),
        "script_sha256": sha256_file(Path(__file__)), "frame_offsets": list(OFFSETS),
        "limitations": ["Central labels inherited unchanged from saved reviews; not new human reviews.",
                        "Neighbour frames are context only, never inferred ground truth.",
                        "Ball-centred positives alone are not a balanced verifier dataset.",
                        "Training footage only; not evidence of generalization.",
                        "No training registry, user labels or checkpoint is modified."],
        "sequences": [],
    }
    rows = []
    try:
        for record, box in select_centres(data, args.per_state):
            index = record["source_frame_index"]
            if index+min(OFFSETS) < 0 or index+max(OFFSETS) >= count:
                continue
            if abs(record["source_timestamp_seconds"] - index/fps) > 1/fps:
                raise ValueError("Annotation timestamp/source frame mismatch")
            x, y, w, h = crop_bounds(box, record["width"], record["height"])
            sequence = {"source_image_id": record["id"], "centre_frame": index,
                        "centre_visibility": record["ball_visibility"],
                        "inherited_review_source": record.get("review_source"),
                        "source_bbox_xywh": box, "crop_xywh": [x,y,w,h],
                        "centre_bbox_xywh": [box[0]-x,box[1]-y,box[2],box[3]],
                        "sequence_review_status": "pending", "frames": []}
            directory = output / f"frame-{index:08d}"
            directory.mkdir()
            # Seek once then decode the small window sequentially.
            capture.set(cv2.CAP_PROP_POS_FRAMES, index+min(OFFSETS))
            tiles = []
            for frame_index in range(index+min(OFFSETS), index+max(OFFSETS)+1):
                ok, pixels = capture.read()
                if not ok or round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != frame_index+1:
                    raise ValueError("Could not verify exact source frame position")
                if pixels.shape[:2] != (record["height"], record["width"]):
                    raise ValueError("Source and reviewed image dimensions differ")
                offset = frame_index-index
                if offset not in OFFSETS:
                    continue
                crop = pixels[y:y+h, x:x+w]
                path = directory / f"{frame_index:08d}.png"
                if not cv2.imwrite(str(path), crop):
                    raise RuntimeError("Failed to export sequence image")
                sequence["frames"].append({"source_frame_index": frame_index,
                    "offset": offset, "file": path.relative_to(output).as_posix(),
                    "sha256": sha256_file(path), "has_label": offset == 0})
                tile = crop.copy()
                if offset == 0:
                    bx,by,bw,bh = sequence["centre_bbox_xywh"]
                    cv2.rectangle(tile, (round(bx),round(by)), (round(bx+bw),round(by+bh)), (255,0,255), 1)
                tile = cv2.copyMakeBorder(tile,32,0,0,0,cv2.BORDER_CONSTANT)
                cv2.putText(tile, f"{frame_index} {record['ball_visibility'].replace('visible_', '')}",
                            (5,20),0,.45,(255,255,255),1)
                tiles.append(tile)
            rows.append(np.hstack(tiles))
            manifest["sequences"].append(sequence)
        for start in range(0,len(rows),4):
            if not cv2.imwrite(str(output / f"review-page-{start//4+1}.jpg"), np.vstack(rows[start:start+4])):
                raise RuntimeError("Failed to save review sheet")
        _verify_review_export(labels_path)
        if sha256_file(labels_path) != manifest["reviewed_labels_sha256"]:
            raise ValueError("Reviewed labels changed during export")
        manifest["status"] = "prepared_requires_sequence_review"
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        capture.release()
        write_json(output / "manifest.json", manifest)
    print(f"Prepared {len(rows)} sequences / {len(rows)*len(OFFSETS)} context images: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-state", type=int, default=6)
    run(parser.parse_args())
