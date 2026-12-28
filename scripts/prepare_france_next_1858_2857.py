"""Publish review-only suggestions for 1,000 consecutive France match frames.

All choices are tentative. This creates a fresh batch and never admits labels
to training or changes a human-reviewed batch.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/annotations/ball-france-2min-full-20260928-pending-v1"
DEST = ROOT / "data/annotations/ball-france-next-1858-2857-assistant-20260928-v1"
START, END = 1858, 2857

# Checked in ordered full-frame overviews and enlarged candidate/thrower crops.
HELD = [
    (1858, 166, 235), (1883, 176, 235), (1908, 188, 240),
    (1933, 190, 242), (1958, 180, 245), (1983, 176, 242),
    (2008, 167, 234), (2033, 163, 230), (2058, 163, 228),
    (2077, 146, 221), (2098, 127, 222), (2118, 110, 225),
    (2138, 97, 231), (2158, 86, 235), (2178, 84, 237),
    (2192, 100, 240),
]
PLAY = [
    (2193, 105, 240), (2198, 124, 241), (2208, 151, 245),
    (2218, 175, 251), (2228, 195, 227), (2238, 213, 208),
    (2258, 224, 198), (2283, 218, 204), (2308, 218, 204),
    (2333, 267, 209), (2358, 302, 208), (2383, 365, 189),
    (2408, 379, 201), (2433, 393, 204), (2458, 413, 207),
    (2483, 400, 205), (2508, 375, 206), (2533, 351, 203),
    (2558, 333, 201), (2583, 319, 199), (2608, 299, 199),
    (2633, 273, 197), (2658, 255, 199), (2683, 247, 215),
    (2708, 237, 231), (2733, 231, 240), (2758, 225, 244),
    (2783, 215, 245), (2808, 199, 245), (2833, 188, 246),
    (2857, 185, 246),
]


def expected(anchors, image_id):
    for left, right in zip(anchors, anchors[1:]):
        if left[0] <= image_id <= right[0]:
            fraction = (image_id - left[0]) / (right[0] - left[0])
            return (left[1] + fraction * (right[1] - left[1]),
                    left[2] + fraction * (right[2] - left[2]))
    raise ValueError(f"No trajectory anchor for {image_id}")


def select(proposals, center, radius, score_floor):
    choices = []
    for item in proposals:
        x, y, width, height = map(float, item["bbox"])
        score = float(item.get("score", 0))
        if not (2 <= width <= 16 and 2 <= height <= 16 and score >= score_floor):
            continue
        distance = ((x + width / 2 - center[0]) ** 2 +
                    (y + height / 2 - center[1]) ** 2) ** .5
        if distance <= radius:
            choices.append((distance - 3 * score, item))
    return min(choices, key=lambda choice: choice[0])[1] if choices else None


def draft(visibility, bbox, proposal_id, reason):
    return {
        "visibility": visibility,
        "bbox": [round(float(value), 2) for value in bbox] if bbox is not None else None,
        "source_annotation_id": proposal_id,
        "reason": reason + "; assistant suggestion, verify before saving",
    }


def main():
    if DEST.exists():
        raise FileExistsError(f"Refusing to overwrite review batch: {DEST}")
    source = BallAnnotationReviewStore(SOURCE)
    coco = json.loads(source.annotation_path.read_text(encoding="utf-8"))
    images = {int(item["id"]): item for item in coco["images"]}
    by_image = {}
    for item in coco["annotations"]:
        by_image.setdefault(int(item["image_id"]), []).append(item)

    drafts = {}
    methods = Counter()
    for image_id in range(START, END + 1):
        proposals = by_image.get(image_id, [])
        if image_id <= 2192:
            center = expected(HELD, image_id)
            item = select(proposals, center, 13, .16)
            if item is not None:
                choice = draft("visible_partial", item["bbox"], int(item["id"]),
                               "Ball held by sideline thrower, selected on temporal hand path")
                methods["held_detector"] += 1
            elif image_id >= 2078:
                choice = draft("visible_partial", [center[0]-4, center[1]-4, 8, 8], None,
                               "Approximate overhead ball between thrower's hands; inspect box closely")
                methods["held_overhead_estimate"] += 1
            else:
                choice = draft("occluded", None, None,
                               "Ball merges with thrower's hands/shirt; no trustworthy detector match")
                methods["held_hidden"] += 1
        else:
            center = expected(PLAY, image_id)
            item = select(proposals, center, 18 if image_id < 2500 else 14, .18)
            if item is not None:
                visibility = "visible_blurred" if image_id <= 2410 else "visible_clear"
                choice = draft(visibility, item["bbox"], int(item["id"]),
                               "Ball selected along ordered throw-in and left-flank play path")
                methods["play_detector"] += 1
            else:
                choice = draft("occluded", None, None,
                               "No reliable ball proposal on checked play path; do not substitute board/boot candidate")
                methods["play_hidden"] += 1
        drafts[str(image_id)] = choice

    assert len(drafts) == 1000
    subset = [images[image_id] for image_id in range(START, END + 1)]
    annotations = [item for item in coco["annotations"] if START <= item["image_id"] <= END]
    info = dict(coco["info"])
    info.update({
        "description": "Contiguous France frames 1858–2857; assistant suggestions for human review",
        "annotation_status": "unreviewed", "training_admitted": False,
        "parent_review_batch": str(SOURCE),
        "parent_annotations_sha256": sha256_file(source.annotation_path),
        "sampling_policy": "All consecutive source frames 1858 through 2857",
    })
    (DEST / "images").mkdir(parents=True)
    for image in subset:
        name = image["file_name"]
        os.link(SOURCE / "images" / name, DEST / "images" / name)
    _write_json_atomic(DEST / "annotations.coco.json", {
        "info": info, "images": subset, "annotations": annotations,
        "categories": coco["categories"], "licenses": coco.get("licenses", []),
    })
    _write_json_atomic(DEST / "review-drafts.json", {
        "schema_version": "1.0", "annotation_task": "ball",
        "source_annotations_sha256": sha256_file(DEST / "annotations.coco.json"),
        "author": "assistant_temporal_visual_pass", "human_approved": False,
        "method": "Ordered source frames, enlarged candidate and thrower crops, temporal path; every suggestion needs human review and stays out of training.",
        "drafts": drafts,
    })
    session = BallAnnotationReviewStore(DEST).session_payload()
    assert len(session["items"]) == 1000 and session["progress"]["reviewed"] == 0
    print(json.dumps({
        "batch": str(DEST), "frames": 1000, "human_approved": 0,
        "training_admitted": False,
        "visibility": dict(Counter(item["visibility"] for item in drafts.values())),
        "methods": dict(methods),
    }, indent=2))


if __name__ == "__main__":
    main()
