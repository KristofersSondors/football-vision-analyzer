"""Publish 500 contiguous, assistant-proposed ball choices for human review.

Specific to the inspected France sideline sequence. Never admits labels into
training and never modifies either prior review batch.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import cv2

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/annotations/ball-france-2min-full-20260928-pending-v1"
DEST = ROOT / "data/annotations/ball-france-next-858-1357-assistant-20260928-v1"
START, END = 858, 1357

HELD_ANCHORS = [
    (1200, 165.5, 313.5), (1210, 172.0, 310.0),
    (1220, 178.0, 306.0), (1230, 182.0, 304.0),
    (1240, 185.0, 301.5), (1250, 186.0, 303.0),
    (1260, 187.5, 306.5), (1270, 190.0, 307.0),
    (1275, 196.0, 292.0), (1280, 205.0, 280.0),
]
FLIGHT_ANCHORS = [
    (1273, 190, 299), (1275, 192, 287), (1280, 201, 276), (1285, 210, 266),
    (1290, 218, 256), (1295, 226, 248), (1300, 234, 241),
    (1305, 243, 236), (1310, 250, 232), (1315, 258, 229),
    (1320, 265, 227), (1325, 272, 226), (1330, 279, 226),
    (1335, 284, 227), (1340, 291, 229), (1345, 296, 232),
    (1355, 304, 224), (1357, 307, 226),
]


def expected(anchors, image_id):
    for left, right in zip(anchors, anchors[1:]):
        if left[0] <= image_id <= right[0]:
            amount = (image_id - left[0]) / (right[0] - left[0])
            return (left[1] + amount * (right[1] - left[1]),
                    left[2] + amount * (right[2] - left[2]))
    raise ValueError(f"No time anchor for {image_id}")


def select(proposals, center, max_distance=14, minimum_score=.1):
    choices = []
    for item in proposals:
        x, y, width, height = map(float, item["bbox"])
        if not (2 <= width <= 16 and 2 <= height <= 16):
            continue
        score = float(item.get("score", 0))
        if score < minimum_score:
            continue
        distance = ((x + width / 2 - center[0]) ** 2
                    + (y + height / 2 - center[1]) ** 2) ** .5
        if distance <= max_distance:
            choices.append((distance - score * 3, item))
    return min(choices, key=lambda choice: choice[0])[1] if choices else None


def bright_held_ball(frame, center):
    x0, x1, y0, y1 = 150, 205, 297, 328
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 165), (179, 95, 255))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    choices = []
    for index in range(1, count):
        x, y, width, height, area = map(int, stats[index])
        x += x0
        y += y0
        if not (5 <= area <= 65 and 2 <= width <= 13 and 3 <= height <= 12):
            continue
        distance = ((x + width / 2 - center[0]) ** 2
                    + (y + height / 2 - center[1]) ** 2) ** .5
        if distance <= 9:
            choices.append((distance, [max(0, x - 2), max(0, y - 2), width + 4, height + 4]))
    return min(choices, key=lambda item: item[0])[1] if choices else None


def proposed(visibility, bbox, proposal_id, reason):
    return {
        "visibility": visibility,
        "bbox": [round(float(number), 2) for number in bbox] if bbox is not None else None,
        "source_annotation_id": proposal_id,
        "reason": reason + "; assistant draft, verify before saving",
    }


def main():
    if DEST.exists():
        raise FileExistsError(f"Refusing to replace an existing review: {DEST}")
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
        if image_id <= 914:
            portion = (image_id - 858) / (914 - 858)
            center = (143 - portion * 8, 326 + portion * 14)
            item = select(proposals, center, 12, .2)
            if item is None:
                raise ValueError(f"Cannot locate the visually checked rolling ball: {image_id}")
            choice = proposed("visible_clear", item["bbox"], int(item["id"]),
                              "Rolling sideline ball, temporally checked proposal")
            methods["rolling_proposal"] += 1
        elif image_id <= 920:
            item = select(proposals, (134, 339), 12, .1)
            box = item["bbox"] if item is not None else [130, 335, 10, 10]
            choice = proposed("visible_partial", box, int(item["id"]) if item else None,
                              "Ball partially visible next to thrower's leg during pickup")
            methods["pickup_partial"] += 1
        elif image_id <= 1199:
            choice = proposed("occluded", None, None,
                              "Ball not separable from thrower's body and hands in ordered source crops")
            methods["pickup_carry_hidden"] += 1
        elif image_id <= 1272:
            center = expected(HELD_ANCHORS, image_id)
            image = images[image_id]
            frame = cv2.imread(str(SOURCE / "images" / image["file_name"]))
            box = bright_held_ball(frame, center)
            if box is None:
                box = [center[0] - 5, center[1] - 5, 10, 10]
                methods["held_interpolated"] += 1
            else:
                methods["held_pixels"] += 1
            choice = proposed("visible_partial" if image_id < 1210 else "visible_clear",
                              box, None, "Ball above thrower's shoulders, inspected temporal pixel path")
        else:
            center = expected(FLIGHT_ANCHORS, image_id)
            item = select(proposals, center, 16, .15)
            if item is not None:
                box = item["bbox"]
                proposal_id = int(item["id"])
                methods["flight_proposal"] += 1
            else:
                box = [center[0], center[1], 6, 6]
                proposal_id = None
                methods["flight_interpolated"] += 1
            choice = proposed("visible_blurred", box, proposal_id,
                              "Airborne throw-in ball selected by checked flight path")
        drafts[str(image_id)] = choice

    assert len(drafts) == 500
    subset = [images[image_id] for image_id in range(START, END + 1)]
    annotations = [item for item in coco["annotations"] if START <= item["image_id"] <= END]
    info = dict(coco["info"])
    info.update({
        "description": "Next contiguous 500 frames after completed throw-in review; assistant proposals only",
        "annotation_status": "unreviewed",
        "training_admitted": False,
        "parent_review_batch": str(SOURCE),
        "parent_annotations_sha256": sha256_file(source.annotation_path),
        "sampling_policy": "All consecutive source frames 858 through 1357",
    })
    (DEST / "images").mkdir(parents=True)
    for image in subset:
        name = image["file_name"]
        os.link(SOURCE / "images" / name, DEST / "images" / name)
    _write_json_atomic(DEST / "annotations.coco.json", {
        "info": info,
        "images": subset,
        "annotations": annotations,
        "categories": coco["categories"],
        "licenses": coco.get("licenses", []),
    })
    _write_json_atomic(DEST / "review-drafts.json", {
        "schema_version": "1.0",
        "annotation_task": "ball",
        "source_annotations_sha256": sha256_file(DEST / "annotations.coco.json"),
        "author": "assistant_temporal_visual_pass",
        "human_approved": False,
        "method": "Ordered unboxed full-frame sheets, enlarged pickup/throw/flight crops, temporally selected proposals and pixel components. Every frame gets a reviewable draft; none admitted to training.",
        "drafts": drafts,
    })
    session = BallAnnotationReviewStore(DEST).session_payload()
    assert len(session["items"]) == 500 and session["progress"]["reviewed"] == 0
    print(json.dumps({
        "batch": str(DEST), "frames": 500, "human_approved": 0,
        "training_admitted": False,
        "visibility": dict(Counter(item["visibility"] for item in drafts.values())),
        "methods": dict(methods),
    }, indent=2))


if __name__ == "__main__":
    main()
