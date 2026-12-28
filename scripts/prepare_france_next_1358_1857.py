"""Create review-only ball drafts for the next 500 consecutive France frames.

The anchors come from ordered full-frame and enlarged-crop inspection. These
remain suggestions; saving a frame in the review UI is the human decision.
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
DEST = ROOT / "data/annotations/ball-france-next-1358-1857-assistant-20260928-v2"
START, END = 1358, 1857

FLIGHT = [
    (1358, 309, 225), (1383, 329, 211), (1408, 344, 211),
    (1433, 354, 198), (1458, 364, 211), (1473, 368, 206),
    (1483, 358, 205), (1508, 342, 213), (1533, 326, 213),
    (1558, 245, 222), (1583, 187, 224), (1608, 132, 232),
    (1633, 76, 249), (1658, 13, 261), (1662, 2, 264),
]
RESTART_APPROACH = [
    (1712, 120, 215), (1715, 124, 222), (1720, 128, 234),
    (1725, 132, 245), (1730, 133, 241), (1735, 131, 236),
    (1740, 130, 232), (1747, 130, 228),
]
HELD = [
    (1775, 138, 226), (1790, 140, 229), (1810, 145, 234),
    (1830, 153, 234), (1857, 165, 236),
]


def expected(anchors, image_id):
    for left, right in zip(anchors, anchors[1:]):
        if left[0] <= image_id <= right[0]:
            fraction = (image_id - left[0]) / (right[0] - left[0])
            return (left[1] + fraction * (right[1] - left[1]),
                    left[2] + fraction * (right[2] - left[2]))
    raise ValueError(f"No temporal anchor for frame {image_id}")


def select(proposals, center, max_distance=15, minimum_score=.12):
    choices = []
    for item in proposals:
        x, y, width, height = map(float, item["bbox"])
        score = float(item.get("score", 0))
        if not (2 <= width <= 16 and 2 <= height <= 16 and score >= minimum_score):
            continue
        distance = ((x + width / 2 - center[0]) ** 2 +
                    (y + height / 2 - center[1]) ** 2) ** .5
        if distance <= max_distance:
            choices.append((distance - 3 * score, item))
    return min(choices, key=lambda choice: choice[0])[1] if choices else None


def draft(visibility, bbox, proposal_id, reason):
    return {
        "visibility": visibility,
        "bbox": [round(float(value), 2) for value in bbox] if bbox is not None else None,
        "source_annotation_id": proposal_id,
        "reason": reason + "; assistant draft—verify before saving",
    }


def visible(proposals, center, visibility, reason, methods, max_distance=15):
    item = select(proposals, center, max_distance)
    if item is not None:
        methods["temporal_detector"] += 1
        return draft(visibility, item["bbox"], int(item["id"]), reason)
    methods["interpolated_review_box"] += 1
    return draft(visibility, [center[0] - 4, center[1] - 4, 8, 8], None,
                 reason + "; approximate box without detector match")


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
        if 1480 <= image_id <= 1489 or 1537 <= image_id <= 1547:
            choice = draft("occluded", None, None,
                           "Flight temporarily merges with players; detector/interpolation not trustworthy")
            methods["flight_hidden"] += 1
        elif image_id <= 1662:
            center = expected(FLIGHT, image_id)
            choice = visible(proposals, center, "visible_blurred",
                             "Fast moving ball followed along ordered pass-to-touchline path",
                             methods, 18)
        elif image_id <= 1711:
            choice = draft("out_of_frame", None, None,
                           "Ball crossed left image edge; restart ball not yet visible in inspected sideline crops")
            methods["outside_picture"] += 1
        elif image_id <= 1747:
            center = expected(RESTART_APPROACH, image_id)
            choice = visible(proposals, center, "visible_clear",
                             "Ball reappears to left of sideline thrower", methods, 13)
        elif image_id <= 1774:
            choice = draft("occluded", None, None,
                           "Ball obscured during pickup/transfer near thrower's body")
            methods["pickup_hidden"] += 1
        else:
            center = expected(HELD, image_id)
            item = select(proposals, center, 13)
            if item is None:
                choice = draft("occluded", None, None,
                               "Ball in thrower's hands but cannot be separated reliably from shirt/hands")
                methods["held_hidden"] += 1
            else:
                choice = draft("visible_partial", item["bbox"], int(item["id"]),
                               "Ball in hands of white-shirted sideline thrower")
                methods["held_detector"] += 1
        drafts[str(image_id)] = choice

    assert len(drafts) == 500
    subset = [images[image_id] for image_id in range(START, END + 1)]
    annotations = [item for item in coco["annotations"] if START <= item["image_id"] <= END]
    info = dict(coco["info"])
    info.update({
        "description": "Contiguous France frames 1358–1857; assistant suggestions for human review",
        "annotation_status": "unreviewed",
        "training_admitted": False,
        "parent_review_batch": str(SOURCE),
        "parent_annotations_sha256": sha256_file(source.annotation_path),
        "sampling_policy": "All consecutive source frames 1358 through 1857",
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
        "method": "Ordered source frames, native-resolution candidate crops and enlarged sideline crops; all choices require human review and remain out of training.",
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
