"""Publish visually selected positives and wrong-object crops for human review."""

import copy
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/annotations/post-infactory-hardcases-150-v1"
OUT = ROOT / "data/annotations/post-infactory-focused-34-v2"
AUDIT = ROOT / "outputs/training-experiments/infactory-reviewed-160-v1/failure-mining"
POSITIVES = [10, 14, 16, 23, 25, 26, 27, 29, 30, 31, 34, 56, 67, 69, 72, 75, 76, 82, 83, 84, 89, 97]
NEGATIVES = [5, 6, 8, 44, 57, 78, 82, 83, 84, 90, 91, 95]
MANUAL = {82: [113, 427, 9, 8], 83: [747, 422, 7, 7], 84: [422, 298, 8, 7]}
BLURRED = {10, 14, 16, 27, 29, 30, 31, 34}
PARTIAL = {75}


def main():
    if OUT.exists():
        raise FileExistsError("Preserve the existing review")
    original = json.loads((RAW / "annotations.coco.json").read_text())
    selection = json.loads((RAW / "selection-audit.json").read_text())
    mapping = {r["image_id"]: r for r in selection["images"]}
    images_by_id = {i["id"]: i for i in original["images"]}
    (OUT / "images").mkdir(parents=True)
    images, annotations, drafts, provenance = [], [], {}, []
    for source_id, negative in [(i, False) for i in POSITIVES] + [(i, True) for i in NEGATIVES]:
        old = images_by_id[source_id]
        row = mapping[source_id]
        px = cv2.imread(str(RAW / "images" / old["file_name"]))
        i = len(images) + 1
        name = f"{'negative-crop' if negative else 'ball'}-{i:03d}.jpg"
        im = copy.deepcopy(old)
        im.update(id=i, file_name=name)
        if negative:
            x, y, w, h = row["predictions"][0]["bbox"]
            side = max(40, int(max(w, h) + 16))
            left = max(0, min(px.shape[1] - side, int(x + w / 2 - side / 2)))
            top = max(0, min(px.shape[0] - side, int(y + h / 2 - side / 2)))
            cropped = px[top : top + side, left : left + side]
            cv2.imwrite(str(OUT / "images" / name), cropped, [cv2.IMWRITE_JPEG_QUALITY, 98])
            im.update(width=side, height=side, source_crop_xywh=[left, top, side, side])
            visibility = "out_of_frame"
            box = None
            reason = "Targeted wrong-object crop. The active ball is outside this crop. Verify that no visible ball is inside before saving; this teaches rejection of equipment, signs, clothing or boots."
        else:
            os.link(RAW / "images" / old["file_name"], OUT / "images" / name)
            box = MANUAL.get(source_id, row["predictions"][0]["bbox"])
            x, y, w, h = box
            box = [
                round(max(0, x - 1), 1),
                round(max(0, y - 1), 1),
                round(w + 2, 1),
                round(h + 2, 1),
            ]
            box[2] = min(box[2], old["width"] - box[0])
            box[3] = min(box[3], old["height"] - box[1])
            visibility = (
                "visible_partial"
                if source_id in PARTIAL
                else "visible_blurred"
                if source_id in BLURRED
                else "visible_clear"
            )
            reason = "Assistant visual selection from the full-frame and magnified crop inspection. Verify the ball extent and visibility."
            if source_id in MANUAL:
                reason += " Replaced the equipment detection with a manually located ball."
            annotations.append(
                dict(
                    id=len(annotations) + 1,
                    image_id=i,
                    category_id=1,
                    bbox=box,
                    area=box[2] * box[3],
                    iscrowd=0,
                    proposal_status="assistant_unapproved",
                )
            )
        images.append(im)
        drafts[str(i)] = dict(
            visibility=visibility, bbox=box, source_annotation_id=None, reason=reason
        )
        provenance.append(
            dict(
                image_id=i,
                raw_candidate_image_id=source_id,
                kind="wrong_object_crop" if negative else "full_frame_ball",
                parent_image=str(RAW / "images" / old["file_name"]),
                parent_image_sha256=sha256_file(RAW / "images" / old["file_name"]),
                source_crop_xywh=im.get("source_crop_xywh"),
            )
        )
    digest = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    labels = dict(
        info=dict(
            annotation_task="ball",
            annotation_status="unreviewed",
            source_sha256=digest,
            source_match_id="mixed-training-matches",
            training_admitted=False,
            intended_split="train_candidate_pending_review",
            note="22 full-frame ball proposals and 12 targeted ball-absent crops; all are drafts pending human verification. Ambiguous negative crops removed after visual inspection. Original parents and offsets are retained. Split by parent source before training.",
        ),
        images=images,
        annotations=annotations,
        categories=[dict(id=1, name="ball")],
        licenses=[],
    )
    _write_json_atomic(OUT / "annotations.coco.json", labels)
    _write_json_atomic(
        OUT / "review-drafts.json",
        dict(
            schema_version="1.0",
            annotation_task="ball",
            source_annotations_sha256=sha256_file(OUT / "annotations.coco.json"),
            author="assistant_visual_selection",
            human_approved=False,
            method="Curated full-frame positive proposals plus visually inspected targeted wrong-object crops. No automatic training admission.",
            drafts=drafts,
        ),
    )
    _write_json_atomic(
        OUT / "provenance.json",
        dict(
            images=provenance,
            training_admitted=False,
            raw_candidate_count=len(original["images"]),
            raw_candidates_not_published=sorted(
                set(images_by_id) - set(POSITIVES) - set(NEGATIVES)
            ),
        ),
    )
    for offset in range(0, len(images), 12):
        sheet = np.full((3 * 240, 4 * 320, 3), 24, np.uint8)
        for j, im in enumerate(images[offset : offset + 12]):
            px = cv2.imread(str(OUT / "images" / im["file_name"]))
            draft = drafts[str(im["id"])]
            if draft["bbox"]:
                x, y, w, h = draft["bbox"]
                side = max(50, int(max(w, h) * 2))
                cx, cy = x + w / 2, y + h / 2
                left = max(0, min(px.shape[1] - side, int(cx - side / 2)))
                top = max(0, min(px.shape[0] - side, int(cy - side / 2)))
                px = px[top : top + side, left : left + side]
                cv2.rectangle(
                    px,
                    (round(x - left), round(y - top)),
                    (round(x + w - left), round(y + h - top)),
                    (255, 0, 255),
                    1,
                )
            panel = np.full((240, 320, 3), 24, np.uint8)
            panel[25:225, 60:260] = cv2.resize(px, (200, 200), interpolation=cv2.INTER_NEAREST)
            cv2.putText(
                panel, f"#{im['id']} {draft['visibility']}", (3, 18), 0, 0.48, (255, 255, 255), 1
            )
            r, c = divmod(j, 4)
            sheet[r * 240 : (r + 1) * 240, c * 320 : (c + 1) * 320] = panel
        cv2.imwrite(str(AUDIT / f"curated-{offset + 1:03d}.jpg"), sheet)
    session = BallAnnotationReviewStore(OUT).session_payload()
    assert session["machine_drafts"]["complete"] and session["progress"]["reviewed"] == 0
    print(
        json.dumps(
            dict(batch=str(OUT), progress=session["progress"], drafts=session["machine_drafts"]),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
