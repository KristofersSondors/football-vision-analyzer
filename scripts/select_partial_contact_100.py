"""Select 100 visually screened partial-ball proposals; never train on drafts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/annotations/partial-contact-review-160-20260929"
SOURCE_AUDIT = ROOT / "outputs/partial-contact-review-160-20260929"
DEST = ROOT / "data/annotations/partial-ball-review-100-20260929-v2"
AUDIT = ROOT / "outputs/partial-ball-review-100-20260929-v2"
# Chosen from all eight contact sheets. Adjacent frames still need individual verification.
SEEDS = (4, 11, 16, 20, 22, 23, 24, 33, 38, 40,
         42, 43, 53, 64, 66, 84, 96, 98, 101, 103)


def main() -> None:
    if DEST.exists() or AUDIT.exists():
        raise ValueError("Refusing to overwrite a review")
    (DEST / "images").mkdir(parents=True)
    AUDIT.mkdir(parents=True)
    source_data = json.loads((SOURCE / "annotations.coco.json").read_text(encoding="utf-8"))
    source_drafts = json.loads((SOURCE / "review-drafts.json").read_text(encoding="utf-8"))["drafts"]
    source_manifest = json.loads((SOURCE_AUDIT / "manifest.json").read_text(encoding="utf-8"))
    selected = [row for row in source_manifest if row["source_seed_number"] in SEEDS]
    assert len(selected) == 100
    source_images = {int(row["id"]): row for row in source_data["images"]}
    images, drafts, manifest, tiles = [], {}, [], []
    for new_id, row in enumerate(selected, 1):
        old_id = row["image_id"]
        old_image = source_images[old_id]
        new_image = dict(old_image, id=new_id)
        images.append(new_image)
        src = SOURCE / "images" / old_image["file_name"]
        shutil.copy2(src, DEST / "images" / new_image["file_name"])
        proposal = source_drafts[str(old_id)]
        drafts[str(new_id)] = dict(visibility="visible_partial", bbox=proposal["bbox"],
                                   source_annotation_id=None,
                                   reason="Provisional partial-ball candidate from a contact sequence. Verify that the real ball is boxed and part is hidden; choose clear/blurred/hidden if appropriate. Never automatically train.")
        manifest.append(dict(image_id=new_id, source_seed_number=row["source_seed_number"],
                             offset=row["offset"], source_frame_index=row["source_frame_index"],
                             template_score=row["template_score"], candidate_not_ground_truth=True))
        frame = cv2.imread(str(src))
        x, y, w, h = map(int, map(round, proposal["bbox"]))
        cx, cy = x+w//2, y+h//2
        left = max(0, min(frame.shape[1]-100, cx-50))
        top = max(0, min(frame.shape[0]-100, cy-50))
        tile = cv2.resize(frame[top:top+100, left:left+100], (240, 240),
                          interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(tile, (round((x-left)*2.4), round((y-top)*2.4)),
                      (round((x+w-left)*2.4), round((y+h-top)*2.4)), (255, 0, 255), 2)
        cv2.putText(tile, f"{new_id:03d} s{row['source_seed_number']} {row['offset']:+d}",
                    (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
        tiles.append(tile)
    data = dict(source_data, images=images, annotations=[])
    data["info"] = dict(source_data["info"], annotation_status="unreviewed",
                        training_admitted=False,
                        selection_note="20 distinct moments x five frames. Provisional partial cases selected from assistant contact sheets; all require individual human verification.")
    _write_json_atomic(DEST / "annotations.coco.json", data)
    _write_json_atomic(DEST / "review-drafts.json", dict(
        schema_version="1.0", annotation_task="ball",
        source_annotations_sha256=sha256_file(DEST / "annotations.coco.json"),
        author="assistant_screened_provisional_contact_cases", human_approved=False,
        method="Visual contact-sheet screening of seed moments, followed by five-frame local box propagation. Candidate visibility is not ground truth.",
        drafts=drafts))
    _write_json_atomic(AUDIT / "manifest.json", manifest)
    for offset in range(0, len(tiles), 20):
        page = tiles[offset:offset+20]
        sheet = np.vstack([np.hstack(page[row:row+5]) for row in range(0, 20, 5)])
        assert cv2.imwrite(str(AUDIT / f"contact-{offset//20+1:02d}.jpg"), sheet)
    progress = BallAnnotationReviewStore(DEST).session_payload()["progress"]
    assert progress["total"] == 100 and progress["reviewed"] == 0
    print(json.dumps(dict(progress=progress, review=str(DEST), audit=str(AUDIT))))


if __name__ == "__main__":
    main()
