"""Publish a separate pre-review geometry refinement; never edit saved reviews."""

import copy
import shutil
from collections import Counter

import cv2
import numpy as np
from stage_restored_game_review import OUT as ORIGINAL
from stage_restored_game_review import ROOT, geometry_tile

from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

OUT = ROOT / "data/annotations/restored-games-contact-100-20261027-v2"
BOXES = {1: [156, 153, 8.25, 8.75], 2: [155.75, 153, 9.25, 9.5],
         3: [155.25, 153.25, 8.75, 9.25], 4: [155, 154, 9.25, 9.25],
         5: [155.5, 153, 9.25, 9.75], 39: [151.5, 148, 17.75, 18.5]}


def main():
    if BallAnnotationReviewStore(ORIGINAL).session_payload()["progress"]["reviewed"]:
        raise ValueError("Saved original reviews need an explicit reconciliation, not replacement")
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "images").mkdir()
    (OUT / "geometry").mkdir()
    base = copy.deepcopy(read_json(ORIGINAL / "annotations.coco.json"))
    drafts = copy.deepcopy(read_json(ORIGINAL / "review-drafts.json"))
    evidence = copy.deepcopy(read_json(ORIGINAL / "selection-evidence.json"))
    by_id = {r["review_id"]: r for r in evidence["selections"]}
    changed_tiles = []
    for image in base["images"]:
        iid = image["id"]
        path = ORIGINAL / "images" / image["file_name"]
        pixels = cv2.imread(str(path))
        target = OUT / "images" / image["file_name"]
        if iid == 99:
            # Remove a peripheral ambiguous speck. This control is explicitly
            # crop-only; a potentially visible football must never be negative.
            pixels = pixels[16:48, 16:48]
            image["width"] = image["height"] = 32
            crop = image["source_crop_xywh"]
            image["source_crop_xywh"] = [crop[0] + 16, crop[1] + 16, 32, 32]
            cv2.imwrite(str(target), pixels)
            by_id[iid]["native_crop"] = image["source_crop_xywh"]
        else:
            shutil.copy2(path, target)
            if sha256_file(path) != sha256_file(target):
                raise ValueError("Copied pixels changed")
        draft = drafts["drafts"][str(iid)]
        if iid in BOXES:
            draft["bbox"] = BOXES[iid]
            by_id[iid]["bbox"] = BOXES[iid]
            by_id[iid]["box_refinement"] = "Explicit clean-pixel fit; remove glove/leg pixels outside ball extent."
        if iid == 35:
            draft["visibility"] = "visible_clear"
            by_id[iid]["visibility"] = "visible_clear"
        if iid <= 90:
            event = image["event_id"]
            draft["play_state"] = ("restart" if event in {5, 7} else
                                   "unknown" if event in {1, 11, 13, 20} else "in_play")
        by_id[iid]["image_sha256"] = sha256_file(target)
        if iid in {*BOXES, 35, 99}:
            changed_tiles.append(geometry_tile(pixels, draft["bbox"],
                f"review{iid} {draft['visibility']} refined"))
    base["info"]["description"] += " V2 refines six exact boxes and one visibility choice; crop99 is tightened to remove an ambiguous border."
    annotation_path = OUT / "annotations.coco.json"
    _write_json_atomic(annotation_path, base)
    drafts["source_annotations_sha256"] = sha256_file(annotation_path)
    _write_json_atomic(OUT / "review-drafts.json", drafts)
    for start in range(0, len(changed_tiles), 8):
        group = changed_tiles[start:start + 8]
        group += [np.zeros_like(changed_tiles[0])] * (8 - len(group))
        cv2.imwrite(str(OUT / "geometry" / f"refined-{start // 8 + 1}.png"),
                    np.vstack([np.hstack(group[j:j + 2]) for j in range(0, 8, 2)]))
    evidence.update(counts=dict(Counter(d["visibility"] for d in drafts["drafts"].values())),
        original_batch=str(ORIGINAL), original_annotations_sha256=sha256_file(ORIGINAL / "annotations.coco.json"),
        geometry_check_pending=True, training_admitted=False,
        all_100_choices_prefilled=True, original_human_reviews_modified=False)
    _write_json_atomic(OUT / "selection-evidence.json", evidence)
    progress = BallAnnotationReviewStore(OUT).session_payload()["progress"]
    if progress["total"] != 100 or progress["reviewed"]:
        raise ValueError("Unexpected pre-review state")
    print(progress, flush=True)
    print(evidence["counts"], flush=True)


if __name__ == "__main__":
    main()
