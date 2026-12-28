"""Fork the throw-in review with a proposed decision on every unsaved frame.

Human reviews from the existing batch are copied verbatim under its lock.
Missing-ball proposals are filled from inspected temporal context, never from
detector silence alone. All new choices remain assistant drafts, not training.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/annotations/ball-france-throwin-followup-assistant-20260928-v1"
DEST = ROOT / "data/annotations/ball-france-throwin-all-choices-20260928-v1"


def draft(visibility, bbox, proposal_id, reason):
    return {
        "visibility": visibility,
        "bbox": bbox,
        "source_annotation_id": proposal_id,
        "reason": reason + "; assistant proposal, please verify before saving",
    }


def main() -> None:
    if DEST.exists():
        raise FileExistsError(f"Refusing to overwrite existing batch: {DEST}")
    source = BallAnnotationReviewStore(SOURCE)
    with source._transaction():
        saved = copy.deepcopy(source._state["reviews"])
        parent_state_sha256 = sha256_file(source.state_path)
        coco = copy.deepcopy(source._source)
        old_drafts = json.loads(source.drafts_path.read_text(encoding="utf-8"))["drafts"]
        image_ids = {int(item["id"]) for item in coco["images"]}
        proposals = {}
        for proposal in coco["annotations"]:
            proposals.setdefault(int(proposal["image_id"]), []).append(proposal)

        choices = {key: copy.deepcopy(value) for key, value in old_drafts.items()}
        # The human-reviewed continuation ends at 612 at the time of analysis.
        # Sideline source crops show no identifiable ball until it reappears
        # left of the thrower at 676. Do not mistake the white boot for a ball.
        for image_id in range(613, 676):
            choices[str(image_id)] = draft(
                "occluded", None, None,
                "Ball not visually separable behind the thrower in ordered source crops",
            )

        for image_id in range(676, 683):
            candidates = [
                item for item in proposals.get(image_id, [])
                if 148 <= item["bbox"][0] <= 153
                and 311 <= item["bbox"][1] <= 316
                and item["bbox"][2] <= 9
            ]
            if len(candidates) != 1:
                raise ValueError(f"Expected one actual-ball proposal for {image_id}: {candidates}")
            proposal = candidates[0]
            choices[str(image_id)] = draft(
                "visible_partial" if image_id <= 677 else "visible_clear",
                proposal["bbox"], int(proposal["id"]),
                "Ball re-emerges to left of thrower; selected ball proposal, not lower boot proposal",
            )

        before = [
            item for item in proposals[798]
            if 140 <= item["bbox"][0] <= 150 and 305 <= item["bbox"][1] <= 312
        ]
        after = [
            item for item in proposals[807]
            if 140 <= item["bbox"][0] <= 150 and 305 <= item["bbox"][1] <= 312
        ]
        if len(before) != 1 or len(after) != 1:
            raise ValueError("Could not anchor the eight-frame stationary-ball gap")
        for image_id in range(799, 807):
            t = (image_id - 798) / (807 - 798)
            box = [
                round((1 - t) * float(a) + t * float(b), 2)
                for a, b in zip(before[0]["bbox"], after[0]["bbox"])
            ]
            choices[str(image_id)] = draft(
                "visible_stationary", box, None,
                "Ball remains on pitch in consecutive enlarged source crops; box interpolated across detector gap",
            )

        missing = sorted(image_ids - set(map(int, saved)) - set(map(int, choices)))
        if missing:
            raise ValueError(f"Unsaved frames without a proposed decision: {missing}")

        (DEST / "images").mkdir(parents=True)
        for image in coco["images"]:
            name = image["file_name"]
            os.link(SOURCE / "images" / name, DEST / "images" / name)
        coco["info"].update({
            "description": "Throw-in review with complete assistant choices and preserved human saves",
            "annotation_status": "unreviewed",
            "training_admitted": False,
            "parent_review_batch": str(SOURCE),
            "parent_annotations_sha256": sha256_file(source.annotation_path),
            "parent_review_state_sha256_at_publication": parent_state_sha256,
        })
        _write_json_atomic(DEST / "annotations.coco.json", coco)
        _write_json_atomic(DEST / "review-drafts.json", {
            "schema_version": "1.0",
            "annotation_task": "ball",
            "source_annotations_sha256": sha256_file(DEST / "annotations.coco.json"),
            "author": "assistant_temporal_visual_pass",
            "human_approved": False,
            "method": "Every unsaved frame has a provisional visible, stationary, or fully hidden decision. Saved human choices take precedence. No training admission.",
            "drafts": choices,
        })
        next_store = BallAnnotationReviewStore(DEST)
        next_store._state["reviews"] = saved
        next_store._state["assistant_fork_provenance"] = {
            "parent": str(SOURCE),
            "parent_review_state_sha256": parent_state_sha256,
            "saved_human_reviews_preserved": len(saved),
        }
        _write_json_atomic(next_store.state_path, next_store._state)
        session = BallAnnotationReviewStore(DEST).session_payload()
        if session["progress"]["reviewed"] != len(saved):
            raise AssertionError("Human review count changed during fork")
        if sha256_file(source.state_path) != parent_state_sha256:
            raise AssertionError("The parent human review was modified")
    print(json.dumps({
        "batch": str(DEST),
        "total": len(image_ids),
        "human_reviews_preserved": len(saved),
        "unsaved_with_assistant_choices": len(image_ids) - len(saved),
        "missing_choices": 0,
        "training_admitted": False,
        "progress": session["progress"],
    }, indent=2))


if __name__ == "__main__":
    main()
