"""Publish visually inspected drafts, preserving human edits and uncertainty."""

import copy
import json
from pathlib import Path

import cv2
from assistant_200_decisions import FRANCE, MANUAL, SOCCERTRACK

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/assistant-200-20260910"


def visibility(name, n):
    if name == "soccertrack":
        return "visible_blurred"
    if n in {
        15,
        17,
        35,
        36,
        37,
        38,
        39,
        40,
        41,
        42,
        43,
        44,
        45,
        46,
        47,
        48,
        49,
        50,
        51,
        52,
        94,
        95,
        96,
        97,
    }:
        return "visible_partial"
    if n in {76, 77, 78}:
        return "visible_stationary"
    if n in set(range(61, 76)) | {81, 82}:
        return "visible_blurred"
    return "visible_clear"


def publish(name, choices):
    batch = ROOT / f"data/annotations/ball-assistant-{name}-100-v1"
    parent_path = ROOT / f"data/annotations/ball-next-{name}-20260910"
    if (batch / "review-drafts.json").exists() or (batch / "review-state.json").exists():
        raise ValueError("Refusing to overwrite a published or reviewed batch")
    source = batch / "annotations.coco.json"
    data = json.loads(source.read_text())
    validate_coco_file(source, task="ball", require_reviewed=False)
    assert len(data["images"]) == 100
    assert data["info"]["annotation_status"] == "unreviewed"
    assert not set(choices).intersection(MANUAL[name])
    annotations = {a["id"]: a for a in data["annotations"]}
    by_frame = {i["source_frame_index"]: i for i in data["images"]}
    assert len(by_frame) == 100
    hashes = {}
    for item in data["images"]:
        file = batch / "images" / item["file_name"]
        pixels = cv2.imread(str(file))
        assert pixels is not None and pixels.shape[:2] == (item["height"], item["width"])
        hashes[item["id"]] = sha256_file(file)
    assert len(set(hashes.values())) == 100

    original = BallAnnotationReviewStore(parent_path)
    with original._transaction():
        original_hash = sha256_file(original.state_path) if original.state_path.exists() else None
        parent = json.loads((parent_path / "annotations.coco.json").read_text())
        parent_images = {i["id"]: i for i in parent["images"]}
        preserved = {}
        for key, review in original._state["reviews"].items():
            old = parent_images[int(key)]
            new = by_frame.get(old["source_frame_index"])
            if new is None:
                continue
            if sha256_file(parent_path / "images" / old["file_name"]) != hashes[new["id"]]:
                raise ValueError("Human review cannot be transferred to different pixels")
            copied = copy.deepcopy(review)
            copied["source_annotation_id"] = None
            copied["inherited_review"] = {
                "parent_image_id": old["id"],
                "parent_batch": str(parent_path),
                "original_source_annotation_id": review.get("source_annotation_id"),
            }
            preserved[str(new["id"])] = copied
        drafts = {}
        for n in sorted(set(choices) | set(MANUAL[name])):
            if str(n) in preserved:
                continue
            proposal = annotations[choices[n]] if n in choices else None
            if proposal is not None:
                assert proposal["image_id"] == n
            drafts[str(n)] = {
                "visibility": visibility(name, n),
                "bbox": proposal["bbox"] if proposal else MANUAL[name][n],
                "source_annotation_id": proposal["id"] if proposal else None,
                "reason": "assistant_temporally_supported_visual_draft_requires_human_box_and_visibility_check",
            }
        _write_json_atomic(
            batch / "review-drafts.json",
            {
                "schema_version": "1.0",
                "annotation_task": "ball",
                "source_annotations_sha256": sha256_file(source),
                "author": "assistant_visual_review",
                "human_approved": False,
                "method": "Inspected all 100 frame candidate/context sheets per batch, temporal action crops, and manual-box verification crops. Explicit visual proposal choices and manual boxes; ambiguous frames withheld, never labelled absent from detector silence.",
                "decision_script_sha256": sha256_file(
                    Path(__file__).with_name("assistant_200_decisions.py")
                ),
                "drafts": drafts,
            },
        )
        store = BallAnnotationReviewStore(batch)
        store._state["reviews"] = preserved
        store._state["assistant_fork_provenance"] = {
            "parent": str(parent_path),
            "parent_state_sha256": original_hash,
            "human_reviews_preserved": len(preserved),
        }
        _write_json_atomic(store.state_path, store._state)
        session = BallAnnotationReviewStore(batch).session_payload()
        after_hash = sha256_file(original.state_path) if original.state_path.exists() else None
        assert after_hash == original_hash
        assert len(session["items"]) == 100
        assert session["progress"]["reviewed"] == len(preserved)
    undecided = sorted(set(range(1, 101)) - {int(k) for k in drafts} - {int(k) for k in preserved})
    report = {
        "batch": str(batch),
        "frames_inspected": 100,
        "unique_image_files": len(set(hashes.values())),
        "visual_drafts": len(drafts),
        "manual_boxes": sum(k in MANUAL[name] for k in map(int, drafts)),
        "preserved_human_reviews": len(preserved),
        "uncertain_frame_ids": undecided,
        "uncertain_count": len(undecided),
        "negative_drafts": 0,
        "training_exported": False,
        "training_started": False,
        "human_verification_required": True,
        "notice": "Blank means uncertain, not absent. Check draft visibility and box extent. Parent reviews remain untouched.",
        "image_sha256": hashes,
    }
    _write_json_atomic(batch / "assistant-pass-report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "image_sha256"}))
    return report


if __name__ == "__main__":
    results = [publish("france", FRANCE), publish("soccertrack", SOCCERTRACK)]
    assert sum(r["frames_inspected"] for r in results) == 200
    _write_json_atomic(
        OUT / "verification.json", {"status": "ready_for_human_review", "batches": results}
    )
