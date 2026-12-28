"""Turn the read-only mixed shortlist into source-safe review batches."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/annotations/ball-hard-moments-200-20261001"
OUTPUT = ROOT / "data/annotations/ball-hard-moments-review-20261001"
MATCHES = {
    "afa-olaine-v-fs-metta": "amateur",
    "france-v-united-states-2019-wwc": "france",
}


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    source = json.loads((SOURCE / "annotations.coco.json").read_text(encoding="utf-8"))
    source_drafts = json.loads((SOURCE / "review-drafts.json").read_text(encoding="utf-8"))["drafts"]
    audit = json.loads((SOURCE / "selection-audit.json").read_text(encoding="utf-8"))
    if (SOURCE / "review-state.json").exists():
        raise ValueError("Mixed shortlist was already reviewed; do not split its state")
    by_image = {image["id"]: image for image in source["images"]}
    by_annotation: dict[int, list[dict]] = {}
    for row in source["annotations"]:
        by_annotation.setdefault(row["image_id"], []).append(row)
    OUTPUT.mkdir(parents=True)
    summary = {}
    for match, name in MATCHES.items():
        rows = [row for row in audit["images"] if row["source_match_id"] == match]
        batch = OUTPUT / name
        (batch / "images").mkdir(parents=True)
        images, annotations, drafts, provenance = [], [], {}, []
        digests = {row["source_sha256"] for row in rows}
        if len(digests) != 1:
            raise ValueError(f"Expected one source digest for {name}")
        for new_id, original in enumerate(rows, 1):
            old_id = original["image_id"]
            image = copy.deepcopy(by_image[old_id])
            shutil.copy2(SOURCE / "images" / image["file_name"], batch / "images" / image["file_name"])
            image["id"] = new_id
            images.append(image)
            old_to_new_ann = {}
            for annotation in by_annotation.get(old_id, []):
                newer = copy.deepcopy(annotation)
                newer.update(id=len(annotations) + 1, image_id=new_id)
                annotations.append(newer)
                old_to_new_ann[annotation["id"]] = newer["id"]
            if str(old_id) in source_drafts:
                draft = copy.deepcopy(source_drafts[str(old_id)])
                draft["source_annotation_id"] = old_to_new_ann[draft["source_annotation_id"]]
                drafts[str(new_id)] = draft
            provenance.append(dict(original, image_id=new_id, mixed_shortlist_image_id=old_id))
        _write_json_atomic(batch / "annotations.coco.json", dict(
            info=dict(annotation_task="ball", annotation_status="unreviewed", training_admitted=False,
                      intended_split="train_candidate_pending_review", source_sha256=next(iter(digests)),
                      parent_source_sha256=next(iter(digests)), source_match_id=match,
                      selection="Distinct hard moments; all model proposals require human review"),
            images=images, annotations=annotations, categories=source["categories"], licenses=[],
        ))
        _write_json_atomic(batch / "review-drafts.json", dict(
            schema_version="1.0", annotation_task="ball",
            source_annotations_sha256=sha256_file(batch / "annotations.coco.json"),
            author="automatic_detector_not_visual_review", human_approved=False,
            method="Unverified model suggestions; empty draft does not mean absent ball.", drafts=drafts,
        ))
        _write_json_atomic(batch / "selection-audit.json", dict(
            match=match, source_sha256=next(iter(digests)), human_reviewed=False,
            training_admitted=False, source_mixed_shortlist_sha256=sha256_file(SOURCE / "selection-audit.json"),
            images=provenance,
        ))
        progress = BallAnnotationReviewStore(batch).session_payload()["progress"]
        if progress["reviewed"]:
            raise AssertionError("Batch should not contain reviews")
        summary[name] = dict(path=str(batch), frames=len(images), drafts=len(drafts), reviewed=0)
    _write_json_atomic(OUTPUT / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
