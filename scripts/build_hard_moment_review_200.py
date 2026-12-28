"""Build a non-training review queue from existing, unreviewed match frames.

The input proposal boxes are model suggestions, not verified ball locations. This
script never edits the source batches or admits its output to a training split.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "data/annotations/review-1000-20260928"
OUTPUT = ROOT / "data/annotations/ball-hard-moments-200-20261001"
REGISTRY = ROOT / "data/annotations/contact-negative-corrections-3-v1/training-splits.json"
POOLS = {
    "amateur": ["amateur-05"],
    "france": [f"france-{index:02d}" for index in range(1, 6)],
}
TARGETS = {"amateur": 85, "france": 115}


def _used_source_times() -> dict[str, list[float]]:
    """Exclude reviewed data, including reviewed but not yet registered frames."""
    times: dict[str, list[float]] = {}
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for split_name in ("train", "valid", "test"):
        for record in registry["splits"][split_name]["batches"]:
            path = ROOT / record["batch_dir"] / "annotations.reviewed.coco.json"
            if not path.exists():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            digest = record.get("parent_source_sha256") or record["source_sha256"]
            for image in data["images"]:
                value = image.get("parent_source_timestamp_seconds", image.get("source_timestamp_seconds"))
                if value is not None:
                    times.setdefault(digest, []).append(float(value))
    for path in (ROOT / "data/annotations").rglob("review-state.json"):
        if OUTPUT in path.parents:
            continue
        source_path = path.parent / "annotations.coco.json"
        if not source_path.exists():
            continue
        data = json.loads(source_path.read_text(encoding="utf-8"))
        reviews = json.loads(path.read_text(encoding="utf-8")).get("reviews", {})
        digest = data["info"].get("parent_source_sha256", data["info"].get("source_sha256"))
        by_id = {str(image["id"]): image for image in data["images"]}
        for image_id in reviews:
            image = by_id.get(str(image_id))
            if image is None:
                continue
            value = image.get("parent_source_timestamp_seconds", image.get("source_timestamp_seconds"))
            if digest and value is not None:
                times.setdefault(digest, []).append(float(value))
    return times


def _candidates(used_times: dict[str, list[float]]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {name: [] for name in POOLS}
    for name, folders in POOLS.items():
        for folder in folders:
            source_dir = SOURCE_ROOT / folder
            data = json.loads((source_dir / "annotations.coco.json").read_text(encoding="utf-8"))
            digest = data["info"]["source_sha256"]
            annotations: dict[int, list[dict]] = {}
            for row in data["annotations"]:
                annotations.setdefault(int(row["image_id"]), []).append(row)
            drafts = json.loads((source_dir / "review-drafts.json").read_text(encoding="utf-8"))["drafts"]
            for image in data["images"]:
                timestamp = float(image["source_timestamp_seconds"])
                if any(abs(timestamp - used) <= 1.0 for used in used_times.get(digest, [])):
                    continue
                rows = sorted(annotations.get(image["id"], []), key=lambda row: row["score"], reverse=True)
                top = rows[0]["score"] if rows else 0.0
                gap = top - rows[1]["score"] if len(rows) > 1 else top
                has_draft = str(image["id"]) in drafts
                # Multiple plausible objects, weak response, and no draft need the
                # most human attention. Time diversity is enforced below.
                priority = (2.0 if not has_draft else 0.0) + (1.0 - top) + (1.0 - gap)
                grouped[name].append(dict(
                    source_dir=source_dir, source_data=data, image=image, rows=rows,
                    draft=drafts.get(str(image["id"])), priority=priority,
                    timestamp=timestamp,
                ))
    return grouped


def _select(grouped: dict[str, list[dict]]) -> list[dict]:
    selected: list[dict] = []
    for name, target in TARGETS.items():
        accepted: list[dict] = []
        for item in sorted(grouped[name], key=lambda row: row["priority"], reverse=True):
            if all(abs(item["timestamp"] - other["timestamp"]) >= 3.0 for other in accepted):
                accepted.append(item)
                if len(accepted) == target:
                    break
        if len(accepted) != target:
            raise ValueError(f"Only {len(accepted)} distinct {name} moments available, need {target}")
        selected.extend(accepted)
    return sorted(selected, key=lambda row: (row["source_data"]["info"]["source_match_id"], row["timestamp"]))


def build() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Review batch already exists; refusing to overwrite {OUTPUT}")
    used_times = _used_source_times()
    selected = _select(_candidates(used_times))
    (OUTPUT / "images").mkdir(parents=True)
    images: list[dict] = []
    annotations: list[dict] = []
    drafts: dict[str, dict] = {}
    provenance: list[dict] = []
    for new_id, item in enumerate(selected, 1):
        old_image = item["image"]
        old_file = item["source_dir"] / "images" / old_image["file_name"]
        new_name = f"{new_id:03d}-{item['source_dir'].name}-{old_image['file_name']}"
        shutil.copy2(old_file, OUTPUT / "images" / new_name)
        new_image = copy.deepcopy(old_image)
        new_image.update(id=new_id, file_name=new_name)
        images.append(new_image)
        new_rows = []
        for row in item["rows"]:
            new_row = copy.deepcopy(row)
            new_row.update(id=len(annotations) + 1, image_id=new_id)
            annotations.append(new_row)
            new_rows.append(new_row)
        if item["draft"] is not None:
            matching = next((row for row in new_rows if row["bbox"] == item["draft"]["bbox"]), None)
            if matching is not None:
                draft = copy.deepcopy(item["draft"])
                draft["source_annotation_id"] = matching["id"]
                draft["reason"] = "unverified_model_suggestion: check the active ball, not boots, lines, or spare balls"
                draft["confidence"] = matching["score"]
                drafts[str(new_id)] = draft
        provenance.append(dict(
            image_id=new_id, source_batch=str(item["source_dir"].relative_to(ROOT)),
            source_image_id=old_image["id"], source_sha256=item["source_data"]["info"]["source_sha256"],
            source_match_id=item["source_data"]["info"]["source_match_id"],
            source_timestamp_seconds=item["timestamp"], priority=round(item["priority"], 4),
            proposal_count=len(item["rows"]), has_draft=str(new_id) in drafts,
        ))
    output_data = dict(
        info=dict(annotation_task="ball", annotation_status="unreviewed", training_admitted=False,
                  intended_split="train_candidate_pending_review", source_match_id="mixed-training-matches",
                  selection="200 spaced-out uncertain moments from existing unreviewed training-match frames",
                  note="Model proposals are NOT verified labels; an empty draft is NOT proof of no ball."),
        images=images, annotations=annotations, categories=[dict(id=1, name="ball")], licenses=[],
    )
    _write_json_atomic(OUTPUT / "annotations.coco.json", output_data)
    _write_json_atomic(OUTPUT / "review-drafts.json", dict(
        schema_version="1.0", annotation_task="ball", source_annotations_sha256=sha256_file(OUTPUT / "annotations.coco.json"),
        author="automatic_detector_not_visual_review", human_approved=False,
        method="Existing 2x2 tiled model proposals; review required before any training.", drafts=drafts,
    ))
    _write_json_atomic(OUTPUT / "selection-audit.json", dict(
        training_admitted=False, human_reviewed=False, sampled_images=len(images),
        model_drafts=len(drafts), source_matches=TARGETS, min_temporal_spacing_seconds=3.0,
        existing_review_exclusion_seconds=1.0, input_registry_sha256=sha256_file(REGISTRY),
        caveat="Derived clips lacking parent timestamps may not be fully de-duplicated; do not train without review and split audit.",
        images=provenance,
    ))
    progress = BallAnnotationReviewStore(OUTPUT).session_payload()["progress"]
    if progress["reviewed"] != 0 or len(images) != 200:
        raise AssertionError("New review batch must be 200 images and entirely unreviewed")
    print(json.dumps({"batch": str(OUTPUT), "images": len(images), "model_drafts": len(drafts), "reviewed": 0}, indent=2))


if __name__ == "__main__":
    build()
