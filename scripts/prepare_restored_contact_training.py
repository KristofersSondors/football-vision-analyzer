"""Freeze the user's100 saved confirmations in a new train-only dataset."""

import copy
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from football_vision.training.balanced_sampling import build_parent_plan
from football_vision.training.dashboard import read_json
from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import sha256_file, verify_frozen_dataset
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _review_matches_machine_draft, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "data/annotations/restored-games-contact-100-20261027-v2"
OUT = ROOT / "data/annotations/restored-contact-approved-100-20261027-v1"
DATA = ROOT / "data/processed/football-ball-restored-contact-100-20261027-v1"
TRIAL = ROOT / "outputs/training-experiments/restored-contact-100-20261027-v1"
CONFIG_ID = "rfdetr-small-restored-contact-100-2ep-v1"
BASE = ROOT / "data/processed/football-ball-downloaded-contact-69-20261027-v1"
BASE_REGISTRY = ROOT / "data/annotations/downloaded-contact-checked-69-20261027-v1/training-splits.json"
BASE_PLAN = ROOT / "data/annotations/downloaded-contact-checked-69-20261027-v1/sampling-plan.json"
INITIAL = ROOT / "outputs/training-experiments/downloaded-contact-69-20261027-v1/final-epoch-2.pth"
INITIAL_SHA = "d4461233b2675a8bbcaad48a7d1fbe2880dcb25ff8bc30e2745fece4d58ca02e"
NEW_MASSES = {"restored_feet": .10, "restored_body": .10, "restored_keeper": .07,
              "restored_blurred_control": .03, "restored_confuser": .10}


def group_for(image):
    if image.get("detector_background_crop"):
        return "restored_confuser"
    event = image["event_id"]
    if event in {1, 13}:
        return "restored_keeper"
    if event in {8, 10, 15, 17}:
        return "restored_body"
    if event == 16:
        return "restored_blurred_control"
    return "restored_feet"


def main():
    config_path = ROOT / f"configs/training/{CONFIG_ID}.json"
    if any(p.exists() for p in (OUT, DATA, TRIAL, config_path)):
        raise FileExistsError("Refusing to overwrite training data or experiments")
    source_path = REVIEW / "annotations.reviewed.coco.json"
    source = read_json(source_path)
    state = read_json(REVIEW / "review-state.json")
    drafts = read_json(REVIEW / "review-drafts.json")["drafts"]
    manifest = read_json(REVIEW / "reviewed-batch-manifest.json")
    validate_coco_file(source_path, task="ball", require_reviewed=True)
    if len(state["reviews"]) != 100 or len(source["images"]) != 100 or manifest["images"] != 100:
        raise ValueError("All100 saved/exported reviews are required")
    if state["source_annotations_sha256"] != sha256_file(REVIEW / "annotations.coco.json"):
        raise ValueError("Saved review belongs to another source")
    unchanged = sum(_review_matches_machine_draft(r, drafts[k]) for k, r in state["reviews"].items())
    protected = {str(p): sha256_file(p) for p in (source_path, REVIEW / "review-state.json",
        REVIEW / "review-drafts.json", REVIEW / "reviewed-batch-manifest.json", BASE_REGISTRY, BASE_PLAN,
        BASE / "train/_annotations.coco.json", BASE / "valid/_annotations.coco.json", INITIAL)}
    if sha256_file(INITIAL) != INITIAL_SHA:
        raise ValueError("Initial checkpoint changed")
    base = read_json(BASE / "train/_annotations.coco.json")
    old_plan = read_json(BASE_PLAN)
    if sha256_file(BASE / "train/_annotations.coco.json") != old_plan["annotations_sha256"]:
        raise ValueError("Base sampling/labels disagree")
    registry = copy.deepcopy(read_json(BASE_REGISTRY))
    heldout = copy.deepcopy({s: registry["splits"][s] for s in ("valid", "test")})
    annotations = defaultdict(list)
    for annotation in source["annotations"]:
        annotations[annotation["image_id"]].append(annotation)
    grouped = defaultdict(list)
    for im in source["images"]:
        if im.get("review_status") != "reviewed":
            raise ValueError("Unreviewed export image")
        if im.get("spare_balls"):
            raise ValueError("Spare labels require explicit detector handling before materializing")
        if im.get("detector_background_crop") and (annotations[im["id"]] or im["ball_visibility"] != "out_of_frame"):
            raise ValueError("A confuser crop contains a ball label; inspect before admission")
        grouped[(im["source_match_id"], im["source_sha256"])].append(im)
    OUT.mkdir(parents=True)
    TRIAL.mkdir(parents=True)
    for (match, digest), images in grouped.items():
        if digest in str(heldout) or match in str(heldout):
            raise ValueError("Training source overlaps held-out match")
        folder = OUT / ("mettarfs" if "mettarfs" in match else "amateur")
        (folder / "images").mkdir(parents=True)
        new_images, new_annotations = [], []
        for im in images:
            iid = len(new_images) + 1
            item = copy.deepcopy(im)
            item.update(id=iid, training_admitted=True, user_confirmed=True,
                original_review_image_id=im["id"], contact_sampling_group=group_for(im))
            # The inherited human_reviewed=False is intentionally retained.
            # Accepted drafts are saved confirmations, not independently redrawn labels.
            if im.get("detector_background_crop"):
                item["sampling_parent_key"] = f"restored-confuser-{digest[:12]}-frame-{im['source_frame_index']}"
            path = REVIEW / "images" / im["file_name"]
            shutil.copy2(path, folder / "images" / im["file_name"])
            if sha256_file(path) != sha256_file(folder / "images" / im["file_name"]):
                raise ValueError("Image copy changed pixels")
            new_images.append(item)
            for annotation in annotations[im["id"]]:
                new_annotations.append(dict(annotation, id=len(new_annotations) + 1, image_id=iid))
        labels = folder / "annotations.reviewed.coco.json"
        _write_json_atomic(labels, {"info": {"annotation_task": "ball", "annotation_status": "reviewed",
            "source_video": images[0]["source_video"], "source_sha256": digest,
            "parent_source_sha256": digest, "source_match_id": match,
            "review_tool": "football-vision-ball-review-v1", "reviewer_type": "user_confirmed_assistant_drafts",
            "original_reviewed_annotations_sha256": protected[str(source_path)],
            "original_review_state_sha256": protected[str(REVIEW / "review-state.json")],
            "limitations": "Saved user confirmations retain exact exported boxes/visibility/context and accepted-draft provenance. Neighbor views are not independent events; tight detector negatives do not label full-video visibility."},
            "images": new_images, "annotations": new_annotations,
            "categories": [{"id": 1, "name": "ball"}]})
        validate_coco_file(labels, task="ball", require_reviewed=True)
        registry["splits"]["train"]["batches"].append({"batch_dir": folder.relative_to(ROOT).as_posix(),
            "source_sha256": digest, "parent_source_sha256": digest, "source_match_id": match,
            "images": len(new_images), "review_status": "reviewed", "reviewed_annotations": len(new_annotations),
            "reviewed_negatives": len(new_images) - len(new_annotations)})
    if {s: registry["splits"][s] for s in heldout} != heldout:
        raise ValueError("Held-out registry changed")
    registry_path = OUT / "training-splits.json"
    _write_json_atomic(registry_path, registry)
    materialize_reviewed_ball_dataset(registry_path, DATA, project_root=ROOT, splits=("train", "valid"))
    verification = verify_frozen_dataset(DATA, registry_path=registry_path, project_root=ROOT, task="ball")
    current = read_json(DATA / "train/_annotations.coco.json")
    if current["images"][:len(base["images"])] != base["images"] or current["annotations"][:len(base["annotations"])] != base["annotations"]:
        raise ValueError("Existing train observations were altered")
    if sha256_file(DATA / "valid/_annotations.coco.json") != protected[str(BASE / "valid/_annotations.coco.json")]:
        raise ValueError("Validation changed")
    records = list(old_plan["records"])
    for im in current["images"][len(base["images"]):]:
        records.append({"image_id": im["id"], "parent_key": im["sampling_parent_key"],
            "group": im["contact_sampling_group"], "source": im["source_match_id"]})
    masses = {k: v * .6 for k, v in old_plan["group_masses"].items()} | NEW_MASSES
    parents = build_parent_plan(records, masses)
    plan_path = OUT / "sampling-plan.json"
    _write_json_atomic(plan_path, {"annotations_sha256": sha256_file(DATA / "train/_annotations.coco.json"),
        "records": records, "group_masses": masses,
        "method": "60pct previous parent/source-balanced replay;40pct restored contacts and confusers. All views of a contact event share parent mass. Full negative replay mass15.85pct including explicit new crop controls."})
    config = read_json(ROOT / "configs/training/rfdetr-small-downloaded-contact-69-2ep-v1.json")
    config.update(dataset_dir=DATA.relative_to(ROOT).as_posix(), split_registry=registry_path.relative_to(ROOT).as_posix(),
        output_dir="models/checkpoints/restored-contact-100-2ep-v1", initial_checkpoint=INITIAL.relative_to(ROOT).as_posix(),
        initial_checkpoint_sha256=INITIAL_SHA)
    config["balanced_sampling"] = {"plan_path": plan_path.relative_to(ROOT).as_posix(),
        "plan_sha256": sha256_file(plan_path), "samples_per_epoch": 1536}
    config["experiment"] = {"name": CONFIG_ID, "noncommercial_research_only": True,
        "hypothesis": "Improve partly hidden actual-ball observations with100 saved user confirmations and event-balanced foot/body/keeper contact sampling, preserving negative replay.",
        "data_policy": "2595 base images plus100 confirmed views.47 partial,35 clear,5blurred,3stationary,10tight confuser negatives.100 accepted drafts, not independent manual redraws;90 positive views share18events. Previous13 confirmations remain separate for a controlled addition. No held-out changes.",
        "evaluation_policy": "Fixed final epoch2, same original506-anchor windows and strict association gates, existing530records preserved. Compare109TP/0FP/28FN and4/17partials,21paint/leg+40foot screens, then other-match47-view diagnostic. No promotion on training-fit or development result alone.",
        "budget": "Two local GPU epochs,1536 draws each,384 optimizer steps. No cloud charges."}
    _write_json_atomic(config_path, config)
    if any(sha256_file(Path(path)) != digest for path, digest in protected.items()):
        raise ValueError("Protected input changed during preparation")
    summary = {"status": "ready", "protected_inputs": protected, "new_review_images": 100,
        "saved_reviews": len(state["reviews"]), "accepted_unchanged_drafts": unchanged,
        "adjusted_boxes_or_decisions": len(state["reviews"]) - unchanged,
        "new_visibility": dict(Counter(im["ball_visibility"] for im in source["images"])),
        "new_contexts": dict(Counter(im["ball_context"] for im in source["images"])),
        "positive_event_groups": 18, "independent_redrawn_labels_claimed": False,
        "old_training_images_preserved": len(base["images"]), "total_training_images": len(current["images"]),
        "sampling_group_masses": masses, "parent_counts": dict(Counter(p["group"] for p in parents)),
        "dataset_verification": verification, "validation_unchanged": True, "final_test_opened": False,
        "default_changed": False, "config_sha256": sha256_file(config_path),
        "prior_13_confirmations_unchanged_and_outside_this_addition": True}
    _write_json_atomic(TRIAL / "preparation.json", summary)
    print({k: summary[k] for k in ("new_review_images", "accepted_unchanged_drafts", "adjusted_boxes_or_decisions", "new_visibility", "total_training_images", "parent_counts")}, flush=True)


if __name__ == "__main__":
    main()
