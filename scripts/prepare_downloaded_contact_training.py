"""Admit only explicit assistant geometry-checked new frames into a NEW dataset.

The user authorized use of visually confirmed labels. They are explicitly NOT
human-reviewed. Thirteen uncertain boxes are excluded, never silently approved.
"""

import copy
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from stage_downloaded_partial_selections import OUT as REVIEW

from football_vision.training.balanced_sampling import build_parent_plan
from football_vision.training.dashboard import read_json
from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import sha256_file, verify_frozen_dataset
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/annotations/downloaded-contact-checked-69-20261027-v1"
DATA = ROOT / "data/processed/football-ball-downloaded-contact-69-20261027-v1"
TRIAL = ROOT / "outputs/training-experiments/downloaded-contact-69-20261027-v1"
CONFIG_ID = "rfdetr-small-downloaded-contact-69-2ep-v1"
CONFIG = ROOT / f"configs/training/{CONFIG_ID}.json"
PENDING = {75, 78, 90, 204, *range(106, 115)}
MASSES = {"partial": .26, "blurred": .13, "easy": .1625, "background": .0975,
    "new_feet": .12, "new_body": .05, "new_keeper": .08, "new_hands": .025, "new_clear": .075}


def event_group(event):
    if event in {13, 15, 16, 31, 33, 35}:
        return "new_feet"
    if event in {34, 36}:
        return "new_body"
    if event in {18, 19, 23, 32}:
        return "new_keeper"
    if event in {7, 10}:
        return "new_hands"
    return "new_clear"


def main():
    if any(p.exists() for p in (OUT, DATA, TRIAL, CONFIG)):
        raise FileExistsError("New reviewed data, immutable dataset and experiment must not overwrite anything")
    evidence = read_json(REVIEW / "selection-evidence.json")
    source = read_json(REVIEW / "annotations.coco.json")
    images = {im["id"]: im for im in source["images"]}
    drafts = read_json(REVIEW / "review-drafts.json")["drafts"]
    approved = [r for r in evidence["selections"] if r["id"] not in PENDING]
    assert len(approved) == 69
    base_registry = ROOT / "data/annotations/balanced-hard-100-approved-v1/crop-training-splits.json"
    registry = read_json(base_registry)
    heldout = copy.deepcopy({s: registry["splits"][s] for s in ("valid", "test")})
    old_plan_path = ROOT / "data/annotations/balanced-hard-100-approved-v1/sampling-balanced_crop.json"
    old_plan = read_json(old_plan_path)
    old_labels = ROOT / "data/processed/football-ball-balanced-100-crops-v1/train/_annotations.coco.json"
    assert sha256_file(old_labels) == old_plan["annotations_sha256"]
    base = read_json(old_labels)
    grouped = defaultdict(list)
    for row in approved:
        grouped[row["source_name"]].append(row)
    OUT.mkdir(parents=True)
    TRIAL.mkdir(parents=True)
    adjudications = []
    for name, rows in grouped.items():
        batch = OUT / name
        (batch / "images").mkdir(parents=True)
        exported_images, annotations = [], []
        first = images[rows[0]["review_image_id"]]
        for row in rows:
            image = copy.deepcopy(images[row["review_image_id"]])
            draft = copy.deepcopy(drafts[str(row["review_image_id"])])
            if row["id"] == 93:
                draft["visibility"] = "visible_clear"
            path = REVIEW / "images" / image["file_name"]
            assert sha256_file(path) == row["image_sha256"]
            shutil.copy2(path, batch / "images" / image["file_name"])
            image.update(id=len(exported_images) + 1, ball_visibility=draft["visibility"],
                review_status="reviewed", review_source="assistant_visual_review", reviewed_by="assistant",
                human_reviewed=False, training_admitted=True, play_state=draft["play_state"],
                ball_context=draft["ball_context"],
                sampling_parent_key=f"new-contact-{name}-event-{row['event_id']}",
                contact_sampling_group=event_group(row["event_id"]))
            if row["id"] == 93:
                image["ball_context"] = "feet_contact"
            exported_images.append(image)
            x, y, w, h = row["bbox"]
            annotations.append({"id": len(annotations) + 1, "image_id": image["id"], "category_id": 1,
                "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0, "review_source": "assistant_visual_review"})
            adjudications.append({"discovery_id": row["id"], "event_id": row["event_id"],
                "source": name, "bbox": row["bbox"], "visibility": image["ball_visibility"],
                "image_sha256": row["image_sha256"], "assistant_geometry_approved": True, "human_reviewed": False})
        labels = batch / "annotations.reviewed.coco.json"
        _write_json_atomic(labels, {"info": {"annotation_task": "ball", "annotation_status": "reviewed",
            "reviewer_type": "assistant", "human_reviewed": False, "user_authorized_assistant_admission": True,
            "source_video": first["source_video"], "source_sha256": first["source_sha256"],
            "parent_source_sha256": first["parent_source_sha256"], "source_match_id": first["source_match_id"],
            "review_tool": "explicit-native-temporal-and-geometry-inspection-20261027",
            "method": "Explicit per-image visual decisions and final clean/boxed geometry inspection, not model confidence admission.13 uncertain selections excluded.",
            "limitations": "New native frames of known training contact events; correlated views. Assistant geometry/visibility may still need human refinement. Not a new-match test."},
            "images": exported_images, "annotations": annotations, "categories": [{"id": 1, "name": "ball"}]})
        validate_coco_file(labels, task="ball", require_reviewed=True)
        registry["splits"]["train"]["batches"].append({"batch_dir": batch.relative_to(ROOT).as_posix(),
            "source_sha256": first["source_sha256"], "parent_source_sha256": first["parent_source_sha256"],
            "source_match_id": first["source_match_id"], "images": len(exported_images),
            "review_status": "reviewed", "reviewer_type": "assistant", "human_reviewed": False,
            "reviewed_annotations": len(annotations), "reviewed_negatives": 0})
    assert all(registry["splits"][s] == heldout[s] for s in heldout)
    registry_path = OUT / "training-splits.json"
    _write_json_atomic(registry_path, registry)
    materialize_reviewed_ball_dataset(registry_path, DATA, project_root=ROOT, splits=("train", "valid"))
    verification = verify_frozen_dataset(DATA, registry_path=registry_path, project_root=ROOT, task="ball")
    current = read_json(DATA / "train/_annotations.coco.json")
    assert current["images"][:len(base["images"])] == base["images"]
    assert current["annotations"][:len(base["annotations"])] == base["annotations"]
    assert sha256_file(DATA / "valid/_annotations.coco.json") == "55146daa7f2ab71431a83b2523d0f51976f4fb43ac3c313981662584ac266260"
    records = list(old_plan["records"])
    for image in current["images"][len(base["images"]):]:
        records.append({"image_id": image["id"], "parent_key": image["sampling_parent_key"],
            "group": image["contact_sampling_group"], "source": image["source_match_id"]})
    plan = {"annotations_sha256": sha256_file(DATA / "train/_annotations.coco.json"),
        "records": records, "group_masses": MASSES,
        "method": "65pct original parent/source balanced replay,35pct new context groups. New neighboring frames share an event parent and do not gain extra parent mass. Clear adjacent controls are not relabelled partial."}
    parents = build_parent_plan(records, MASSES)
    plan_path = OUT / "sampling-plan.json"
    _write_json_atomic(plan_path, plan)
    config = read_json(ROOT / "configs/training/rfdetr-small-native-context-epoch-aware-2ep-v2.json")
    checkpoint = ROOT / "outputs/training-experiments/contact-focus-20261026-v1/epoch-2.pth"
    config.update(dataset_dir=DATA.relative_to(ROOT).as_posix(), split_registry=registry_path.relative_to(ROOT).as_posix(),
        output_dir="models/checkpoints/downloded-contact-69-2ep-v1", initial_checkpoint=checkpoint.relative_to(ROOT).as_posix(),
        initial_checkpoint_sha256=sha256_file(checkpoint), lr=3e-6, lr_encoder=2e-7)
    config["balanced_sampling"] = {"plan_path": plan_path.relative_to(ROOT).as_posix(),
        "plan_sha256": sha256_file(plan_path), "samples_per_epoch": 1536}
    config["experiment"] = {"name": "downloaded-contact-69-2ep-v1", "noncommercial_research_only": True,
        "hypothesis": "Improve contact-model native observations with69 new visually checked video frames,32 partial balls from feet/body/keepers/hands. Retain65pct parent-balanced old replay including negatives.",
        "data_policy": "Assistant-reviewed, not human-reviewed.13 uncertain boxes excluded; new69 are neighboring frames of known training events, not69 independent moments. Exact original2526 views and valid140 preserved. Locked test untouched.118575 excluded from this new training run.",
        "evaluation_policy": "Fixed final epoch2 only. Same original506 search anchors and strict gates; previous530 output preserved. Compare against109TP/0FP/28FN and4/17 partials, then targeted foot/paint screens and a separate transfer diagnostic. No automatic default promotion.",
        "budget": "2 local GPU epochs x1536 draws =384 optimizer steps. No cloud charges."}
    _write_json_atomic(CONFIG, config)
    summary = {"status": "ready", "new_frames": len(adjudications),
        "visibility": dict(Counter(r["visibility"] for r in adjudications)),
        "source": dict(Counter(r["source"] for r in adjudications)), "pending_discovery_ids": sorted(PENDING),
        "adjudications": adjudications, "human_reviewed_new_data": False,
        "original_images_preserved": len(base["images"]), "total_train_images": len(current["images"]),
        "parent_counts": dict(Counter(p["group"] for p in parents)), "sampling_group_masses": MASSES,
        "dataset_verification": verification, "geometry_sheet_sha256": {p.name: sha256_file(p) for p in sorted((REVIEW / "geometry").glob("*.png"))},
        "selection_evidence_sha256": sha256_file(REVIEW / "selection-evidence.json"),
        "config_sha256": sha256_file(CONFIG), "validation_unchanged": True, "final_test_opened": False,
        "production_default_changed": False, "training_started": False}
    _write_json_atomic(OUT / "assistant-geometry-qc.json", summary)
    _write_json_atomic(TRIAL / "preparation.json", {k: v for k, v in summary.items() if k != "adjudications"})
    print({k: summary[k] for k in ("new_frames", "visibility", "source", "total_train_images", "parent_counts")}, flush=True)


if __name__ == "__main__":
    main()
