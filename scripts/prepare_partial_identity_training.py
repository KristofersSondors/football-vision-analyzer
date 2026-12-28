"""Freeze approved partial positives separately from spare-ball identity labels."""
import copy
import json
import shutil
from pathlib import Path

from football_vision.training.integrity import (
    _verify_review_export,
    sha256_file,
    verify_frozen_dataset,
)
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/annotations/partial-spare-visual-review-16-v1"
ROUND = ROOT / "data/annotations/partial-identity-approved-v1"
SUBSET = ROUND / "partial-positives"
DATASET = ROOT / "data/processed/football-ball-partial-identity-approved-v1"
CONFIG = ROOT / "configs/training/rfdetr-small-partial-identity-approved-v1.json"
BASE = ROOT / "configs/training/rfdetr-small-post-infactory-focused-v1.json"


def main():
    if any(p.exists() for p in (ROUND, DATASET, CONFIG)):
        raise FileExistsError("Never overwrite frozen experiment")
    store = BallAnnotationReviewStore(SOURCE)
    if store.progress()["reviewed"] != 16 or not store.progress()["can_finalize"]:
        raise ValueError("All 16 decisions must be saved first")
    labels = SOURCE / "annotations.reviewed.coco.json"
    store.finalize(labels)
    _verify_review_export(labels)
    data = json.loads(labels.read_text())
    partial = [im for im in data["images"] if im["ball_visibility"] == "visible_partial"
               and not im.get("spare_balls") and im.get("review_purpose") == "partial_contact_candidate"]
    if len(partial) != 9 or any(im["duplicate_source_frame_in_training"] for im in partial):
        raise ValueError("Partial selection changed; audit before training")
    ids = {im["id"] for im in partial}
    source_sha = partial[0]["source_sha256"]
    if any(im["source_sha256"] != source_sha for im in partial):
        raise ValueError("Unexpected mixed-source partial subset")
    (SUBSET / "images").mkdir(parents=True)
    audit = ROUND / "selection-audit.json"
    _write_json_atomic(audit, {"selected_image_ids":sorted(ids), "human_reviewed":True,
                               "review_state_sha256":sha256_file(SOURCE / "review-state.json"),
                               "spare_frames_not_detector_training":7})
    subset = copy.deepcopy(data)
    subset["images"] = partial
    subset["annotations"] = [a for a in data["annotations"] if a["image_id"] in ids]
    subset["spare_ball_annotations"] = []
    subset["info"].update(
        source_sha256=source_sha, parent_source_sha256=source_sha,
        source_match_id=partial[0]["source_match_id"],
        annotation_kind="reviewed_partial_positive_subset", generic_detector_training_allowed=True,
        intended_split="train", experiment_candidate_admitted=True,
        review_subset={"labels_path":str(labels.resolve()),"labels_sha256":sha256_file(labels),
                       "state_sha256":sha256_file(SOURCE / "review-state.json"),
                       "audit_path":str(audit.resolve()),"audit_sha256":sha256_file(audit),
                       "selected_image_ids":sorted(ids)},
    )
    for im in partial:
        shutil.copy2(SOURCE / "images" / im["file_name"], SUBSET / "images" / im["file_name"])
    subset_labels = SUBSET / "annotations.reviewed.coco.json"
    _write_json_atomic(subset_labels, subset)
    _verify_review_export(subset_labels)
    identity_ids = {im["id"] for im in data["images"] if im.get("spare_balls")}
    _write_json_atomic(ROUND / "identity-pool.json", {
        "labels_path":str(labels),"labels_sha256":sha256_file(labels),
        "image_ids":sorted(identity_ids),"spare_boxes":len(data["spare_ball_annotations"]),
        "human_reviewed":True,"generic_detector_training_admitted":False,
        "note":"Keep spare-role labels for active identity work. Do not duplicate old images or export visible spares as detector negatives.",
    })
    config = json.loads(BASE.read_text())
    registry = json.loads((ROOT / config["split_registry"]).read_text())
    held_out = copy.deepcopy({s:registry["splits"][s] for s in ("valid","test")})
    base_manifest = json.loads((ROOT / config["dataset_dir"] / "dataset-manifest.json").read_text())
    hashes = {item["sha256"] for split in base_manifest["splits"].values() for item in split["files"]}
    if any(sha256_file(SUBSET/"images"/im["file_name"]) in hashes for im in partial):
        raise ValueError("Duplicate image bytes in frozen train or validation")
    if any(source_sha in json.dumps(registry["splits"][s]) for s in ("valid","test")):
        raise ValueError("Held-out source contamination")
    registry["splits"]["train"]["batches"].append({
        "batch_dir":SUBSET.relative_to(ROOT).as_posix(),"source_sha256":source_sha,
        "parent_source_sha256":source_sha,"source_match_id":partial[0]["source_match_id"],
        "images":9,"review_status":"reviewed","reviewed_annotations":9,"reviewed_negatives":0,
    })
    if held_out != {s:registry["splits"][s] for s in ("valid","test")}:
        raise ValueError("Validation/test split changed")
    registry_path = ROUND / "training-splits.json"
    _write_json_atomic(registry_path, registry)
    manifest = materialize_reviewed_ball_dataset(registry_path,DATASET,project_root=ROOT,splits=("train","valid"))
    verification = verify_frozen_dataset(DATASET,registry_path=registry_path,project_root=ROOT,task="ball")
    if manifest["splits"]["valid"]["output_annotations_sha256"] != base_manifest["splits"]["valid"]["output_annotations_sha256"]:
        raise ValueError("Validation labels changed")
    checkpoint = ROOT / "models/checkpoints/dashboard-20261021-213143-5a6983/checkpoint_best_total.pth"
    config.update(dataset_dir=DATASET.relative_to(ROOT).as_posix(),
                  split_registry=registry_path.relative_to(ROOT).as_posix(),
                  output_dir="models/checkpoints/rfdetr-small-partial-identity-approved-v1",
                  initial_checkpoint=checkpoint.relative_to(ROOT).as_posix(),
                  initial_checkpoint_sha256=sha256_file(checkpoint),epochs=1,run_test=False)
    config["experiment"]={
        "name":"partial-identity-approved-v1",
        "hypothesis":"Nine human-reviewed partial-contact positives improve detection without sacrificing fixed validation performance.",
        "data_policy":"Existing 2417 training images plus 9 approved partial frames. Seven multi-ball images retained separately for identity only. Research-only data restrictions unchanged.",
        "evaluation_policy":"Keep Chelsea validation unchanged and Watford test locked; compare fixed thresholds against the exact starting checkpoint. No automatic promotion. Nine extra images may have little measurable effect.",
        "budget":"One conservative local-GPU epoch, full dataset, no cloud charges or uploads.",
        "noncommercial_research_only":True,
    }
    _write_json_atomic(CONFIG,config)
    report={"status":"ready_not_started","new_partial_positives":9,"identity_only_frames":7,
            "training_images":manifest["splits"]["train"]["images"],
            "validation_images":manifest["splits"]["valid"]["images"],
            "test_materialized":False,"production_changed":False,"verification":verification}
    _write_json_atomic(ROUND / "preparation-report.json",report)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
