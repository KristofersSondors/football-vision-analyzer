"""Freeze corrected full frames and approved crop views for three matched local trials."""
import copy
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

from football_vision.training.balanced_sampling import DEFAULT_MASSES, build_parent_plan
from football_vision.training.crop_review_overlay import apply_crop_reviews
from football_vision.training.integrity import (
    _verify_review_export,
    sha256_file,
    verify_frozen_dataset,
)
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"data/processed/football-ball-partial-identity-approved-v1"
REVIEW=ROOT/"data/annotations/balanced-hard-ball-crops-review-100-v1"
ROUND=ROOT/"data/annotations/balanced-hard-100-approved-v1"
FULL=ROOT/"data/processed/football-ball-balanced-100-full-v1"
CROPS=ROOT/"data/processed/football-ball-balanced-100-crops-v1"
PLAN=ROOT/"configs/training-plans/balanced-crop-ab-100-v1.json"


def link(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    try:
        os.link(source,target)
    except OSError:
        shutil.copy2(source,target)


def sampling_records(folder, manifest, uniform=False):
    data=json.loads((folder/"train/_annotations.coco.json").read_text())
    files={f["file_name"]:f["sha256"] for f in manifest["splits"]["train"]["files"]}
    batches=manifest["splits"]["train"]["source_batches"]
    records=[]
    for image in data["images"]:
        batch=next(b for b in batches if image["file_name"].startswith(b["output_prefix"]+"-"))
        is_new_crop="balanced-hard-100-approved-v1/crop-views/" in batch["source_batch_dir"]
        parent=(image["parent_image_sha256"] if is_new_crop else image.get("sampling_parent_key",files[image["file_name"]]))
        visibility=image["ball_visibility"]
        group=("partial" if visibility=="visible_partial" else "blurred" if visibility=="visible_blurred"
               else "background" if visibility in {"occluded","out_of_frame"} else "easy")
        records.append({"image_id":image["id"],"parent_key":parent,
                        "group":"all" if uniform else group,
                        "source":"all" if uniform else batch["source_match_id"]})
    return records


def main():
    if any(p.exists() for p in (ROUND,FULL,CROPS)):
        raise FileExistsError("Never overwrite a frozen matched experiment")
    store=BallAnnotationReviewStore(REVIEW)
    if store.progress()["reviewed"] != 100 or not store.progress()["can_finalize"]:
        raise ValueError("All 100 review items must be individually saved")
    labels=REVIEW/"annotations.reviewed.coco.json"
    store.finalize(labels)
    _verify_review_export(labels)
    review=json.loads(labels.read_text())
    if len(review["annotations"])!=100 or review.get("spare_ball_annotations"):
        raise ValueError("Non-positive/spare cases need explicit quarantine before this experiment")
    registry=json.loads((ROOT/"data/annotations/partial-identity-approved-v1/training-splits.json").read_text())
    manifest=json.loads((BASE/"dataset-manifest.json").read_text())
    parent_data=json.loads((BASE/"train/_annotations.coco.json").read_text())
    parent_images={im["id"]:im for im in parent_data["images"]}
    source_batches=manifest["splits"]["train"]["source_batches"]
    mapping_by_batch=defaultdict(list)
    metadata={}
    ROUND.mkdir()
    audit=ROUND/"selection-audit.json"
    _write_json_atomic(audit,{"selected_image_ids":[im["id"] for im in review["images"]],
                              "review_state_sha256":sha256_file(REVIEW/"review-state.json"),
                              "human_reviewed":True,"held_out_used":False})
    source_cache={}
    for image in review["images"]:
        frozen=parent_images[image["parent_image_id"]]
        if sha256_file(BASE/"train"/frozen["file_name"])!=image["parent_image_sha256"]:
            raise ValueError("Frozen parent pixels changed")
        batch=next(b for b in source_batches if frozen["file_name"].startswith(b["output_prefix"]+"-"))
        key=batch["source_batch_dir"]
        source_path=ROOT/key/"annotations.reviewed.coco.json"
        original=source_cache.setdefault(key,json.loads(source_path.read_text()))
        filename=frozen["file_name"][len(batch["output_prefix"])+1:]
        original_image=next(im for im in original["images"] if im["file_name"]==filename)
        mapping_by_batch[key].append({"parent_image_id":original_image["id"],"review_image_id":image["id"]})
        metadata[(image["source_sha256"],image["parent_source_sha256"],image["source_match_id"])]=True
    corrected=copy.deepcopy(registry)
    for index,record in enumerate(corrected["splits"]["train"]["batches"]):
        key=record["batch_dir"]
        if key not in mapping_by_batch:
            continue
        parent_path=ROOT/key/"annotations.reviewed.coco.json"
        original=source_cache[key]
        target=ROUND/"full-overlays"/f"batch-{index:02d}"
        overlay=apply_crop_reviews(original,review,mapping_by_batch[key])
        overlay["info"]["human_crop_overlay"]={
            "parent_labels":str(parent_path),"parent_labels_sha256":sha256_file(parent_path),
            "review_labels":str(labels),"review_labels_sha256":sha256_file(labels),
            "review_state_sha256":sha256_file(REVIEW/"review-state.json"),"mapping":mapping_by_batch[key],
        }
        for image in original["images"]:
            link(parent_path.parent/"images"/image["file_name"],target/"images"/image["file_name"])
        if record.get("provenance_file"):
            shutil.copy2(parent_path.parent/record["provenance_file"],target/record["provenance_file"])
        _write_json_atomic(target/"annotations.reviewed.coco.json",overlay)
        _verify_review_export(target/"annotations.reviewed.coco.json")
        record["batch_dir"]=target.relative_to(ROOT).as_posix()
    full_registry=ROUND/"full-training-splits.json"
    _write_json_atomic(full_registry,corrected)
    crop_registry=copy.deepcopy(corrected)
    for index,(source,parent,match) in enumerate(metadata):
        selected=[im for im in review["images"] if (im["source_sha256"],im["parent_source_sha256"],im["source_match_id"])==(source,parent,match)]
        ids={im["id"] for im in selected}
        target=ROUND/"crop-views"/f"source-{index:02d}"
        subset=copy.deepcopy(review)
        subset["images"]=selected
        subset["annotations"]=[a for a in review["annotations"] if a["image_id"] in ids]
        subset["info"].update(source_sha256=source,parent_source_sha256=parent,source_match_id=match,
            review_subset={"labels_path":str(labels),"labels_sha256":sha256_file(labels),
                "state_sha256":sha256_file(REVIEW/"review-state.json"),"audit_path":str(audit),
                "audit_sha256":sha256_file(audit),"selected_image_ids":sorted(ids)})
        for image in selected:
            link(REVIEW/"images"/image["file_name"],target/"images"/image["file_name"])
        _write_json_atomic(target/"annotations.reviewed.coco.json",subset)
        _verify_review_export(target/"annotations.reviewed.coco.json")
        crop_registry["splits"]["train"]["batches"].append({
            "batch_dir":target.relative_to(ROOT).as_posix(),"source_sha256":source,
            "parent_source_sha256":parent,"source_match_id":match,"images":len(selected),
            "review_status":"reviewed","reviewed_annotations":len(selected),"reviewed_negatives":0})
    crop_registry_path=ROUND/"crop-training-splits.json"
    _write_json_atomic(crop_registry_path,crop_registry)
    manifests={}
    for name,reg,folder in (("full",full_registry,FULL),("crop",crop_registry_path,CROPS)):
        print(f"Materializing {name}",flush=True)
        frozen=materialize_reviewed_ball_dataset(reg,folder,project_root=ROOT,splits=("train","valid"))
        if frozen["splits"]["valid"]["output_annotations_sha256"]!=manifest["splits"]["valid"]["output_annotations_sha256"]:
            raise ValueError("Validation labels changed")
        print(f"Verifying {name}",flush=True)
        manifests[name]=frozen
        _write_json_atomic(ROUND/f"{name}-verification.json",verify_frozen_dataset(folder,registry_path=reg,project_root=ROOT,task="ball"))
    balanced_a=build_parent_plan(sampling_records(FULL,manifests["full"]))
    balanced_b=build_parent_plan(sampling_records(CROPS,manifests["crop"]))
    if [(p["key"],p["weight"]) for p in balanced_a] != [(p["key"],p["weight"]) for p in balanced_b]:
        raise ValueError("Crop views changed the parent sampling distribution")
    plan=json.loads(PLAN.read_text())
    configs=[]
    for arm in ("uniform_full","balanced_full","balanced_crop"):
        folder= CROPS if arm=="balanced_crop" else FULL
        reg= crop_registry_path if arm=="balanced_crop" else full_registry
        records=sampling_records(folder,manifests["crop" if arm=="balanced_crop" else "full"],uniform=arm=="uniform_full")
        sample_path=ROUND/f"sampling-{arm}.json"
        _write_json_atomic(sample_path,{"annotations_sha256":sha256_file(folder/"train/_annotations.coco.json"),
            "records":records,"group_masses":{"all":1} if arm=="uniform_full" else DEFAULT_MASSES})
        config=json.loads((ROOT/"configs/training/rfdetr-small-partial-identity-approved-v1.json").read_text())
        name=f"balanced-100-{arm.replace('_','-')}-v1"
        config.update(dataset_dir=folder.relative_to(ROOT).as_posix(),split_registry=reg.relative_to(ROOT).as_posix(),
            output_dir=f"models/checkpoints/rfdetr-small-{name}",
            initial_checkpoint=plan["initial_checkpoint"],initial_checkpoint_sha256=plan["initial_checkpoint_sha256"],
            epochs=1,balanced_sampling={"plan_path":sample_path.relative_to(ROOT).as_posix(),
                "plan_sha256":sha256_file(sample_path),"samples_per_epoch":2432})
        config["experiment"]={"name":name,"arm":arm,"noncommercial_research_only":True,
            "hypothesis":"Separate the effect of corrected labels, balanced parent sampling, and native crop views.",
            "data_policy":"100 human-reviewed crop decisions projected identically to parent labels; no held-out data or new independent-match claim.",
            "evaluation_policy":"Same 140 validation frames, fixed 0.50/0.74, 896 pixels, IoU 0.50; no automatic deployment.",
            "budget":"One local GPU epoch per arm, 2432 parent/view draws and 304 optimizer steps; no cloud charges."}
        path=ROOT/f"configs/training/rfdetr-small-{name}.json"
        if path.exists():
            raise FileExistsError(path)
        _write_json_atomic(path,config)
        configs.append({"arm":arm,"config_id":path.stem,"config_sha256":sha256_file(path)})
    _write_json_atomic(ROUND/"preparation-report.json",{"status":"ready_not_started","reviewed_crops":100,
        "review_labels_sha256":sha256_file(labels),"review_state_sha256":sha256_file(REVIEW/"review-state.json"),
        "full_images":manifests["full"]["splits"]["train"]["images"],
        "crop_view_images":manifests["crop"]["splits"]["train"]["images"],"validation_images":140,
        "identical_balanced_parent_weights":True,"configs":configs,"production_changed":False})
    print("Three matched arms ready",flush=True)


if __name__=="__main__":
    main()
