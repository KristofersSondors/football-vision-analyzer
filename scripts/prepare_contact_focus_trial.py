"""Focus already human-reviewed feet/body crops, without changing frozen labels."""
from collections import Counter
from pathlib import Path

from football_vision.training.balanced_sampling import build_parent_plan
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/training-experiments/contact-focus-20261026-v1"
DATA=ROOT/"data/processed/football-ball-balanced-100-crops-v1"
CONFIG=ROOT/"configs/training/rfdetr-small-contact-focus-3ep-v1.json"
MASSES={"feet":.25,"body":.15,"keeper":.05,"hands":.05,"ordinary":.35,"background":.15}


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    if CONFIG.exists():
        raise FileExistsError("Config already exists")
    old_plan_path=ROOT/"data/annotations/balanced-hard-100-approved-v1/sampling-balanced_crop.json"
    old=read_json(old_plan_path)
    labels=DATA/"train/_annotations.coco.json"
    if sha256_file(labels)!=old["annotations_sha256"]:
        raise ValueError("Approved dataset differs from original parent plan")
    data=read_json(labels)
    parents={}
    contexts={"feet_contact":"feet","body_overlap":"body","keeper_hands":"keeper","player_hands":"hands"}
    crops=[im for im in data["images"] if im.get("parent_image_sha256") and im.get("ball_context")]
    # The 100 approved crop views have their own lossless parent lineage.
    crops=[im for im in crops if im["id"]>2426]
    if len(crops)!=100:
        raise ValueError("Expected exactly the 100 saved human-reviewed crops")
    for im in crops:
        parent=im["parent_image_sha256"]
        group=contexts.get(im["ball_context"],"ordinary")
        if parent in parents:
            raise ValueError("Review repeats a parent unexpectedly")
        parents[parent]=group
    records=[]
    for row in old["records"]:
        group=parents.get(row["parent_key"],"background" if row["group"]=="background" else "ordinary")
        records.append({**row,"group":group,"source":"all-reviewed-training"})
    plan={"annotations_sha256":sha256_file(labels),"records":records,"group_masses":MASSES,
          "method":"Context-focused groups; source-uniform within group; parent then equal-probability original/crop view. No extra weight from having an extra crop view."}
    distribution=build_parent_plan(records,MASSES)
    _write_json_atomic(OUT/"sampling-plan.json",plan)
    config=read_json(ROOT/"configs/training/rfdetr-small-balanced-100-balanced-crop-v1.json")
    config.update(output_dir="models/checkpoints/rfdetr-small-contact-focus-3ep-v1",epochs=3,
        initial_checkpoint="models/checkpoints/dashboard-20261026-145306-e4762e/checkpoint_best_total.pth",
        initial_checkpoint_sha256="3455d71864a3319c1ef3636694877df6ac33008983a0505fd7d3e3422631a2c0",
        lr=.00001,lr_encoder=.0000002,early_stopping=False)
    config["balanced_sampling"]={"plan_path":(OUT/"sampling-plan.json").relative_to(ROOT).as_posix(),
        "plan_sha256":sha256_file(OUT/"sampling-plan.json"),"samples_per_epoch":1536}
    config["experiment"]={"name":"contact-focus-3ep-v1","noncommercial_research_only":True,
        "hypothesis":"Improve occluded-ball recognition with context-focused replay of 53 reviewed feet and 23 reviewed body-overlap parents. Raise decoder/head LR to 1e-5 while keeping encoder LR 2e-7 and the precision checkpoint as the starting point.",
        "data_policy":"Only immutable 2526-image approved crop dataset. No new assistant drafts, validation pixels, or test examples admitted. Correlated crop views are not independent data.",
        "evaluation_policy":"Score all three epoch snapshots at fixed .50/.74 full-frame896 NMS.30 IoU.50, not just the checkpoint selected by overall mAP. Require partial TP > 1, Chelsea TP >= 112/FP=0 and external TP >=116/FP<=7 at .50. No automatic promotion; reused development sources.",
        "budget":"3 local epochs x1536 samples =576 optimizer steps; no cloud training."}
    _write_json_atomic(CONFIG,config)
    _write_json_atomic(OUT/"preparation.json",{"status":"ready","config":str(CONFIG),
        "config_sha256":sha256_file(CONFIG),"approved_context_counts":dict(Counter(parents.values())),
        "sampling_parent_counts":dict(Counter(p["group"] for p in distribution)),
        "group_masses":MASSES,"initial_checkpoint_sha256":config["initial_checkpoint_sha256"],
        "validation_changed":False,"test_opened":False,"default_changed":False})
    print("Prepared contact-focused training with frozen reviewed labels",flush=True)


if __name__=="__main__":
    main()
