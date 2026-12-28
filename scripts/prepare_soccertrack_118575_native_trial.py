"""Freeze the visually checked crop batch and a bounded local follow-up trial."""
import json
from collections import Counter
from pathlib import Path

from football_vision.training.balanced_sampling import build_parent_plan
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
ROUND=ROOT/"data/annotations/soccertrack-118575-assistant-native-v1"
DATASET=ROOT/"data/processed/football-ball-soccertrack-118575-native-v1"
BASE=ROOT/"data/processed/football-ball-balanced-100-full-v1"
CONFIG=ROOT/"configs/training/rfdetr-small-soccertrack-118575-native-2ep-v1.json"


def main():
    qc=ROUND/"geometry-qc.json"
    plan=ROUND/"sampling-replay-85-native-15.json"
    if qc.exists() or CONFIG.exists() or plan.exists():
        raise FileExistsError("Never overwrite approved provenance or experiment config")
    evidence_path=ROUND/"assistant-review-evidence.json"
    evidence=json.loads(evidence_path.read_text())
    # All eight exported contact sheets were inspected at native-readable size
    # after the 51 original/neighbor proposal frames and temporal contexts.
    sheets=[ROUND/f"final-check-{i:02d}.png" for i in range(1,9)]
    labels={str(ROUND/f"half-{h}/annotations.reviewed.coco.json"):
            sha256_file(ROUND/f"half-{h}/annotations.reviewed.coco.json") for h in (1,2)}
    for item in evidence["examples"]:
        file=ROUND/f"half-{item['half']}/images"/item["file_name"]
        if sha256_file(file)!=item["image_sha256"]:
            raise ValueError("Inspected crop pixels changed")
    base=json.loads((BASE/"train/_annotations.coco.json").read_text())
    data=json.loads((DATASET/"train/_annotations.coco.json").read_text())
    old_plan=json.loads((ROOT/"data/annotations/balanced-hard-100-approved-v1/sampling-uniform_full.json").read_text())
    by_id={im["id"]:im for im in data["images"]}
    old_by_id={im["id"]:im for im in base["images"]}
    records=[]
    for record in old_plan["records"]:
        iid=record["image_id"]
        if by_id[iid]!=old_by_id[iid]:
            raise ValueError("Base training records changed")
        records.append({**record,"group":"replay","source":"replay"})
    new=data["images"][len(base["images"]):]
    if len(new)!=91 or len(evidence["examples"])!=91:
        raise ValueError("Unexpected new image count")
    for im in new:
        if im.get("human_reviewed") is not False or im.get("review_source")!="assistant_visual_review":
            raise ValueError("Assistant provenance incorrectly declared")
        records.append({"image_id":im["id"],"parent_key":im["sampling_parent_key"],
                        "group":"native","source":"soccertrack-v2-118575"})
    spec={"annotations_sha256":sha256_file(DATASET/"train/_annotations.coco.json"),
          "records":records,"group_masses":{"replay":.85,"native":.15}}
    parents=build_parent_plan(records,spec["group_masses"])
    masses={g:sum(p["weight"] for p in parents if p["group"]==g) for g in spec["group_masses"]}
    if abs(masses["native"]-.15)>1e-9:
        raise ValueError("New views accidentally changed sampling mass")
    _write_json_atomic(plan,spec)
    _write_json_atomic(qc,{"status":"approved_for_bounded_research_training","reviewer_type":"assistant",
        "human_reviewed":False,"user_authorized_assistant_admission":True,"label_sha256":labels,
        "evidence_sha256":sha256_file(evidence_path),"visual_sheets":{str(p):sha256_file(p) for p in sheets},
        "positive_source_frames":44,"positive_event_groups":16,"boot_negative_crops":3,
        "new_crop_views":91,"independent_new_images":False,
        "notes":"Every admitted identity and crop context checked. Wrong boots, spare balls, keeper arc and flag rejected; no confidence-only admission. Negatives refer only to ball-free crops, not complete match frames."})
    config=json.loads((ROOT/"configs/training/rfdetr-small-reviewed-duration-3ep-v1.json").read_text())
    config.update(dataset_dir=DATASET.relative_to(ROOT).as_posix(),
                  split_registry=(ROUND/"training-splits.json").relative_to(ROOT).as_posix(),
                  output_dir="models/checkpoints/rfdetr-small-soccertrack-118575-native-2ep-v1",epochs=2)
    config["balanced_sampling"]={"plan_path":plan.relative_to(ROOT).as_posix(),"plan_sha256":sha256_file(plan),
                                 "samples_per_epoch":1536}
    config["experiment"]={"name":"soccertrack-118575-native-2ep-v1","noncommercial_research_only":True,
        "hypothesis":"Bounded transfer trial with one genuinely new match: 44 visually checked positive frames in 16 temporal groups, two native detail views per frame and 3 boot negatives. Keep 85 percent old parent replay; extra correlated views have no extra parent mass.",
        "data_policy":"Assistant visually checked, explicitly not human-reviewed, user-authorized admission. Validation140 and external243 unchanged; locked test untouched. Research restrictions of older data still apply.",
        "evaluation_policy":"Same fixed confidence .50/.74, full-frame896, NMS.30, IoU.50 as incumbent. No automatic production promotion.",
        "budget":"2 local epochs of 1536 samples = 384 optimizer steps. No cloud charges.",
        "qc_path":qc.relative_to(ROOT).as_posix(),"qc_sha256":sha256_file(qc)}
    _write_json_atomic(CONFIG,config)
    _write_json_atomic(ROUND/"trial-readiness.json",{"status":"ready","geometry_checked":True,
        "config":str(CONFIG),"config_sha256":sha256_file(CONFIG),"group_masses":masses,
        "parent_counts":dict(Counter(p["group"] for p in parents)),"train_images":len(data["images"]),
        "old_images_unchanged":len(base["images"]),"new_views":len(new),"locked_test_opened":False,
        "current_training_modified":False,"production_changed":False})
    print("Native trial ready: 2517 images, 85% old parent replay / 15% new event groups",flush=True)


if __name__=="__main__":
    main()
