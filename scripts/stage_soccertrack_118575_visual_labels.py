"""Stage explicitly assistant-checked native ball views; never approve by score.

User authorized assistant visual admission. These labels are not human reviewed.
The current GPU experiment's inputs are never modified by this preparation.
"""
import copy
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import sha256_file, verify_frozen_dataset
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
DISC = ROOT / "outputs/discovery/soccertrack-118575-native-neighbors-v1"
WIDE = ROOT / "outputs/discovery/soccertrack-118575-pitch-30-v1/discovery.json"
OUT = ROOT / "data/annotations/soccertrack-118575-assistant-native-v1"
DATASET = ROOT / "data/processed/football-ball-soccertrack-118575-native-v1"
BASE = ROOT / "data/annotations/balanced-hard-100-approved-v1/full-training-splits.json"
BASE_DATA = ROOT / "data/processed/football-ball-balanced-100-full-v1"

# Offset -> proposal number. Each included image and its context were visually
# inspected in this conversation. Missing proposals are NOT negative examples.
DECISIONS = {
    1: {-5:1, 0:1, 5:1}, 3: {0:1, 5:1}, 4: {-5:1, 0:1, 5:1},
    6: {-5:1, 0:1, 5:1}, 7: {-5:1, 0:1, 5:1}, 8: {-5:1, 0:1, 5:2},
    9: {-5:1, 0:1}, 10: {-5:1, 0:1, 5:1}, 13: {0:1, 5:2},
    14: {-5:1, 0:1, 5:1}, 15: {0:1, 5:1}, 17: {-5:1, 0:1, 5:1},
    22: {-5:1, 0:1, 5:1}, 27: {-5:1, 0:1, 5:1},
    28: {-5:1, 0:1, 5:1}, 30: {-5:1, 0:1, 5:1},
}
# The 320px contexts of these rejected boot proposals contain no visible ball.
NEGATIVES = {5:1, 20:1, 27:2}


def visibility(case, offset):
    if case == 30:
        return "visible_stationary"
    if case == 17 or (case == 15 and offset == 0) or (case == 10 and offset == -5):
        return "visible_blurred"
    if case == 6 and offset == -5:
        return "visible_partial"
    return "visible_clear"


def main():
    if OUT.exists() or DATASET.exists():
        raise FileExistsError("Never replace labels or an immutable dataset")
    registry = json.loads(BASE.read_text())
    heldout = copy.deepcopy({s:registry["splits"][s] for s in ("valid","test")})
    rows = json.loads((DISC/"discovery.json").read_text())["rows"]
    wide = {r["id"]:r for r in json.loads(WIDE.read_text())["cases"]}
    grouped = defaultdict(list)
    for row in rows:
        offset = row["frame_index"]-row["parent_case_frame"]
        if offset in DECISIONS.get(row["case_id"],{}):
            grouped[row["half"]].append(row)
    OUT.mkdir(parents=True)
    evidence = []
    for half in (1,2):
        target = OUT/f"half-{half}"
        (target/"images").mkdir(parents=True)
        images,annotations = [],[]
        source = grouped[half][0]["source_sha256"]
        for row in grouped[half]:
            case = row["case_id"]
            offset = row["frame_index"]-row["parent_case_frame"]
            pnum = DECISIONS[case][offset]
            chosen = next(p for p in row["proposals"] if p["number"] == pnum)
            native = DISC/"images"/row["file_name"]
            if sha256_file(native) != row["image_sha256"]:
                raise ValueError("Visually reviewed pixels changed")
            pixels = cv2.imread(str(native))
            x,y,w,h = chosen["bbox"]
            # Small upper-biased crops isolate airborne balls above the goal;
            # compact crops near the touchline exclude the known spare below it.
            sizes = (192,256) if case in (9,13) else (320,640)
            for size in sizes:
                if size == 640:
                    left,top = 0,0
                else:
                    fraction = .8 if case == 9 else .65 if case == 13 else .35+(row["frame_index"]%3)*.15
                    left = max(0,min(640-size,int(x+w/2-size*(.35+(case%3)*.15))))
                    top = max(0,min(640-size,int(y+h/2-size*fraction)))
                if not (left<=x and top<=y and x+w<=left+size and y+h<=top+size):
                    raise ValueError("Ball would be truncated by crop")
                crop = pixels[top:top+size,left:left+size]
                name=f"case-{case:03d}-frame-{row['frame_index']:06d}-native-{size}.png"
                cv2.imwrite(str(target/"images"/name),crop)
                iid=len(images)+1
                origin=[row["crop_xywh"][0]+left,row["crop_xywh"][1]+top,size,size]
                box=[x-left,y-top,w,h]
                image = {"id":iid,"file_name":name,"width":size,"height":size,
                         "source_frame_index":row["frame_index"],"source_timestamp_seconds":row["frame_index"]/25,
                         "source_crop_xywh":origin,"source_sha256":source,"parent_source_sha256":source,
                         "parent_source_frame_index":row["frame_index"],"source_match_id":"soccertrack-v2-118575",
                         "sampling_parent_key":f"118575-h{half}-event-{case}","event_id":f"118575-h{half}-event-{case}",
                         "ball_visibility":visibility(case,offset),"review_status":"reviewed",
                         "review_source":"assistant_visual_review","reviewed_by":"assistant","human_reviewed":False}
                images.append(image)
                annotations.append({"id":len(annotations)+1,"image_id":iid,"category_id":1,
                                    "bbox":box,"area":w*h,"iscrowd":0,"review_source":"assistant_visual_review"})
                evidence.append({"half":half,"image_id":iid,"file_name":name,"case_id":case,
                                 "source_frame_index":row["frame_index"],"source_crop_xywh":origin,
                                 "native_evidence_image":str(native),"native_evidence_sha256":row["image_sha256"],
                                 "accepted_proposal_number":pnum,"proposal_manually_accepted":True,
                                 "bbox":box,"image_sha256":sha256_file(target/"images"/name),
                                 "visibility":image["ball_visibility"],"independent_event":image["event_id"]})
        for case,pnum in NEGATIVES.items():
            row=wide[case]
            if row["half"] != half:
                continue
            pixels=cv2.imread(row["image_path"])
            p=next(p for p in row["proposals"] if p["number"]==pnum)
            x,y,w,h=p["bbox"]
            left=round(x+w/2-160)
            top=round(y+h/2-160)
            crop=pixels[top:top+320,left:left+320]
            if crop.shape[:2] != (320,320) or sha256_file(Path(row["image_path"])) != row["image_sha256"]:
                raise ValueError("Negative crop evidence invalid")
            name=f"boot-negative-case-{case:03d}.png"
            cv2.imwrite(str(target/"images"/name),crop)
            iid=len(images)+1
            images.append({"id":iid,"file_name":name,"width":320,"height":320,
                           "source_frame_index":row["frame_index"],"source_timestamp_seconds":row["seconds"],
                           "source_crop_xywh":[left,top,320,320],"source_sha256":source,"parent_source_sha256":source,
                           "source_match_id":"soccertrack-v2-118575","ball_visibility":"out_of_frame",
                           "sampling_parent_key":f"118575-h{half}-boot-{case}","event_id":f"118575-h{half}-boot-{case}",
                           "review_status":"reviewed","review_source":"assistant_visual_review",
                           "reviewed_by":"assistant","human_reviewed":False,"negative_reason":"boot_not_ball",
                           "visibility_scope":"native_crop_only_not_full_video_frame"})
            evidence.append({"half":half,"image_id":iid,"file_name":name,"case_id":case,
                             "negative_reason":"boot_not_ball","source_crop_xywh":[left,top,320,320],
                             "source_frame_index":row["frame_index"],"image_sha256":sha256_file(target/"images"/name),
                             "native_evidence_image":row["image_path"],"native_evidence_sha256":row["image_sha256"],
                             "independent_event":f"118575-h{half}-boot-{case}"})
        labels=target/"annotations.reviewed.coco.json"
        _write_json_atomic(labels,{"info":{"annotation_task":"ball","annotation_status":"reviewed",
            "reviewer_type":"assistant","human_reviewed":False,"user_authorized_assistant_admission":True,
            "review_tool":"assistant-native-visual-v1","source_video":grouped[half][0]["source_video"],
            "source_sha256":source,"parent_source_sha256":source,"source_match_id":"soccertrack-v2-118575",
            "license":"CC-BY-4.0","method":"Each accepted proposal and native context visually inspected; adjacent frames used for identity. Explicit selections, not confidence-based pseudo-label admission.",
            "limitations":"Correlated native views from 16 events in one new match; assistant labels may have boundary errors. Validation and locked test untouched."},
            "images":images,"annotations":annotations,"categories":[{"id":1,"name":"ball"}]})
        validate_coco_file(labels,task="ball",require_reviewed=True)
        registry["splits"]["train"]["batches"].append({"batch_dir":target.relative_to(ROOT).as_posix(),
            "source_sha256":source,"parent_source_sha256":source,"source_match_id":"soccertrack-v2-118575",
            "images":len(images),"review_status":"reviewed","reviewer_type":"assistant",
            "reviewed_annotations":len(annotations),"reviewed_negatives":len(images)-len(annotations)})
    if any(registry["splits"][s] != heldout[s] for s in heldout):
        raise ValueError("Held-out split metadata changed")
    _write_json_atomic(OUT/"assistant-review-evidence.json",{"reviewer_type":"assistant","human_reviewed":False,
        "visual_selection":DECISIONS,"negative_selection":NEGATIVES,"examples":evidence,
        "source_discovery_sha256":sha256_file(DISC/"discovery.json"),"test_opened":False,
        "excluded":"Missing proposals, uncertain identities, flags, pitch arc, spare balls. No full-frame negatives."})
    reg=OUT/"training-splits.json"
    _write_json_atomic(reg,registry)
    manifest=materialize_reviewed_ball_dataset(reg,DATASET,project_root=ROOT,splits=("train","valid"))
    verified=verify_frozen_dataset(DATASET,registry_path=reg,project_root=ROOT,task="ball")
    base_manifest=json.loads((BASE_DATA/"dataset-manifest.json").read_text())
    if manifest["splits"]["valid"]["output_annotations_sha256"] != base_manifest["splits"]["valid"]["output_annotations_sha256"]:
        raise ValueError("Validation export changed")
    # Contact sheets allow a final check of the actual exported geometry.
    for start in range(0,len(evidence),12):
        page=np.full((4*370,3*360,3),22,np.uint8)
        for local,e in enumerate(evidence[start:start+12]):
            file=OUT/f"half-{e['half']}"/"images"/e["file_name"]
            pixels=cv2.imread(str(file))
            if "bbox" in e:
                x,y,w,h=e["bbox"]
                cv2.rectangle(pixels,(round(x),round(y)),(round(x+w),round(y+h)),(255,0,255),1)
            r,c=divmod(local,3)
            page[r*370+30:r*370+350,c*360:c*360+320]=cv2.resize(pixels,(320,320))
            cv2.putText(page,f"h{e['half']} id{e['image_id']} case{e['case_id']}",(c*360+3,r*370+20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
        cv2.imwrite(str(OUT/f"final-check-{start//12+1:02d}.png"),page)
    _write_json_atomic(OUT/"preparation-report.json",{"status":"staged_pending_final_geometry_check",
        "new_crop_images":len(evidence),"new_source_frames":len(grouped[1])+len(grouped[2]),
        "new_positive_events":len(DECISIONS),"assistant_reviewed":True,"human_reviewed":False,
        "dataset_verification":verified,"valid_unchanged":True,"test_opened":False,
        "current_training_modified":False,"production_changed":False,"training_started":False})
    print(json.dumps({"new_views":len(evidence),"positive_frames":sum(len(x) for x in DECISIONS.values()),
                      "train_images":manifest["splits"]["train"]["images"],"verified":verified["status"]}),flush=True)


if __name__ == "__main__":
    main()
