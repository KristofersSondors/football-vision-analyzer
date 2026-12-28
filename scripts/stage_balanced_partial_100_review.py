"""Stage 100 training-only native crop proposals, awaiting individual human review."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/football-ball-partial-identity-approved-v1"
DISC = ROOT / "outputs/balanced-partial-100-discovery-v1"
DEST = ROOT / "data/annotations/balanced-hard-ball-crops-review-100-v1"
SELECTED = (
    [1,4,6,11,12,13,14,16,18,23,26,30]
    + [31,34,36,38,39,41,42,50,51,53,55,56,57,58,60,61,64,163,165,166,167,168,170,173,174,175,178,180,181,186,187,188,190,191,192,193,194,196,198,199]
    + [66,67,68,69,70,71,73,74,75,76,77,78,79,80,200,201,202,203,204,205,207,208,209,210]
    + [83,84,85,86,88,212,213,214,215,216,217,218,219,221,222,223]
    + [91,93,94,97,98,99,100,224]
)
KEEPER = {4,6,12,23,86,207,212,215}
HANDS = {14,16,18,26,30,36,38,55,57,83,198}
BODY = {11,13,31,39,41,50,51,53,58,64,68,69,163,166,173,175,178,187,188,193,196,204,85,88,223,91,97,98,99,100,224}
NET = {71,75,208,218}
CLEAR = {66,67,69,70,73,74,76,77,78,79,80,200,201,202,203,205,209,210,213,216,223}
UNCERTAIN = {34,53,55,56,58,61,163,166,170,174,175,181,186,187,191,192,194,198,199,83,85,88,214,217,219,221,222,91,93,94,97,98,99,100,224}


def crop_box(box, width, height, key):
    """Keep native pixels and the complete parent box; vary target placement."""
    x,y,w,h = box
    if not (0 <= x < x+w <= width and 0 <= y < y+h <= height):
        raise ValueError("Parent box outside image")
    size = 320 if key % 2 else 640
    cw,ch = min(width,size),min(height,size)
    if w > cw or h > ch:
        raise ValueError("Target larger than crop")
    fx,fy = .25 + (key % 5)*.125, .25 + (key % 3)*.25
    left=max(0,min(width-cw,int(x+w/2-cw*fx)))
    top=max(0,min(height-ch,int(y+h/2-ch*fy)))
    left=max(0,min(left,int(x)))
    top=max(0,min(top,int(y)))
    left=max(left,int(x+w-cw+0.999)) if x+w > left+cw else left
    top=max(top,int(y+h-ch+0.999)) if y+h > top+ch else top
    if not (left <= x and top <= y and x+w <= left+cw and y+h <= top+ch):
        raise ValueError("Crop truncated proposed target")
    return [left,top,cw,ch]


def main():
    if len(SELECTED) != 100 or len(set(SELECTED)) != 100:
        raise ValueError("Need 100 distinct parent images")
    rows=json.loads((DISC/"candidates.json").read_text())["rows"]
    indexed={r["candidate_id"]:r for r in rows}
    (DEST/"images").mkdir(parents=True,exist_ok=False)
    images,annotations,drafts,ledger=[],[],{},[]
    digest=hashlib.sha256()
    for iid,oldid in enumerate(SELECTED,1):
        row=indexed[oldid]
        old,ann,batch=row["image"],row["annotation"],row["batch"]
        parent=DATA/"train"/old["file_name"]
        actual=sha256_file(parent)
        pixels=cv2.imread(str(parent))
        if pixels is None or pixels.shape[:2] != (old["height"],old["width"]):
            raise ValueError("Parent pixel dimensions changed")
        crop=crop_box(ann["bbox"],old["width"],old["height"],oldid)
        left,top,cw,ch=crop
        name=f"hard-{iid:03d}-parent-{old['id']}.png"
        if not cv2.imwrite(str(DEST/"images"/name),pixels[top:top+ch,left:left+cw]):
            raise OSError("Crop write failed")
        x,y,w,h=ann["bbox"]
        box=[x-left,y-top,w,h]
        context=("keeper_hands" if oldid in KEEPER else "player_hands" if oldid in HANDS else
                 "body_overlap" if oldid in BODY else "net_boundary" if oldid in NET else "feet_contact")
        visibility="visible_clear" if oldid in CLEAR else "visible_blurred" if oldid in {1,84,218} else "visible_partial"
        source=batch.get("parent_source_sha256",batch["source_sha256"])
        digest.update(f"{actual}:{crop}".encode())
        images.append({
            "id":iid,"file_name":name,"width":cw,"height":ch,"ball_visibility":"unreviewed",
            "source_frame_index":old.get("source_frame_index"),
            "source_timestamp_seconds":old.get("source_timestamp_seconds"),
            "source_sha256":batch["source_sha256"],"parent_source_sha256":source,
            "source_match_id":batch["source_match_id"],"parent_image_id":old["id"],
            "parent_image_sha256":actual,"parent_image_file":str(parent),
            "source_crop_xywh":crop,"parent_dimensions":[old["width"],old["height"]],
            "proposed_ball_context":context,"training_admitted":False,
            "reused_training_parent":True,"assistant_identity_uncertain":oldid in UNCERTAIN,
        })
        annotations.append({"id":iid,"image_id":iid,"category_id":1,"bbox":box,
                            "area":w*h,"iscrowd":0,"proposal_status":"visual_crop_recheck_unapproved"})
        drafts[str(iid)]={"visibility":visibility,"bbox":box,"source_annotation_id":iid,
                          "spare_balls":[],"play_state":old.get("play_state","unknown"),"ball_context":context,
                          "reason":("audit_override: tiny or ambiguous identity. This old label may point at a boot/body instead of the ball; correct it or exclude the crop, never accept blindly."
                                    if oldid in UNCERTAIN else
                                    "Native-pixel crop visually inspected from an existing training image. Verify visible ball extent, visibility and situation; clearer controls are not automatically partly hidden.")}
        ledger.append({"image_id":iid,"discovery_candidate_id":oldid,"parent_sha256":actual,
                       "crop_sha256":sha256_file(DEST/"images"/name),"crop_xywh":crop,
                       "training_parent_already_present":True,"source_match_id":batch["source_match_id"]})
    coco={"info":{"annotation_task":"ball","annotation_status":"unreviewed",
                   "description":"100 difficult-case native crop re-reviews, not 100 new independent footage moments",
                   "source_sha256":digest.hexdigest(),"source_collection_not_video":True,"is_single_match":False,
                   "training_admitted":False,"intended_split":"train_candidate_pending_individual_review",
                   "noncommercial_research_only":True,
                   "parent_frozen_manifest_sha256":sha256_file(DATA/"dataset-manifest.json"),
                   "note":"Training-only cached pixels. No validation/test sources used. Original parents already exist in training; new views are correlated. Higher-detail crops do not restore missing native pixels. Visibility refers to this crop, not the full frame."},
          "images":images,"annotations":annotations,"categories":[{"id":1,"name":"ball"}],"licenses":[]}
    _write_json_atomic(DEST/"annotations.coco.json",coco)
    _write_json_atomic(DEST/"review-drafts.json",{"schema_version":"1.0","annotation_task":"ball",
        "source_annotations_sha256":sha256_file(DEST/"annotations.coco.json"),
        "author":"assistant_visual_crop_audit","human_approved":False,
        "method":"Inspected 224 magnified training-label crops; selected 100 for fresh review. Old labels are proposals, not newly certified truth.","drafts":drafts})
    _write_json_atomic(DEST/"parent-ledger.json",{"items":ledger,"human_approved":False,"training_changed":False})
    store=BallAnnotationReviewStore(DEST)
    print(json.dumps({"progress":store.progress(),"situations":dict(Counter(d["ball_context"] for d in drafts.values())),
                      "visibility_proposals":dict(Counter(d["visibility"] for d in drafts.values())),
                      "flagged_for_careful_review":len(set(SELECTED)&UNCERTAIN)},indent=2))


if __name__ == "__main__":
    main()
