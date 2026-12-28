"""Stage visually inspected proposals only; no automatic approval or training."""
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/annotations/partial-spare-visual-review-16-v1"
OUT = ROOT / "outputs/identity-partial-discovery-v1"
PARTIAL = {
    3: [999,391,18,16], 8: [1017,412,22,22], 23: [1498,585,20,23],
    43: [686,479,30,26], 63: [1449,602,16,22], 93: [851.5,502.5,22,23],
    113: [1083,471.8,28,29], 133: [1084,496.8,26,24.1],
    143: [1457.5,513.1,21.5,17.9],
}
# Manually inspected full-frame match ball and spare, in source pixels.
SPARES = {
    25: ([627,403,22,22], [[1056,136,14,15]], "visible_clear", "in_play"),
    26: ([631,391,23,23], [[1070,131,15,16]], "visible_clear", "in_play"),
    57: ([255,490,26,26], [[460,129,9,8]], "visible_clear", "unknown"),
    97: ([553,325,23,20], [[78,297,15,14]], "visible_stationary", "restart"),
    98: ([566,325,22,20], [[88,297,15,14]], "visible_stationary", "restart"),
    193: ([529,148,24,23], [[557,212,10,10]], "visible_blurred", "in_play"),
    194: ([561,107,23,23], [[551,215,10,10]], "visible_blurred", "in_play"),
}


def main():
    registry = json.loads((ROOT / "data/annotations/post-infactory-focused-training-v1/training-splits.json").read_text())
    train_frames = {}
    for record in registry["splits"]["train"]["batches"]:
        data = json.loads((ROOT / record["batch_dir"] / "annotations.reviewed.coco.json").read_text())
        info = data["info"]
        source = info.get("parent_source_sha256", info.get("source_sha256"))
        used = train_frames.setdefault(source, set())
        for im in data["images"]:
            frame = im.get("parent_source_frame_index", im.get("source_frame_index"))
            if frame is not None:
                used.add(frame)
    (DEST / "images").mkdir(parents=True, exist_ok=False)
    images, annotations, drafts, provenance = [], [], {}, []
    digest = hashlib.sha256()
    for batch_name, choices, kind in [
        ("partial-contact-review-160-20260929", PARTIAL, "partial"),
        ("mettarfs-new-video-ball-300-20261001", SPARES, "spare"),
    ]:
        batch = ROOT / "data/annotations" / batch_name
        data = json.loads((batch / "annotations.coco.json").read_text())
        info = data["info"]
        source = info["parent_source_sha256"]
        if source not in json.dumps(registry["splits"]["train"]):
            raise ValueError("Candidate source not assigned to training")
        if any(source in json.dumps(registry["splits"].get(s, {})) for s in ("valid", "test")):
            raise ValueError("Held-out source cannot enter this candidate batch")
        by_id = {im["id"]: im for im in data["images"]}
        for old_id, choice in choices.items():
            old = by_id[old_id]
            reused = old["source_frame_index"] in train_frames.get(source, set())
            if kind == "partial" and reused:
                raise ValueError("Partial source frame already admitted")
            if kind == "partial":
                box, spares, visibility, play = choice, [], "visible_partial", "unknown"
            else:
                box, spares, visibility, play = choice
            iid = len(images) + 1
            file = batch / "images" / old["file_name"]
            actual = sha256_file(file)
            name = f"{kind}-{old_id:03d}-{old['file_name']}"
            shutil.copy2(file, DEST / "images" / name)
            digest.update(f"{source}:{actual}".encode())
            im = dict(old, id=iid, file_name=name, ball_visibility="unreviewed",
                      source_sha256=source, parent_source_sha256=source,
                      source_match_id=info.get("source_match_id"),
                      image_sha256=actual, training_admitted=False,
                      duplicate_source_frame_in_training=reused,
                      review_purpose="new_identity_labels" if kind == "spare" else "partial_contact_candidate")
            images.append(im)
            annotations.append({"id":iid,"image_id":iid,"category_id":1,"bbox":box,
                                "area":box[2]*box[3],"iscrowd":0,
                                "proposal_status":"assistant_visual_unapproved"})
            drafts[str(iid)] = {
                "visibility": visibility, "bbox": box, "source_annotation_id": iid,
                "spare_balls": spares, "play_state": play,
                "reason": ("Visually inspected native crop: ball partly covered by hands/body. Verify exact extent; pixels are blurry, not certain ground truth."
                        if kind == "partial" else
                        "Visually inspected full frame: proposed match ball plus separate spare near/behind goal. Verify BOTH identities and box extents; do not teach spare as non-football."),
            }
            provenance.append({"image_id":iid,"source_batch":batch_name,"source_image_id":old_id,
                               "image_sha256":actual,"duplicate_source_frame_in_training":reused})
    coco = {"info":{
        "annotation_task":"ball","annotation_status":"unreviewed",
        "source_sha256":digest.hexdigest(),"source_collection_not_video":True,
        "is_single_match":False,"training_admitted":False,
        "intended_split":"train_candidate_pending_review",
        "description":"9 manually inspected partial-contact proposals + 7 multi-ball identity proposals",
        "generic_detector_training_allowed":False,
        "note":"No training until human review. Spare frames need role-specific/all-physical-ball export and duplicate checks; not generic detector negatives. Cached frames are not new independent matches. No timeline continuity across items.",
    },"images":images,"annotations":annotations,"categories":[{"id":1,"name":"ball"}],"licenses":[]}
    _write_json_atomic(DEST / "annotations.coco.json",coco)
    _write_json_atomic(DEST / "review-drafts.json",{
        "schema_version":"1.0","annotation_task":"ball",
        "source_annotations_sha256":sha256_file(DEST / "annotations.coco.json"),
        "author":"assistant_manual_visual_inspection","human_approved":False,
        "method":"Inspected native source pixels and magnifiers; rejected ambiguous boot/object candidates. Proposals only, not auto-saved.",
        "drafts":drafts,
    })
    _write_json_atomic(OUT / "review-16-provenance.json",{
        "training_changed":False,"human_approved":False,"items":provenance,
        "source_registry_sha256":sha256_file(ROOT / "data/annotations/post-infactory-focused-training-v1/training-splits.json"),
    })
    # Final magnified box previews: cyan spare and pink match ball, no AI confidence claims.
    for start in range(0,len(images),8):
        sheet=np.zeros((4*240,2*520,3),dtype=np.uint8)
        for j, im in enumerate(images[start:start+8]):
            d=drafts[str(im["id"])]
            px=cv2.imread(str(DEST/"images"/im["file_name"]))
            x,y,w,h=d["bbox"]
            x0,y0=max(0,int(x+w/2)-60),max(0,int(y+h/2)-50)
            crop=px[y0:y0+100,x0:x0+120].copy()
            cv2.rectangle(crop,(round(x-x0),round(y-y0)),(round(x+w-x0),round(y+h-y0)),(180,60,255),1)
            tile=cv2.resize(crop,(240,200),interpolation=cv2.INTER_NEAREST)
            yy,xx=(j//2)*240,(j%2)*520
            sheet[yy:yy+200,xx:xx+240]=tile
            if d["spare_balls"]:
                sx,sy,sw,sh=d["spare_balls"][0]
                ax,ay=max(0,int(sx+sw/2)-60),max(0,int(sy+sh/2)-50)
                spare=px[ay:ay+100,ax:ax+120].copy()
                cv2.rectangle(spare,(round(sx-ax),round(sy-ay)),(round(sx+sw-ax),round(sy+sh-ay)),(255,230,0),1)
                sheet[yy:yy+200,xx+260:xx+500]=cv2.resize(spare,(240,200),interpolation=cv2.INTER_NEAREST)
            cv2.putText(sheet,f"#{im['id']} {d['visibility']}",(xx+5,yy+225),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
        cv2.imwrite(str(OUT/f"review-boxes-{start:02d}.jpg"),sheet)
    store=BallAnnotationReviewStore(DEST)
    print(json.dumps(store.session_payload()["progress"]))


if __name__ == "__main__":
    main()
