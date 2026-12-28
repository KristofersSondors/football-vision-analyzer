"""Summarize a validation-only diagnostic, including every original partial miss."""
import json
from pathlib import Path

import cv2
import numpy as np
from inspect_current_partial_misses import BASE, OUT, crop_bounds, iou

from football_vision.training.review import _write_json_atomic

NOTES = {
    12: ("hand", "Ball is heavily covered by the thrower's hand, with motion blur; temporal neighbors confirm identity."),
    13: ("hands", "Ball held in both hands; little unobscured pattern remains and hands dominate the crop."),
    15: ("head", "Thin ball crescent behind the thrower's head. Original box is shifted right; prior human correction covers the visible crescent better. Still no matching detection with either label."),
    45: ("leg_body", "Ball partly hidden around the blue player's knee/thigh in a crowded challenge; neighboring frames confirm movement, not a static boot."),
    47: ("hand_body", "Ball by red player's hand/hip, behind blue player's arm/body. Full-frame score narrowly below 0.50; tiling recovers it."),
    48: ("hand_body", "Same crowded sequence, hand/arm over the ball; tiling substantially raises matching confidence."),
    49: ("hand_body", "Positive control: already detected in the original full-frame run, not counted among the 16 misses."),
    65: ("foot", "Small ball partly merged with right boot/shin while dribbling; known-location crops recover it."),
    66: ("foot", "Small ball adjacent to right boot, with identifiable pattern; full-frame score below threshold, recovered by tiling/crops."),
    72: ("foot", "Ball close to boot during dribble; visually identifiable in sequence. Native close-up recovers it, automatic tiles do not at 0.50."),
    73: ("foot", "Ball between/behind lower legs, near a bright boot; tiling/crops recover it."),
    75: ("body_shoulder", "Airborne ball partly behind blue player's shoulder after the pass; visible blur/sliver, supported by before/after frames."),
    88: ("foot", "Ball almost entirely overlaps red player's shin/boot; frozen box also includes leg/background. Visible fragments are ambiguous alone, and no diagnostic view matches at IoU 0.50."),
    89: ("foot", "Small ball alongside boot; known-location crop recovers it, automatic tile remains below 0.50."),
    90: ("foot", "Ball merged with boot/shin at contact, plus blur. Only very weak matching proposals in automatic views."),
    98: ("body_arm", "Tiny pale ball fragment at red player's left shoulder/arm during the pass; sequence supports location but the single-frame identity/extent is ambiguous."),
    100: ("body_leg", "Ball emerges from behind red player's shorts/thigh. Prior human correction extends box upward; does not become a confident detection."),
}


def main():
    summary = json.loads((OUT / "inference-summary.json").read_text())
    ledger = json.loads((OUT / "cases.json").read_text())
    report = json.loads((BASE / "report.json").read_text())
    annotation_path = Path(report["annotation_file"])
    coco = json.loads(annotation_path.read_text())
    images = {i["id"]:i for i in coco["images"]}
    boxes = {a["image_id"]:a["bbox"] for a in coco["annotations"]}
    rows = []
    for case in ledger:
        idx = case["image_id"]
        scores = {mode:next(c for c in value["cases"] if c["image_id"] == idx)["adjudicated"]["matching_score"]
                  for mode,value in summary.items()}
        automatic = max(scores[n] or 0 for n in ("full-896","tiles-896","full-1280"))
        oracle = max(scores[n] or 0 for n in ("oracle-crop-320","oracle-crop-640"))
        if case["historical_pass_at_0_50"]:
            outcome = "original_positive_control"
        elif max(automatic,oracle) >= .5:
            outcome = "recoverable_with_detail_at_0_50"
        elif max(automatic,oracle) > 0:
            outcome = "only_weak_matching_proposals_above_0_02"
        else:
            outcome = "no_matching_proposal_above_0_02_in_tested_views"
        rows.append(dict(case,context=NOTES[idx][0],visual_assessment=NOTES[idx][1],
                         matching_scores=scores,outcome=outcome))
    metrics = {mode:[{k:r[k] for k in ("confidence_threshold","true_positives","false_positives","false_negatives")} |
                    {"partial_true_positives":r["recall_by_ball_visibility"]["visible_partial"]["true_positives"]}
                    for r in value["original_metrics"]["threshold_sweep"]]
               for mode,value in summary.items() if "original_metrics" in value}
    # Reproduce the one-to-one matching policy: one GT per positive image here.
    predictions = json.loads((OUT / "tiles-896/predictions.coco.json").read_text())
    false_positives = []
    for idx,image in images.items():
        candidates = [p for p in predictions if p["image_id"] == idx and p["score"] >= .5]
        ordered = sorted(candidates,key=lambda p:iou(p["bbox"],boxes[idx]) if idx in boxes else 0, reverse=True)
        matched = bool(ordered and idx in boxes and iou(ordered[0]["bbox"],boxes[idx]) >= .5)
        false_positives.extend(ordered[1:] if matched else ordered)
    fp_panels = []
    for number,p in enumerate(false_positives,1):
        image = images[p["image_id"]]
        frame = cv2.imread(str(annotation_path.parent / image["file_name"]))
        panel = np.full((430,1280,3),22,dtype=np.uint8)
        gt = boxes.get(image["id"])
        for column,(size,overlay) in enumerate(((320,True),(96,False),(96,True))):
            x1,y1,x2,y2 = crop_bounds(image["width"],image["height"],p["bbox"],size)
            view = frame[y1:y2,x1:x2].copy()
            if overlay:
                for bb,color in ((p["bbox"],(0,255,0)),(gt,(255,0,255))):
                    if bb:
                        x,y,w,h = bb
                        cv2.rectangle(view,(round(x-x1),round(y-y1)),(round(x+w-x1),round(y+h-y1)),color,1)
            panel[40:424,column*424:column*424+384] = cv2.resize(view,(384,384),interpolation=cv2.INTER_NEAREST)
        cv2.putText(panel,f"FP {number} id {image['id']} frame {image['source_frame_index']} score {p['score']:.3f}",
                    (5,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1)
        fp_panels.append(panel)
    for offset in range(0,len(fp_panels),4):
        cv2.imwrite(str(OUT / f"visual/tiled-false-positives-{offset//4+1:02d}.png"),np.vstack(fp_panels[offset:offset+4]))
    # Compact evidence image: a real missed ball recovered without new weights.
    idx = 66
    frame = cv2.imread(str(annotation_path.parent / images[idx]["file_name"]))
    example = np.full((405,1200,3),22,dtype=np.uint8)
    left,top,right,bottom = crop_bounds(images[idx]["width"],images[idx]["height"],boxes[idx],96)
    for column,(mode,label) in enumerate((("full-896","Full frame"),("tiles-896","Automatic tiles"),
                                         ("oracle-crop-640","Known-location crop"))):
        case = next(c for c in summary[mode]["cases"] if c["image_id"] == idx)
        score = case["original"]["matching_score"]
        prediction = case["original"]["best_iou"]
        view = frame[top:bottom,left:right].copy()
        if prediction:
            x,y,w,h = prediction["bbox"]
            cv2.rectangle(view,(round(x-left),round(y-top)),(round(x+w-left),round(y+h-top)),(0,255,0),1)
        example[70:390,column*400:column*400+320] = cv2.resize(view,(320,320),interpolation=cv2.INTER_NEAREST)
        cv2.putText(example,label,(column*400+4,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1)
        cv2.putText(example,f"matching score: {score:.3f}",(column*400+4,54),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
    cv2.imwrite(str(OUT/"visual/detail-example-id-066.png"),example)
    _write_json_atomic(OUT/"inspection.json",{"original_partial_misses":16,"partial_control":1,
        "cases":rows,"full_validation_metrics":metrics,"tiled_false_positives_at_0_50":false_positives,
        "false_positive_visual_notes": {
            "3":"White boot/motion streak away from the labeled ball.",
            "9":"Extra tight box on the actual ball beside a neon boot; box extent/duplicate issue, not a spare ball. Counted as FP under fixed IoU matching.",
            "12":"Red player's boot, away from the labeled ball.",
            "21":"Moving boot/grass streak, away from the labeled ball.",
            "58":"White boot/lower-leg blur, away from the labeled ball.",
            "59":"Moving boot/lower-leg blur, away from the labeled ball.",
            "63":"Boot/ankle detail in a different part of the frame from the labeled ball."},
        "original_validation_unchanged":True,"training_started":False,"deployment_changed":False,
        "limitations":["One repeatedly used 140-frame development clip; 17 partial labels from five nearby event groups.",
                       "Known-location crops are oracle diagnostics, not an automatic localization method.",
                       "Cropping changes scale, aspect ratio, context and position together; recovery does not isolate a single causal variable.",
                       "Manual visual assessments are not new ground truth and do not overwrite human labels.",
                       "Very low confidence is exploratory only; no threshold selected or deployed."]})
    for row in rows:
        print(row["image_id"],row["outcome"])
    print("Tiled false positives at 0.50:",len(false_positives))


if __name__ == "__main__":
    main()
