"""Visualize every newly recovered external observation, without relabeling it."""
import json
from pathlib import Path

import cv2
import numpy as np

from football_vision.detection.confirmed_recovery import box_iou
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/experiments/detail-fallback-v1"


def main():
    directory = ROOT/"outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset/valid"
    coco = json.loads((directory/"_annotations.coco.json").read_text())
    images = {i["id"]:i for i in coco["images"]}
    truth = {a["image_id"]:a["bbox"] for a in coco["annotations"]}
    predictions = json.loads((OUT/"external243.candidate.json").read_text())
    new = [p for p in predictions if "detail_recovery" in p]
    cards,ledger = [],[]
    for prediction in new:
        idx = prediction["image_id"]
        im = images[idx]
        frame = cv2.imread(str(directory/im["file_name"]))
        card = np.full((350,600,3),22,dtype=np.uint8)
        preview = cv2.resize(frame,(600,338))
        card[12:350,:] = preview
        x,y,w,h = prediction["bbox"]
        side = min(max(72,round(max(w,h)*4)),*frame.shape[:2])
        x0 = max(0,min(frame.shape[1]-side,round(x+w/2-side/2)))
        y0 = max(0,min(frame.shape[0]-side,round(y+h/2-side/2)))
        crop = frame[y0:y0+side,x0:x0+side].copy()
        for bb,color in ((prediction["bbox"],(0,255,0)),(truth.get(idx),(255,0,255))):
            if bb:
                bx,by,bw,bh = bb
                cv2.rectangle(crop,(round(bx-x0),round(by-y0)),(round(bx+bw-x0),round(by+bh-y0)),color,1)
        card[110:350,360:600] = cv2.resize(crop,(240,240),interpolation=cv2.INTER_NEAREST)
        overlap = box_iou(prediction["bbox"],truth[idx]) if idx in truth else 0.
        cv2.putText(card,f"id {idx} IoU {overlap:.2f} det {prediction['score']:.2f} crop {prediction['crop_verifier_ball_score']:.2f}",
                    (4,26),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),1)
        cv2.imwrite(str(OUT/f"external-recovered-{idx:03d}.png"),card)
        cards.append(card)
        ledger.append({"image_id":idx,"bbox":prediction["bbox"],"published_bbox":truth.get(idx),
                       "iou":overlap,"source":im["file_name"]})
    for offset in range(0,len(cards),8):
        part = cards[offset:offset+8]
        if len(part)%2:
            part.append(np.zeros_like(part[0]))
        sheet = np.vstack([np.hstack(part[j:j+2]) for j in range(0,len(part),2)])
        cv2.imwrite(str(OUT/f"external-additions-sheet-{offset//8+1:02d}.png"),sheet)
    _write_json_atomic(OUT/"external-additions-audit.json",ledger)
    print("New predictions failing published IoU:",[(r['image_id'],r['iou']) for r in ledger if r['iou']<.5])


if __name__ == "__main__":
    main()
