"""Inspect old unreviewed contact candidates, excluding admitted source frames."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/identity-partial-discovery-v1"
BATCH = ROOT / "data/annotations/partial-contact-review-160-20260929"


def main():
    registry = json.loads((ROOT / "data/annotations/post-infactory-focused-training-v1/training-splits.json").read_text())
    source_sha = "ad505e8e541370b5b8105dcc67c6d66cca1b38677cef11e8601eb2b811ec5ae3"
    used = set()
    for record in registry["splits"]["train"]["batches"]:
        data = json.loads((ROOT / record["batch_dir"] / "annotations.reviewed.coco.json").read_text())
        info = data["info"]
        if source_sha not in json.dumps(info) and source_sha not in json.dumps(record):
            continue
        for im in data["images"]:
            frame = im.get("parent_source_frame_index", im.get("source_frame_index"))
            if frame is not None:
                used.add(frame)
    coco = json.loads((BATCH / "annotations.coco.json").read_text())
    drafts = json.loads((BATCH / "review-drafts.json").read_text())["drafts"]
    candidates = []
    for im in coco["images"][2::5]:
        box = drafts.get(str(im["id"]), {}).get("bbox")
        if im["source_frame_index"] in used or box is None:
            continue
        x, y, w, h = box
        cx, cy = round(x+w/2), round(y+h/2)
        x0, y0 = max(0, cx-90), max(0, cy-70)
        px = cv2.imread(str(BATCH / "images" / im["file_name"]))
        patch = px[y0:y0+140, x0:x0+180]
        candidates.append(dict(im, draft_bbox=box, crop_origin=[x0,y0]))
        cv2.imwrite(str(OUT / f"contact-{im['id']:03d}.png"), cv2.resize(patch,(540,420),interpolation=cv2.INTER_NEAREST))
    for start in range(0, len(candidates), 8):
        sheet = np.zeros((4*450,2*540,3),dtype=np.uint8)
        for j, im in enumerate(candidates[start:start+8]):
            tile=cv2.imread(str(OUT/f"contact-{im['id']:03d}.png"))
            y,x=(j//2)*450,(j%2)*540
            sheet[y:y+420,x:x+540]=tile
            cv2.putText(sheet,f"ID {im['id']} origin {im['crop_origin']}",(x+5,y+442),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
        cv2.imwrite(str(OUT/f"contacts-{start:02d}.jpg"),sheet)
    (OUT/"unused-contact-candidates.json").write_text(json.dumps(candidates,indent=2))
    print(f"{len(candidates)} source-frame candidates not in admitted amateur batches")


if __name__ == "__main__":
    main()
