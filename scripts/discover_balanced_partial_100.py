"""Select training-only source images for a visually inspected crop re-review."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/football-ball-partial-identity-approved-v1"
OUT = ROOT / "outputs/balanced-partial-100-discovery-v1"
QUOTAS = {
    "afa-olaine-v-fs-metta": 30,
    "france-v-united-states-2019-wwc": 35,
    "infactory-anonymized-b0558318-3605-4d54-9930-41c77fd4b20a": 15,
    "mettarfs-user-video-20261001": 10,
    "soccertrack-v2-117092": 10,
}


def main():
    OUT.mkdir(exist_ok=False)
    coco = json.loads((DATA / "train/_annotations.coco.json").read_text())
    manifest = json.loads((DATA / "dataset-manifest.json").read_text())
    annotations = {a["image_id"]:a for a in coco["annotations"]}
    batches = manifest["splits"]["train"]["source_batches"]
    groups = defaultdict(list)
    for im in coco["images"]:
        if im["ball_visibility"] != "visible_partial" or im["id"] not in annotations:
            continue
        batch = next(b for b in batches if im["file_name"].startswith(b["output_prefix"]+"-"))
        groups[batch["source_match_id"]].append({"image":im,"annotation":annotations[im["id"]],"batch":batch})
    selected = []
    reserves = []
    for match, quota in QUOTAS.items():
        # Stable rank independent of detector predictions or evaluation errors.
        items = sorted(groups[match],key=lambda r:hashlib.sha256(r["image"]["file_name"].encode()).hexdigest())
        if len(items) < quota:
            raise ValueError("Insufficient source candidates")
        selected.extend(items[:quota])
        reserves.extend(items[quota:])
    rows = selected + reserves
    for index,row in enumerate(rows,1):
        im,box=row["image"],row["annotation"]["bbox"]
        px=cv2.imread(str(DATA/"train"/im["file_name"]))
        x,y,w,h=box
        side=max(96, int(max(w,h)*3))
        cx,cy=x+w/2,y+h/2
        left=max(0,min(px.shape[1]-side,round(cx-side/2)))
        top=max(0,min(px.shape[0]-side,round(cy-side/2)))
        patch=px[top:top+side,left:left+side].copy()
        cv2.rectangle(patch,(round(x-left),round(y-top)),(round(x+w-left),round(y+h-top)),(180,60,255),1)
        row["candidate_id"]=index
        cv2.imwrite(str(OUT/f"candidate-{index:03d}.jpg"),cv2.resize(patch,(280,250),interpolation=cv2.INTER_NEAREST))
    for start in range(0,len(rows),16):
        sheet=np.zeros((4*280,4*280,3),dtype=np.uint8)
        for j,row in enumerate(rows[start:start+16]):
            y,x=(j//4)*280,(j%4)*280
            tile=cv2.imread(str(OUT/f"candidate-{row['candidate_id']:03d}.jpg"))
            sheet[y:y+250,x:x+280]=tile
            match=row["batch"]["source_match_id"].split("-")[0]
            cv2.putText(sheet,f"#{row['candidate_id']} {match}",(x+5,y+273),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
        cv2.imwrite(str(OUT/f"sheet-{start:03d}.jpg"),sheet)
    _write_json_atomic(OUT/"candidates.json",{"rows":rows,"initial_selection_ids":list(range(1,101)),
        "training_changed":False,"evaluation_used":False,"quotas":QUOTAS,
        "note":"Existing training frames: proposed crops are correlated re-views, not new independent footage. Images and boxes must be re-reviewed before training."})
    print(f"100 initial selections, {len(reserves)} reserves")


if __name__ == "__main__":
    main()
