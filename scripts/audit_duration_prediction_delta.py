"""Show changed measured errors without changing labels or selecting a threshold."""
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/training-experiments/reviewed-duration-3ep-20261026-v1/error-audit"


def main():
    OUT.mkdir(exist_ok=False,parents=True)
    comparisons=read_json(OUT.parent/"comparison.json")["results"]
    changes=[]
    for source,comparison in comparisons.items():
        new=comparison["candidate"]
        labels=Path(new["annotation_file"])
        coco=read_json(labels)
        base_report=ROOT/("outputs/training-experiments/post-infactory-focused-v1/external-896-sweep/report.json"
                          if source=="external243" else
                          "outputs/training-experiments/partial-identity-approved-v1-comparison/baseline-0.50/report.json")
        old=read_json(base_report)
        old_preds=read_json(Path(old["prediction_file"]))
        new_preds=read_json(Path(new["prediction_file"]))
        if sha256_file(labels)!=new["annotation_sha256"] or new["annotation_sha256"]!=old["annotation_sha256"]:
            raise ValueError("Evaluation labels differ")
        indexed=[]
        for records in (old_preds,new_preds,coco["annotations"]):
            buckets=defaultdict(list)
            for item in records:
                buckets[item["image_id"]].append(item)
            indexed.append(buckets)
        for im in coco["images"]:
            iid=im["id"]
            subset={**coco,"images":[im],"annotations":indexed[2][iid]}
            scores=[evaluate_ball_predictions(subset,bucket[iid],thresholds=[.5])["threshold_sweep"][0]
                    for bucket in indexed[:2]]
            before,after=[tuple(s[k] for k in ("true_positives","false_positives","false_negatives")) for s in scores]
            if before==after:
                continue
            change={"source":source,"image_id":iid,"before_tp_fp_fn":before,"after_tp_fp_fn":after,
                    "file_name":im["file_name"],"ground_truth":indexed[2][iid],
                    "before_predictions":indexed[0][iid],"after_predictions":indexed[1][iid]}
            changes.append(change)
            frame=cv2.imread(str(labels.parent/im["file_name"]))
            panel=np.full((390,1080,3),22,np.uint8)
            records=[p for p in indexed[0][iid] if p["score"]>=.5]
            if not records:
                records=[p for p in indexed[1][iid] if p["score"]>=.5]
            x,y,w,h=records[0]["bbox"]
            for col,size in enumerate((384,96,96)):
                left=max(0,min(frame.shape[1]-size,round(x+w/2-size/2)))
                top=max(0,min(frame.shape[0]-size,round(y+h/2-size/2)))
                patch=frame[top:top+size,left:left+size].copy()
                if col!=1:
                    for box,colour in ((a["bbox"],(0,255,0)) for a in indexed[2][iid]):
                        bx,by,bw,bh=box
                        cv2.rectangle(patch,(round(bx-left),round(by-top)),(round(bx+bw-left),round(by+bh-top)),colour,1)
                    for box,colour in ((p["bbox"],(0,170,255)) for p in records):
                        bx,by,bw,bh=box
                        cv2.rectangle(patch,(round(bx-left),round(by-top)),(round(bx+bw-left),round(by+bh-top)),colour,1)
                panel[40:360,col*360:col*360+320]=cv2.resize(patch,(320,320),interpolation=cv2.INTER_NEAREST)
            cv2.putText(panel,f"{source} image{iid} TP/FP/FN {before} -> {after}",(4,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            filename=f"change-{len(changes):02d}.png"
            cv2.imwrite(str(OUT/filename),panel)
            change["visual_file"]=filename
    _write_json_atomic(OUT/"changes.json",{"threshold":.5,"iou":.5,"changes":changes,"labels_modified":False})
    print([{k:c[k] for k in ("source","image_id","before_tp_fp_fn","after_tp_fp_fn")} for c in changes],flush=True)


if __name__=="__main__":
    main()
