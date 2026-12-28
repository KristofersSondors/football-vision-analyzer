"""Frozen detail-recovery screen on the new precision weights; no label admission."""
import os

os.environ["CUDA_VISIBLE_DEVICES"]="-1"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"]="0"

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch

from football_vision.detection.ball_crop_verifier import BallCropVerifier
from football_vision.detection.confirmed_recovery import box_iou
from football_vision.detection.detail_fallback import (
    DetailFallbackPolicy,
    select_corroborated_detail,
)
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/experiments/precision-plus-detail-20261026-v1"
DIAG=ROOT/"outputs/diagnostics/partial-misses-20261026-v1"
OLD=ROOT/"outputs/experiments/detail-fallback-v1"


def grouped(records):
    result=defaultdict(list)
    for p in records:
        result[p["image_id"]].append(p)
    return result


def main():
    OUT.mkdir(exist_ok=False,parents=True)
    policy=DetailFallbackPolicy()
    _write_json_atomic(OUT/"frozen-policy.json",{"policy":asdict(policy),"witness_floor":.30,
        "method":"Keep new trained primary >=.50. On empty frames require old tiled detail >=.60, old full1280 support >=.05, a separate older checkpoint >=.30, IoU>=.25 and crop verifier >=.50. Rescore ALL candidates on newly empty frames, not only previously cached empty frames.",
        "warning":"Offline screen has no runtime pitch gate. Do not deploy it without image-derived field/identity safety gates. No confidence or label tuning in this screen.",
        "selection_uses_ground_truth":False,"test_opened":False,"training_admitted":False,
        "development_sources_reused":True,"production_changed":False})
    torch.set_num_threads(2)
    verifier=BallCropVerifier(ROOT/"models/checkpoints/ball-paint-verifier-research-v2/linear-head.pt",
        ROOT/"models/pretrained/resnet18-f37072fd.pth",device="cpu",
        expected_head_sha256="7067c88fff53d72550721f1582b5fe277f289afc0a2e27dd53b81e2ea1361a54",
        expected_backbone_sha256="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec")
    results={}
    old_reports=read_json(OLD/"report.json")
    for name in ("chelsea140","external243"):
        primary_report=read_json(ROOT/f"outputs/training-experiments/reviewed-duration-3ep-20261026-v1/{name}/report.json")
        annotations=Path(primary_report["annotation_file"])
        if sha256_file(annotations)!=primary_report["annotation_sha256"]:
            raise ValueError("Labels changed")
        for path,digest in old_reports[name]["inputs"].items():
            if sha256_file(Path(path))!=digest:
                raise ValueError("Old cached input changed")
        coco=read_json(annotations)
        if name=="chelsea140":
            tiles=DIAG/"tiles-896/predictions.coco.json"
            support=DIAG/"full-1280/predictions.coco.json"
        else:
            tiles=ROOT/"outputs/training-experiments/ball-goal-v1/focused-external-tiled-896/predictions.coco.json"
            support=ROOT/"outputs/training-experiments/ball-goal-v1/focused-external-1280/predictions.coco.json"
        witness_report=read_json(ROOT/f"outputs/experiments/detail-fallback-v2/{name}/witness/report.json")
        if (witness_report["annotation_sha256"]!=primary_report["annotation_sha256"]
                or sha256_file(Path(witness_report["prediction_file"]))!=witness_report["prediction_sha256"]):
            raise ValueError("Witness cache differs")
        first,detail,scale,witness=[grouped(p) for p in (read_json(Path(primary_report["prediction_file"])),
            read_json(tiles),read_json(support),[p for p in read_json(Path(witness_report["prediction_file"])) if p["score"]>=.30])]
        before,after,scored=[],[],[]
        for im in coco["images"]:
            iid=im["id"]
            primary=first[iid]
            before.extend(p for p in primary if p["score"]>=.5)
            proposals=[p for p in detail[iid] if p["score"]>=.6]
            if not primary and proposals:
                pixels=cv2.imread(str(annotations.parent/im["file_name"]))
                scores=verifier.score_boxes(pixels,[p["bbox"] for p in proposals])
                proposals=[dict(p,crop_verifier_ball_score=s) for p,s in zip(proposals,scores,strict=True)]
                scored.extend(proposals)
            after.extend(select_corroborated_detail(primary,proposals,scale[iid],witness[iid],
                allow_detail=True,policy=policy))
        _write_json_atomic(OUT/f"{name}.baseline.json",before)
        _write_json_atomic(OUT/f"{name}.candidate.json",after)
        _write_json_atomic(OUT/f"{name}.scored-detail.json",scored)
        results[name]={"baseline":evaluate_ball_predictions(coco,before,thresholds=[.01])["best"],
            "candidate":evaluate_ball_predictions(coco,after,thresholds=[.01])["best"],
            "annotation_sha256":sha256_file(annotations),"new_observations":[]}
        truth={a["image_id"]:a["bbox"] for a in coco["annotations"]}
        images={im["id"]:im for im in coco["images"]}
        for p in after:
            if "detail_recovery" not in p:
                continue
            iid=p["image_id"]
            overlap=box_iou(p["bbox"],truth[iid]) if iid in truth else 0
            results[name]["new_observations"].append({"image_id":iid,"iou":overlap,"bbox":p["bbox"]})
            frame=cv2.imread(str(annotations.parent/images[iid]["file_name"]))
            x,y,w,h=p["bbox"]
            panel=np.full((350,1000,3),22,np.uint8)
            for col,size in enumerate((320,96,96)):
                left=max(0,min(frame.shape[1]-size,round(x+w/2-size/2)))
                top=max(0,min(frame.shape[0]-size,round(y+h/2-size/2)))
                crop=frame[top:top+size,left:left+size].copy()
                if col!=1:
                    for bb,color in ((p["bbox"],(0,255,255)),(truth.get(iid),(255,0,255))):
                        if bb:
                            bx,by,bw,bh=bb
                            cv2.rectangle(crop,(round(bx-left),round(by-top)),(round(bx+bw-left),round(by+bh-top)),color,1)
                panel[35:335,col*333:col*333+300]=cv2.resize(crop,(300,300),interpolation=cv2.INTER_NEAREST)
            cv2.putText(panel,f"{name} id{iid} IoU{overlap:.2f}",(4,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            cv2.imwrite(str(OUT/f"{name}-new-{iid:03d}.png"),panel)
        _write_json_atomic(OUT/"report.json",results)
        print(name,{s:[results[name][s][k] for k in ("true_positives","false_positives","false_negatives")]
                    for s in ("baseline","candidate")},flush=True)


if __name__=="__main__":
    main()
