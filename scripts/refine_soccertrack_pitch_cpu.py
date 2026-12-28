"""Re-propose inside the observed near-touchline; spares are not negative balls."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "0"

import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"outputs/discovery/soccertrack-118575-30-v2"
OUT = ROOT/"outputs/discovery/soccertrack-118575-pitch-30-v1"
# Manually observed line vertices in the fixed 4096x1080 panorama. Used ONLY to
# rank proposals; not GT, not a pitch homography, and never a full-frame negative.
NEAR_X = [90,600,1200,2000,2800,3600,3950]
NEAR_Y = [598,656,698,716,688,612,548]


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/"visual").mkdir()
    torch.set_num_threads(3)
    if torch.cuda.is_available():
        raise RuntimeError("CPU discovery must not use the training GPU")
    config = replace(load_config(ROOT/"configs/ball-hf-full-1280-experimental.json").ball_detector,
        checkpoint_path=str(ROOT/"models/checkpoints/dashboard-20261021-213143-5a6983/checkpoint_best_total.pth"),
        inference_resolution=896,threshold=.15,class_thresholds={0:.15},
        tiled_class_ids=[0],tile_rows=1,tile_columns=6,tile_overlap_ratio=.10,tiled_fallback_threshold=None)
    detector = RFDETRDetector(config)
    cases = []
    deadline = time.monotonic()+1800
    while len(cases) < 30:
        available = json.loads((SOURCE/"discovery.json").read_text())["cases"]
        if len(available) <= len(cases):
            if time.monotonic() > deadline:
                raise TimeoutError("Initial extraction did not finish")
            time.sleep(5)
            continue
        item = available[len(cases)]
        frame = cv2.imread(str(SOURCE/"images"/item["file_name"]))
        # The complete playing region fits in y=130..760. Boundary rejection is
        # only proposal screening; near/outside-line targets remain unlabelled.
        top,bottom = 130,760
        working = frame[top:bottom]
        raw = class_aware_nms(detector.detect(working,frame_index=item["frame_index"],
            timestamp_seconds=item["seconds"]),iou_threshold=.3)
        proposals = []
        for d in sorted(raw,key=lambda d:-d.confidence):
            b=d.bbox
            cx,cy=b.x1+b.width/2,b.y1+b.height/2+top
            if 80 < cx < 4000 and cy < np.interp(cx,NEAR_X,NEAR_Y)-5:
                proposals.append({"bbox":[b.x1,b.y1+top,b.width,b.height],"score":d.confidence})
        proposals = proposals[:6]
        panels=[]
        for number,p in enumerate(proposals,1):
            p["number"]=number
            x,y,w,h=p["bbox"]
            row=np.full((310,1080,3),22,np.uint8)
            for col,(size,overlay) in enumerate(((320,True),(96,False),(96,True))):
                left=max(0,min(frame.shape[1]-size,round(x+w/2-size/2)))
                upper=max(0,min(frame.shape[0]-size,round(y+h/2-size/2)))
                patch=frame[upper:upper+size,left:left+size].copy()
                if overlay:
                    cv2.rectangle(patch,(round(x-left),round(y-upper)),(round(x+w-left),round(y+h-upper)),(255,0,255),1)
                row[35:305,col*360:col*360+270]=cv2.resize(patch,(270,270),interpolation=cv2.INTER_NEAREST)
            cv2.putText(row,f"id {item['id']} half {item['half']} {item['seconds']}s proposal {number} score {p['score']:.3f}",
                        (4,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
            panels.append(row)
        if panels:
            cv2.imwrite(str(OUT/f"visual/candidates-{item['id']:03d}.png"),np.vstack(panels))
        cases.append({**item,"image_path":str(SOURCE/"images"/item["file_name"]),
            "image_sha256":sha256_file(SOURCE/"images"/item["file_name"]),"proposals":proposals,
            "reviewed":False,"training_admitted":False})
        _write_json_atomic(OUT/"discovery.json",{"cases":cases,"training_admitted":False,
            "pitch_screen_only":True,"near_line_vertices":list(zip(NEAR_X,NEAR_Y)),
            "warning":"Real spare balls are not wrong-object negatives; do not train a full frame with one active-ball box and unlabeled spare balls."})
        print(f"Pitch proposals {len(cases)}/30: {len(proposals)}",flush=True)


if __name__ == "__main__":
    main()
