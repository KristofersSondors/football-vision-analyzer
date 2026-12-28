"""CPU-only discovery while GPU training runs. Proposals are NOT training labels."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "0"

import json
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
SOURCE = ROOT/"data/external/soccertrack-v2/118575-full-match-v1"
OUT = ROOT/"outputs/discovery/soccertrack-118575-30-v2"


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/"images").mkdir()
    (OUT/"visual").mkdir()
    torch.set_num_threads(3)
    if torch.cuda.is_available():
        raise RuntimeError("Discovery must not compete with the active GPU training job")
    acquired = json.loads((SOURCE/"acquisition-manifest.json").read_text())
    config = replace(load_config(ROOT/"configs/ball-hf-full-1280-experimental.json").ball_detector,
        checkpoint_path=str(ROOT/"models/checkpoints/dashboard-20261021-213143-5a6983/checkpoint_best_total.pth"),
        inference_resolution=896,threshold=.2,class_thresholds={0:.2},
        tiled_class_ids=[0],tile_rows=2,tile_columns=4,tile_overlap_ratio=.10,tiled_fallback_threshold=None)
    detector = RFDETRDetector(config)
    cases = []
    for half in (1,2):
        filename = f"118575_panorama_{'1st' if half==1 else '2nd'}_half.mp4"
        video = SOURCE/filename
        source = next(r for r in acquired["files"] if r["name"] == filename)
        if sha256_file(video) != source["sha256"]:
            raise ValueError("Downloaded video changed")
        capture = cv2.VideoCapture(str(video))
        fps = capture.get(cv2.CAP_PROP_FPS)
        try:
            for seconds in range(120,2641,180):
                index = round(seconds*fps)
                capture.set(cv2.CAP_PROP_POS_FRAMES,index)
                ok,frame = capture.read()
                if not ok:
                    raise ValueError(f"Missing source frame {half}/{index}")
                iid = len(cases)+1
                file = f"half-{half}-frame-{index:06d}.png"
                cv2.imwrite(str(OUT/"images"/file),frame)
                ds = class_aware_nms(detector.detect(frame,frame_index=index,timestamp_seconds=seconds),iou_threshold=.3)
                ds = sorted(ds,key=lambda d:-d.confidence)[:4]
                proposals,panels = [],[]
                for number,d in enumerate(ds,1):
                    b = d.bbox
                    box = [b.x1,b.y1,b.width,b.height]
                    proposals.append({"number":number,"bbox":box,"score":d.confidence})
                    row = np.full((310,1080,3),22,np.uint8)
                    for column,(size,overlay) in enumerate(((320,True),(96,False),(96,True))):
                        left = max(0,min(frame.shape[1]-size,round(b.x1+b.width/2-size/2)))
                        top = max(0,min(frame.shape[0]-size,round(b.y1+b.height/2-size/2)))
                        crop = frame[top:top+size,left:left+size].copy()
                        if overlay:
                            cv2.rectangle(crop,(round(b.x1-left),round(b.y1-top)),
                                (round(b.x2-left),round(b.y2-top)),(255,0,255),1)
                        row[35:305,column*360:column*360+270] = cv2.resize(crop,(270,270),interpolation=cv2.INTER_NEAREST)
                    cv2.putText(row,f"id {iid} half {half} {seconds}s suggestion {number} score {d.confidence:.3f}",
                                (4,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
                    panels.append(row)
                full = cv2.resize(frame,(1024,270))
                for number,d in enumerate(ds,1):
                    b=d.bbox
                    pt=(round((b.x1+b.width/2)*1024/frame.shape[1]),round((b.y1+b.height/2)*270/frame.shape[0]))
                    cv2.circle(full,pt,8,(255,0,255),1)
                    cv2.putText(full,str(number),pt,cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
                cv2.imwrite(str(OUT/f"visual/context-{iid:03d}.png"),full)
                if panels:
                    cv2.imwrite(str(OUT/f"visual/candidates-{iid:03d}.png"),np.vstack(panels))
                cases.append({"id":iid,"half":half,"source_video":str(video),"source_sha256":source["sha256"],
                    "frame_index":index,"seconds":seconds,"file_name":file,"width":frame.shape[1],"height":frame.shape[0],
                    "proposals":proposals,"reviewed":False,"training_admitted":False})
                _write_json_atomic(OUT/"discovery.json",{"cases":cases,"training_admitted":False,
                    "method":"Existing detector proposals, CPU-only. Requires separate native visual review before labels.",
                    "match_id":"soccertrack-v2-118575","new_match":True})
                print(f"Sample {iid}/30: half {half}, {seconds}s, {len(proposals)} proposals",flush=True)
        finally:
            capture.release()


if __name__ == "__main__":
    main()
