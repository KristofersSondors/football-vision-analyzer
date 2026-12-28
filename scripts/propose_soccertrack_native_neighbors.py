"""CPU proposals on neighboring native crops, still requiring visual review."""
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
DISC = ROOT / "outputs/discovery/soccertrack-118575-pitch-30-v1/discovery.json"
OUT = ROOT / "outputs/discovery/soccertrack-118575-native-neighbors-v1"
# These central-frame identities were visually checked. Neighbors are NOT
# approved by this selection and must each be inspected in the contact sheets.
SELECTION = {i:1 for i in (1,3,4,6,7,8,9,10,13,14,15,17,19,22,27,30)} | {28:3}


def main():
    OUT.mkdir(exist_ok=False, parents=True)
    (OUT/"images").mkdir()
    (OUT/"visual").mkdir()
    torch.set_num_threads(3)
    if torch.cuda.is_available():
        raise RuntimeError("Native proposal worker must stay on CPU")
    cfg = replace(load_config(ROOT/"configs/ball-hf-full-1280-experimental.json").ball_detector,
                  checkpoint_path=str(ROOT/"models/checkpoints/dashboard-20261021-213143-5a6983/checkpoint_best_total.pth"),
                  inference_resolution=896,threshold=.12,class_thresholds={0:.12},
                  tiled_class_ids=[],tile_rows=1,tile_columns=1)
    detector = RFDETRDetector(cfg)
    cases = json.loads(DISC.read_text())["cases"]
    rows = []
    for case in cases:
        if case["id"] not in SELECTION:
            continue
        proposal = case["proposals"][SELECTION[case["id"]]-1]
        x,y,w,h = proposal["bbox"]
        # Larger native context retained to check that training crops contain
        # exactly one actual football, not additional unlabeled spare balls.
        size = 640
        left = max(0,min(4096-size,round(x+w/2-size*.4)))
        top = max(0,min(1080-size,round(y+h/2-size*.4)))
        cap = cv2.VideoCapture(case["source_video"])
        panels = []
        for offset in (-5,0,5):
            index = case["frame_index"]+offset
            cap.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,frame = cap.read()
            if not ok:
                raise ValueError("Missing neighbor")
            patch = frame[top:top+size,left:left+size]
            name = f"case-{case['id']:03d}-frame-{index:06d}.png"
            cv2.imwrite(str(OUT/"images"/name),patch)
            raw = class_aware_nms(detector.detect(patch,frame_index=index,timestamp_seconds=index/25),iou_threshold=.3)
            proposals = [{"number":n+1,"bbox":[d.bbox.x1,d.bbox.y1,d.bbox.width,d.bbox.height],"score":d.confidence}
                         for n,d in enumerate(sorted(raw,key=lambda d:-d.confidence)[:4])]
            panel = np.full((930,640,3),22,np.uint8)
            shown = patch.copy()
            for p in proposals:
                bx,by,bw,bh = p["bbox"]
                cv2.rectangle(shown,(round(bx),round(by)),(round(bx+bw),round(by+bh)),(255,0,255),1)
                cv2.putText(shown,str(p["number"]),(round(bx)-8,round(by)-5),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,0,255),1)
            panel[30:670] = shown
            cv2.putText(panel,f"case{case['id']} h{case['half']} frame{index}",(5,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            # Show at most two proposed patches, clean beside boxed.
            for p in proposals[:2]:
                bx,by,bw,bh = p["bbox"]
                sx=max(0,min(size-96,round(bx+bw/2-48)))
                sy=max(0,min(size-96,round(by+bh/2-48)))
                small=patch[sy:sy+96,sx:sx+96].copy()
                ordinal=p["number"]-1
                for boxed in (False,True):
                    view=small.copy()
                    if boxed:
                        cv2.rectangle(view,(round(bx-sx),round(by-sy)),(round(bx+bw-sx),round(by+bh-sy)),(255,0,255),1)
                    column=ordinal*320+int(boxed)*160
                    panel[700:860,column:column+160]=cv2.resize(view,(160,160),interpolation=cv2.INTER_NEAREST)
                cv2.putText(panel,f"p{p['number']} {p['score']:.3f}",(ordinal*320+5,885),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
            panels.append(panel)
            rows.append({"case_id":case["id"],"half":case["half"],"frame_index":index,
                         "source_video":case["source_video"],"source_sha256":case["source_sha256"],
                         "parent_case_frame":case["frame_index"],"crop_xywh":[left,top,size,size],
                         "file_name":name,"image_sha256":sha256_file(OUT/"images"/name),
                         "proposals":proposals,"training_admitted":False})
            _write_json_atomic(OUT/"discovery.json",{"rows":rows,"training_admitted":False})
        cap.release()
        cv2.imwrite(str(OUT/"visual"/f"case-{case['id']:03d}.png"),np.hstack(panels))
        print(f"Native neighbors case {case['id']}: {len(rows)} frames",flush=True)


if __name__ == "__main__":
    main()
