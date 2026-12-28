"""Adjacent native pixels for visual audit only; never creates training labels."""
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.dashboard import read_json

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"outputs/experiments/precision-detail-runtime-20261026-v2"


def main():
    out=SOURCE/"temporal-audit"
    out.mkdir(exist_ok=False)
    cap=cv2.VideoCapture(str(ROOT/"data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4"))
    rows=read_json(SOURCE/"new-tracked-observations.json")
    for row in rows:
        x,y,w,h=row["bbox"]
        panels=[]
        for offset in (-4,-2,0,2,4):
            idx=row["image_id"]+offset
            cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
            ok,frame=cap.read()
            if not ok:
                raise ValueError("Missing neighboring frame")
            p=np.full((660,320,3),22,np.uint8)
            for region,size in enumerate((320,96)):
                left=max(0,min(frame.shape[1]-size,round(x+w/2-size/2)))
                top=max(0,min(frame.shape[0]-size,round(y+h/2-size/2)))
                patch=frame[top:top+size,left:left+size].copy()
                # Held-fixed crop center: no inferred or copied neighboring boxes.
                if offset==0:
                    cv2.rectangle(patch,(round(x-left),round(y-top)),(round(x+w-left),round(y+h-top)),(255,0,255),1)
                p[30+region*315:330+region*315,:300]=cv2.resize(patch,(300,300),interpolation=cv2.INTER_NEAREST)
            cv2.putText(p,f"frame{idx}",(4,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            panels.append(p)
        cv2.imwrite(str(out/f"frame-{row['image_id']:03d}.png"),np.hstack(panels))
    cap.release()


if __name__=="__main__":
    main()
