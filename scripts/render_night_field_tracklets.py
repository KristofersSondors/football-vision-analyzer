"""Native-pixel context strips for inspecting every proposed tracklet."""
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/night-field-acquisition-20260925'
data=json.loads((OUT/'report.json').read_text())
cap=cv2.VideoCapture(data['source'])
for i,path in enumerate(data['tracklets']):
    panels=[]
    # Every observation, not just the highest-confidence examples.
    for p in path:
        cap.set(cv2.CAP_PROP_POS_FRAMES,p['frame']);ok,im=cap.read();assert ok
        x,y,w,h=p['bbox'];cx,cy=x+w/2,y+h/2
        ox=max(0,min(im.shape[1]-80,round(cx-40)))
        oy=max(0,min(im.shape[0]-80,round(cy-40)))
        crop=im[oy:oy+80,ox:ox+80].copy()
        panel=np.zeros((190,320,3),np.uint8)
        panel[30:,:160]=cv2.resize(crop,(160,160))
        cv2.rectangle(crop,(round(x)-ox,round(y)-oy),(round(x+w)-ox,round(y+h)-oy),(255,0,255),1)
        panel[30:,160:]=cv2.resize(crop,(160,160))
        cv2.putText(panel,f'T{i} f{p["frame"]} {p["confidence"]:.2f}',(5,20),0,.5,(255,255,255),1)
        panels.append(panel)
    panels += [np.zeros_like(panels[0])]*((-len(panels))%3)
    cv2.imwrite(str(OUT/f'tracklet-{i}.jpg'),np.vstack([np.hstack(panels[j:j+3]) for j in range(0,len(panels),3)]))
cap.release()
