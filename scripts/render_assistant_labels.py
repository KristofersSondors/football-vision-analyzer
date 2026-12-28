import json
from pathlib import Path
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
DISC=ROOT/'outputs/assistant-label-round-20260928'
BATCH=ROOT/'data/annotations/ball-assistant-visual-9-20260928'
data=json.loads((BATCH/'annotations.reviewed.coco.json').read_text())
meta=json.loads((DISC/'inventory.json').read_text())
panels=[]
for row,im,a in zip(meta['rows'],data['images'],data['annotations']):
    patch=cv2.imread(str(DISC/f"{row['name']}-crop.png"))
    x,y,w,h=a['bbox'];cx,cy,_,_=row['crop'];x-=cx;y-=cy
    cv2.rectangle(patch,(x,y),(x+w,y+h),(255,0,255),1)
    panel=np.zeros((320,480,3),np.uint8)
    panel[30:]=cv2.resize(patch,(480,290))
    cv2.putText(panel,row['name'],(10,22),0,.6,(255,255,255),1);panels.append(panel)
cv2.imwrite(str(DISC/'verified-boxes.jpg'),np.vstack([np.hstack(panels[i:i+3]) for i in range(0,9,3)]))
