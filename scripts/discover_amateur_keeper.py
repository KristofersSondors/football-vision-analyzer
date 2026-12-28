"""Sparse visual source discovery; no training or annotation mutation."""
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/keeper-training-discovery-20260925'
cap=cv2.VideoCapture('data/local/amateur-game.mp4');panels=[]
for t in range(600,2401,30):
    cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,im=cap.read()
    if not ok:break
    view=cv2.resize(im,(480,270));panel=np.zeros((296,480,3),np.uint8);panel[26:]=view
    cv2.putText(panel,f'amateur {t}s',(8,20),0,.6,(255,255,255),1);panels.append(panel)
cap.release()
for start in range(0,len(panels),15):
    group=panels[start:start+15];group += [np.zeros_like(panels[0])]*((-len(group))%3)
    cv2.imwrite(str(OUT/f'amateur-overview-{start//15}.jpg'),np.vstack([np.hstack(group[i:i+3]) for i in range(0,len(group),3)]))
print('sampled frames',len(panels))
