"""Export temporal keeper context for manual discovery; no inferred labels."""
import argparse
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--start',type=int,required=True);p.add_argument('--end',type=int,required=True)
p.add_argument('--amateur',action='store_true')
args=p.parse_args()
out=ROOT/'outputs/keeper-training-discovery-20260925'
cap=cv2.VideoCapture('data/local/amateur-game.mp4' if args.amateur else str(ROOT/'data/external/soccertrack-v2/117092-mot/117092.mp4'))
panels=[]
for t in range(args.start,args.end+1):
    cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,im=cap.read();assert ok
    crop=cv2.resize(im,(400,250)) if args.amateur else im[600:850,2750:3150]
    panel=np.zeros((280,400,3),np.uint8);panel[30:]=crop
    cv2.putText(panel,f'{t}s',(8,22),0,.65,(255,255,255),1);panels.append(panel)
cap.release()
for start in range(0,len(panels),12):
    group=panels[start:start+12];group += [np.zeros_like(panels[0])]*((-len(group))%3)
    cv2.imwrite(str(out/f'window-{args.start}-{start}.jpg'),np.vstack([np.hstack(group[i:i+3]) for i in range(0,len(group),3)]))
