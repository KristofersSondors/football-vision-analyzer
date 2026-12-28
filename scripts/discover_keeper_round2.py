"""Discover additional second-half keeper events without assigning labels."""
from pathlib import Path
import json
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/keeper-round2-discovery'
SOURCE='data/local/amateur-game.mp4'

def main():
    OUT.mkdir(exist_ok=False)
    cap=cv2.VideoCapture(SOURCE);assert cap.isOpened()
    fps=cap.get(cv2.CAP_PROP_FPS);panels=[];frames=[]
    for t in range(4800,6601,30):
        f=round(t*fps);cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read()
        if not ok:break
        cv2.imwrite(str(OUT/f'{t}.jpg'),im)
        panel=np.zeros((296,480,3),np.uint8);panel[26:]=cv2.resize(im,(480,270))
        cv2.putText(panel,str(t),(8,20),0,.6,(255,255,255),1)
        panels.append(panel);frames.append(dict(time=t,frame=f))
    cap.release()
    for start in range(0,len(panels),12):
        group=panels[start:start+12];group += [np.zeros_like(panels[0])]*((-len(group))%3)
        cv2.imwrite(str(OUT/f'sheet-{start//12}.jpg'),np.vstack([np.hstack(group[i:i+3]) for i in range(0,len(group),3)]))
    (OUT/'inventory.json').write_text(json.dumps(dict(source=SOURCE,fps=fps,frames=frames),indent=2))
    print(len(frames))

if __name__=='__main__':main()
