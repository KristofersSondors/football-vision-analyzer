"""Sparse discovery only; no inferred missing-ball labels."""
from pathlib import Path
import cv2
import numpy as np
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/contact-discovery-20260926'
SOURCES={
 'amateur':('data/local/amateur-game.mp4',list(range(3000,4801,60))),
 'france':('data/local/tactical-match.mp4',list(range(600,2401,60)))}

def main():
    OUT.mkdir(exist_ok=False)
    inventory={}
    for name,(source,times) in SOURCES.items():
        cap=cv2.VideoCapture(source);assert cap.isOpened(),source
        fps=cap.get(cv2.CAP_PROP_FPS);panels=[];valid=[]
        for t in times:
            f=round(t*fps);cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read()
            if not ok:break
            panel=np.zeros((296,480,3),np.uint8);panel[26:]=cv2.resize(im,(480,270))
            cv2.putText(panel,f'{name} {t}s',(8,20),0,.6,(255,255,255),1)
            panels.append(panel);valid.append({'time':t,'frame':f})
            cv2.imwrite(str(OUT/f'{name}-{t}.jpg'),im)
        cap.release()
        for start in range(0,len(panels),12):
            group=panels[start:start+12];group += [np.zeros_like(panels[0])]*((-len(group))%3)
            cv2.imwrite(str(OUT/f'{name}-sheet-{start//12}.jpg'),np.vstack([np.hstack(group[i:i+3]) for i in range(0,len(group),3)]))
        inventory[name]={'source':source,'fps':fps,'samples':valid}
        print(name,len(valid),flush=True)
    _write_json_atomic(OUT/'inventory.json',inventory)

if __name__=='__main__':main()
