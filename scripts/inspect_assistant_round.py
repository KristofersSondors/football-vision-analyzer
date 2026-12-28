"""Native source crops for assistant visual review, no inferred labels."""
import json
from pathlib import Path
import cv2
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/assistant-label-round-20260928'
EVENTS={5130:[550,400,650,350],6330:[750,400,600,350],6030:[500,300,700,450]}
def main():
    OUT.mkdir(exist_ok=False)
    source='data/local/amateur-game.mp4';cap=cv2.VideoCapture(source)
    fps=cap.get(cv2.CAP_PROP_FPS);rows=[]
    for event,crop in EVENTS.items():
        for offset in (-.25,0,.25):
            t=event+offset;f=round(t*fps);cap.set(cv2.CAP_PROP_POS_FRAMES,f)
            ok,im=cap.read();assert ok
            x,y,w,h=crop;name=f'{t:g}'
            cv2.imwrite(str(OUT/f'{name}-native.png'),im)
            cv2.imwrite(str(OUT/f'{name}-crop.png'),im[y:y+h,x:x+w])
            rows.append(dict(name=name,frame=f,time=f/fps,event=event,crop=crop))
    cap.release();(OUT/'inventory.json').write_text(json.dumps(dict(source=source,fps=fps,rows=rows),indent=2))
if __name__=='__main__':main()
