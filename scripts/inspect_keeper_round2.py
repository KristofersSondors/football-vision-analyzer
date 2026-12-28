import json
from pathlib import Path
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/keeper-round2-discovery'
def main():
    meta=json.loads((OUT/'inventory.json').read_text());cap=cv2.VideoCapture(meta['source'])
    for start,end in [(6449,6458),(5641,5650)]:
        panels=[]
        times = [6448,6448.5,6449,6449.5,6450,6450.5] if start==6449 else [5647,5647.5,5648,5648.25,5648.5,5649]
        for t in times:
            cap.set(cv2.CAP_PROP_POS_FRAMES,round(t*meta['fps']));ok,im=cap.read();assert ok
            cv2.imwrite(str(OUT/f'event-{t}.png'),im)
            x,y,w,h = (650,400,550,350) if start==6449 else (1100,400,600,300)
            cv2.imwrite(str(OUT/f'crop-{t}.png'),im[y:y+h,x:x+w])
            panel=np.zeros((296,480,3),np.uint8);panel[26:]=cv2.resize(im,(480,270))
            cv2.putText(panel,str(t),(8,20),0,.6,(255,255,255),1);panels.append(panel)
        cv2.imwrite(str(OUT/f'event-sheet-{start}.jpg'),np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]))
    cap.release()
if __name__=='__main__':main()
