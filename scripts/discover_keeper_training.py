"""Read-only source discovery, deliberately outside the keeper diagnostic clip."""
from pathlib import Path
import cv2
import numpy as np
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/keeper-training-discovery-20260925'
SOURCE=ROOT/'data/external/soccertrack-v2/117092-mot/117092.mp4'

def main():
    OUT.mkdir(exist_ok=False)
    cap=cv2.VideoCapture(str(SOURCE));panels=[];times=list(range(60,231,10))
    for t in times:
        cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,im=cap.read();assert ok
        # Fixed overview regions, not asserted player or ball positions.
        crop=im[440:1000,2400:3350]
        panel=np.zeros((380,600,3),np.uint8)
        panel[26:]=cv2.resize(crop,(600,354))
        cv2.putText(panel,f'SOURCE {t}s right goal',(8,20),0,.6,(255,255,255),1)
        panels.append(panel)
        cv2.imwrite(str(OUT/f'full-{t}.jpg'),cv2.resize(im,(1920,953)))
    cap.release()
    for start in (0,9):
        group=panels[start:start+9]
        cv2.imwrite(str(OUT/f'sheet-{start//9}.jpg'),np.vstack([np.hstack(group[i:i+3]) for i in (0,3,6)]))
    _write_json_atomic(OUT/'discovery.json',{'source':str(SOURCE),'times':times,
        'excluded_diagnostic_source_interval_seconds':[36,42], 'labels_created':False})

if __name__=='__main__':main()
