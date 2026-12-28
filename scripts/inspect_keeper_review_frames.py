from pathlib import Path
import cv2

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/keeper-hand-detail-20260925'
cap=cv2.VideoCapture(str(ROOT/'outputs/zoom-cross-video-20260925/night-active-36s.mkv'))
for f in (40,50,60,70,80,100,120,140):
    cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok
    crop=im[620:720,2770:3026]
    zoom=cv2.resize(crop,(1024,400),interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(OUT/f'hand-pixels-{f}.png'),zoom)
cap.release()
