from pathlib import Path
import cv2
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/keeper-training-discovery-20260925'
cap=cv2.VideoCapture('data/local/amateur-game.mp4');fps=cap.get(cv2.CAP_PROP_FPS)
rows=[]
for t in (2367.5,2368,2368.25,2368.5,2368.75,2369,2369.25,2369.5,2370,2370.5,2371):
    f=round(t*fps);cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok
    cv2.imwrite(str(OUT/f'amateur-native-{f}.png'),im)
    cv2.imwrite(str(OUT/f'amateur-hold-{f}.jpg'),cv2.resize(im[400:700,750:1150],(800,600)))
    rows.append({'frame':f,'time':t,'width':im.shape[1],'height':im.shape[0]})
cap.release();_write_json_atomic(OUT/'amateur-hold-frames.json',{'fps':fps,'rows':rows});print(rows)
