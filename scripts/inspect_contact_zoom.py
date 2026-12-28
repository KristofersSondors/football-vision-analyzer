import json
import cv2
import numpy as np
from probe_contact_zoom import ROOT,OUT

def main():
    report=json.loads((OUT/'report.json').read_text())
    cap=cv2.VideoCapture(str(ROOT/'data/samples/france-v-usa-unseen-109m48s-20s.mp4'))
    panels=[]
    for row in report['rows']:
        if row['frame'] not in (274,281) or not row.get('predictions'):continue
        cap.set(cv2.CAP_PROP_POS_FRAMES,row['frame']);ok,im=cap.read();assert ok
        p=row['predictions'][0];x,y,w,h=p['bbox'];cx=round(x+w/2);cy=round(y+h/2)
        ox=max(0,min(1120,cx-80));oy=max(0,min(560,cy-80))
        crop=im[oy:oy+160,ox:ox+160].copy()
        cv2.rectangle(crop,(round(x)-ox,round(y)-oy),(round(x+w)-ox,round(y+h)-oy),(255,0,255),1)
        panel=np.zeros((360,320,3),np.uint8);panel[40:]=cv2.resize(crop,(320,320))
        cv2.putText(panel,f"f{row['frame']} crop{row['size']} IoU {p['iou']:.2f}",(4,24),0,.5,(255,255,255),1)
        panels.append(panel)
    cap.release()
    cv2.imwrite(str(OUT/'error-inspection.jpg'),np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))
if __name__=='__main__':main()
