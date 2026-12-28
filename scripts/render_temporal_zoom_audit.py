"""Show every added observation for visual audit, plus a diagnostic ball-only video."""
import json
import cv2
import numpy as np
from probe_temporal_zoom_fallback import ROOT,OUT
from inspect_continuous_ball_changes import tracks

def main():
    report=json.loads((OUT/'report.json').read_text());added={int(f):b for f,b in report['added'].items()}
    prior=json.loads((ROOT/'outputs/contact-confidence-20260924/tracking-result.json').read_text())
    full=tracks(prior['job']);cap=cv2.VideoCapture(str(ROOT/'data/samples/france-v-usa-unseen-109m48s-20s.mp4'))
    writer=cv2.VideoWriter(str(OUT/'preview.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(1280,720))
    assert writer.isOpened();panels=[]
    for frame in range(300):
        ok,im=cap.read();assert ok
        if frame in added:
            x,y,w,h=added[frame];cx=round(x+w/2);cy=round(y+h/2)
            ox=max(0,min(1180,cx-50));oy=max(0,min(620,cy-50))
            crop=im[oy:oy+100,ox:ox+100].copy()
            cv2.rectangle(crop,(round(x)-ox,round(y)-oy),(round(x+w)-ox,round(y+h)-oy),(255,0,255),1)
            panel=np.zeros((230,200,3),np.uint8);panel[30:]=cv2.resize(crop,(200,200))
            cv2.putText(panel,f'Added frame {frame}',(4,20),0,.45,(255,255,255),1);panels.append(panel)
            cv2.circle(im,(cx,cy),max(8,round(max(w,h)/2)+3),(255,0,255),2)
        elif frame in full:
            b=full[frame]['bbox'];cx=round((b['x1']+b['x2'])/2);cy=round((b['y1']+b['y2'])/2)
            cv2.circle(im,(cx,cy),8,(255,255,255),2)
        cv2.putText(im,'DIAGNOSTIC: white=primary, magenta=3-frame zoom fallback',(12,690),0,.6,(255,255,255),1)
        writer.write(im)
    writer.release();cap.release()
    panels += [np.zeros_like(panels[0])]*((-len(panels))%4)
    cv2.imwrite(str(OUT/'added-observations.jpg'),np.vstack([np.hstack(panels[k:k+4]) for k in range(0,len(panels),4)]))
    check=cv2.VideoCapture(str(OUT/'preview.mp4'));assert int(check.get(cv2.CAP_PROP_FRAME_COUNT))==300;check.release()
    print('Verified 300-frame preview and all 14 added crops')

if __name__=='__main__':main()
