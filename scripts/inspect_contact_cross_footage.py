"""Show boxes removed by stricter confidence, without claiming they are errors."""
import json
from pathlib import Path
import cv2
import numpy as np
from inspect_continuous_ball_changes import tracks
from check_cross_footage_contact import OUT


def main():
    cases = json.loads((OUT/'results.json').read_text())['cases']
    for match in ('night','amateur'):
        if f'{match}-0.55' not in cases:
            continue
        low = tracks(cases[f'{match}-0.40']['job'])
        high = tracks(cases[f'{match}-0.55']['job'])
        changed = sorted(set(low)^set(high))
        differences = set(changed)
        audit = sorted(set(low)|set(high))
        changed = sorted(set(changed + audit[::max(1,len(audit)//12)]))
        if not changed:
            print(match,'no coverage differences'); continue
        manifest = json.loads((Path(cases[f'{match}-0.40']['job'])/'manifest.json').read_text())
        cap = cv2.VideoCapture(manifest['source_video'])
        panels = []
        for frame in changed:
            cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
            ok,im = cap.read(); assert ok
            b = low.get(frame,high.get(frame))['bbox']
            cx = round((b['x1']+b['x2'])/2); cy = round((b['y1']+b['y2'])/2)
            x = max(0,min(im.shape[1]-120,cx-60)); y = max(0,min(im.shape[0]-120,cy-60))
            crop = im[y:y+120,x:x+120].copy()
            cv2.rectangle(crop,(round(b['x1'])-x-2,round(b['y1'])-y-2),
                          (round(b['x2'])-x+2,round(b['y2'])-y+2),(255,0,255),1)
            panel = np.zeros((270,240,3),np.uint8); panel[30:]=cv2.resize(crop,(240,240))
            label = ('removed' if frame in low else 'added') if frame in differences else 'spot check'
            cv2.putText(panel,f'{frame} {label}',(4,20),0,.5,(255,255,255),1)
            panels.append(panel)
        cap.release()
        for start in range(0,len(panels),16):
            chunk = panels[start:start+16]
            chunk += [np.zeros_like(panels[0])]*((-len(chunk))%4)
            cv2.imwrite(str(OUT/f'{match}-differences-{start//16+1}.jpg'),
                        np.vstack([np.hstack(chunk[k:k+4]) for k in range(0,len(chunk),4)]))
        print(match,'changed frames',changed)


if __name__=='__main__':
    main()
