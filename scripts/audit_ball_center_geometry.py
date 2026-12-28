"""Supplement IoU with center error, preserving labels and original success criteria."""
import json
import math
import statistics
from pathlib import Path
import cv2
import numpy as np
from inspect_continuous_ball_changes import tracks
from evaluate_continuous_hard_review import iou
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/ball-geometry-audit-20260925'

def geometry(pred,label):
    distance=math.hypot(pred[0]+pred[2]/2-label[0]-label[2]/2,
                        pred[1]+pred[3]/2-label[1]-label[3]/2)
    return {'iou':iou(pred,label),'center_error_pixels':distance,
            'center_error_label_diagonals':distance/math.hypot(label[2],label[3]),
            'predicted_to_label_area_ratio':pred[2]*pred[3]/(label[2]*label[3])}

def main():
    OUT.mkdir(exist_ok=False)
    path=ROOT/'data/annotations/ball-continuous-france-hard-33-v1/annotations.reviewed.coco.json'
    before=sha256_file(path);data=json.loads(path.read_text())
    boxes={a['image_id']:a['bbox'] for a in data['annotations']}
    labels={im['source_frame_index']:boxes[im['id']] for im in data['images']}
    job=json.loads((ROOT/'outputs/contact-confidence-20260924/tracking-result.json').read_text())['job']
    full={}
    for frame,d in tracks(job).items():
        b=d['bbox'];full[frame]=[b['x1'],b['y1'],b['x2']-b['x1'],b['y2']-b['y1']]
    methods={'full_frame':full}
    zoom=json.loads((ROOT/'outputs/contact-zoom-20260924/report.json').read_text())
    for size in (256,512):
        methods[f'crop_{size}_050']={r['frame']:r['predictions'][0]['bbox'] for r in zoom['rows']
            if r.get('size')==size and r['predictions'] and r['predictions'][0]['confidence']>=.5}
    report={'labels_sha256':before,'labels_changed':False,'summary':{},'rows':[],
        'limitations':'Selected 33 draft-assisted development labels; source match has training exposure. Center proximity is not proof of correct object identity. Missing predictions excluded from distance averages but reported separately. Original IoU gate unchanged.'}
    flags=set()
    for name,predictions in methods.items():
        rows=[]
        for frame,label in labels.items():
            if frame not in predictions:continue
            g=geometry(predictions[frame],label)
            row={'method':name,'frame':frame,'prediction':predictions[frame],'label':label,**g}
            rows.append(row)
            if g['iou']<.5:flags.add(frame)
        distances=[r['center_error_pixels'] for r in rows]
        report['summary'][name]={'predictions':len(rows),'missing':len(labels)-len(rows),
            'iou_matches':sum(r['iou']>=.5 for r in rows),
            'mean_center_error_pixels':statistics.mean(distances),
            'median_center_error_pixels':statistics.median(distances),
            'within_pixels':{str(t):sum(d<=t for d in distances) for t in (2,4,8)},
            'low_iou_within_4px':[r['frame'] for r in rows if r['iou']<.5 and r['center_error_pixels']<=4]}
        report['rows'].extend(rows)
    cap=cv2.VideoCapture(str(ROOT/'data/samples/france-v-usa-unseen-109m48s-20s.mp4'))
    # Unmarked adjacent frames beside separate overlays, using original pixels enlarged 6x.
    for frame in sorted(flags):
        label=labels[frame];cx=round(label[0]+label[2]/2);cy=round(label[1]+label[3]/2)
        x=max(0,min(1232,cx-24));y=max(0,min(672,cy-24));panels=[]
        for f,name,box in [(max(0,frame-3),'before',None),(frame,'original',None),(min(299,frame+3),'after',None),
                           (frame,'saved label',label),(frame,'full frame',full.get(frame)),
                           (frame,'zoom 256',methods['crop_256_050'].get(frame))]:
            cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok
            crop=cv2.resize(im[y:y+48,x:x+48],(288,288),interpolation=cv2.INTER_NEAREST)
            if box:
                bx,by,bw,bh=box
                cv2.rectangle(crop,(round((bx-x)*6),round((by-y)*6)),(round((bx+bw-x)*6),round((by+bh-y)*6)),(255,0,255),1)
            panel=np.zeros((320,288,3),np.uint8);panel[32:]=crop
            cv2.putText(panel,f'{name} f{f}',(4,22),0,.5,(255,255,255),1);panels.append(panel)
        cv2.imwrite(str(OUT/f'frame-{frame}.png'),np.vstack([np.hstack(panels[:3]),np.hstack(panels[3:])]))
    cap.release()
    assert sha256_file(path)==before
    report['flagged_frames']=sorted(flags)
    _write_json_atomic(OUT/'report.json',report)
    print(json.dumps(report['summary'],indent=2));print('flagged',sorted(flags))

if __name__=='__main__':main()
