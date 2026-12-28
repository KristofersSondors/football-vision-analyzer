"""Identify fixed-threshold regressions from cached detections, not training labels."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def iou(a,b):
    x=max(a[0],b[0]);y=max(a[1],b[1]);r=min(a[0]+a[2],b[0]+b[2]);d=min(a[1]+a[3],b[1]+b[3])
    intersection=max(0,r-x)*max(0,d-y)
    return intersection/(a[2]*a[3]+b[2]*b[3]-intersection)
def main():
    exp=ROOT/'outputs/training-experiments/keeper-v2'
    labels=json.loads((ROOT/'data/processed/football-ball-keeper-v2/valid/_annotations.coco.json').read_text())
    preds={s:json.loads((exp/s/'predictions.coco.json').read_text()) for s in ('baseline','candidate')}
    losses=[];gains=[]
    for a in labels['annotations']:
        candidates={s:[p for p in ps if p['image_id']==a['image_id'] and p['score']>=.74] for s,ps in preds.items()}
        matched={s:any(iou(a['bbox'],p['bbox'])>=.5 for p in ps) for s,ps in candidates.items()}
        if matched['baseline']!=matched['candidate']:
            row=dict(image_id=a['image_id'],label=a['bbox'],predictions=candidates)
            (losses if matched['baseline'] else gains).append(row)
    report=dict(lost_matches=losses,gained_matches=gains,
        limitation='Cached detections are threshold-filtered. An absent candidate could be a confidence drop; cannot conclude visual forgetting or causality without low-threshold inference.')
    (exp/'loss-audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
