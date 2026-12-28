"""Score frozen cached proposals against the completed held-ball review."""
import json
import math
from pathlib import Path
from football_vision.training.integrity import _verify_review_export, sha256_file
from football_vision.training.review import _write_json_atomic
from evaluate_continuous_hard_review import iou

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/keeper-hand-detail-20260925/reviewed-comparison.json'

def center(b):return b[0]+b[2]/2,b[1]+b[3]/2

def score(rows,labels,threshold):
    details=[];tp=fp=fn=0
    for f,box in labels.items():
        ds=sorted([p for p in rows.get(f,[]) if p['confidence']>=threshold],
                  key=lambda p:p['confidence'],reverse=True)
        matched=any(iou(p['bbox'],box)>=.5 for p in ds)
        tp+=int(matched);fn+=int(not matched);fp+=len(ds)-int(matched)
        top=ds[0] if ds else None
        details.append({'frame':f,'label':box,'proposal_count':len(ds),'any_match_iou50':matched,
            'top_box':top['bbox'] if top else None,
            'top_iou':iou(top['bbox'],box) if top else None,
            'top_center_error_pixels':math.dist(center(top['bbox']),center(box)) if top else None})
    return {'true_positive':tp,'false_positive':fp,'false_negative':fn,'frames':details}

def main():
    if OUT.exists():raise ValueError('Preserve versioned evaluation')
    path=ROOT/'data/annotations/ball-keeper-hands-diagnostic-8-v1/annotations.reviewed.coco.json'
    _verify_review_export(path);digest=sha256_file(path);data=json.loads(path.read_text())
    boxes={a['image_id']:a['bbox'] for a in data['annotations']}
    assert len(data['images'])==len(boxes)==8
    labels={im['source_frame_index']:boxes[im['id']] for im in data['images']}
    cases={}
    for name,source in [('field512','outputs/night-field-acquisition-20260925/report.json'),
                        ('keeper256','outputs/keeper-hand-detail-20260925/report.json')]:
        report=json.loads((ROOT/source).read_text())
        rows={r['frame']:r['proposals'] for r in report['frames']}
        for threshold in (.3,.5,.74):cases[f'{name}-{threshold}']=score(rows,labels,threshold)
    assert sha256_file(path)==digest
    _write_json_atomic(OUT,{'labels_sha256':digest,'label_count':8,'cases':cases,
        'production_changed':False,'training_admitted':False,
        'limitations':'Selected correlated development frames, seven accepted assistant drafts and one manual box. IoU-sensitive tiny partial objects. Candidate detection evaluation, not integrated tracking. No use of ground truth to choose proposals.'})
    for name,result in cases.items():print(name,{k:v for k,v in result.items() if k!='frames'})

if __name__=='__main__':main()
