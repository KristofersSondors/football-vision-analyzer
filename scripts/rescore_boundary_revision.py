"""Score all cached tracking/crop cases with a versioned human-approved label override."""
import json
from pathlib import Path
from inspect_continuous_ball_changes import tracks
from evaluate_continuous_hard_review import iou
from football_vision.training.integrity import _verify_review_export,sha256_file
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/ball-geometry-audit-20260925'

def score(predictions,labels):
    correct=[];wrong=[];missing=[]
    for f,box in labels.items():
        if f not in predictions:missing.append(f)
        elif iou(predictions[f],box)>=.5:correct.append(f)
        else:wrong.append(f)
    return {'correct':len(correct),'misplaced':len(wrong),'missing':len(missing),
            'correct_frames':correct,'misplaced_frames':wrong,'missing_frames':missing}

def main():
    original=ROOT/'data/annotations/ball-continuous-france-hard-33-v1/annotations.reviewed.coco.json'
    revision=ROOT/'data/annotations/ball-france-frame274-boundary-v2/annotations.reviewed.coco.json'
    _verify_review_export(original);_verify_review_export(revision)
    original_hash=sha256_file(original);revision_hash=sha256_file(revision)
    provenance=json.loads((revision.parent/'revision-provenance.json').read_text())
    assert provenance['original_labels_sha256']==original_hash
    data=json.loads(original.read_text());changed=json.loads(revision.read_text())
    by_id={a['image_id']:a['bbox'] for a in data['annotations']}
    old={im['source_frame_index']:by_id[im['id']] for im in data['images']}
    assert len(changed['images'])==len(changed['annotations'])==1
    assert changed['images'][0]['source_frame_index']==274
    new=dict(old);new[274]=changed['annotations'][0]['bbox']
    cases={}
    comparison=json.loads((ROOT/'outputs/continuous-ball-20260923/comparison.json').read_text())
    jobs={name:r['job'] for name,r in comparison['results'].items()}
    jobs['contact-full-frame']=json.loads((ROOT/'outputs/contact-confidence-20260924/tracking-result.json').read_text())['job']
    for name,job in jobs.items():
        predictions={}
        for f,d in tracks(job).items():
            b=d['bbox'];predictions[f]=[b['x1'],b['y1'],b['x2']-b['x1'],b['y2']-b['y1']]
        cases[name]=predictions
    zoom=json.loads((ROOT/'outputs/contact-zoom-20260924/report.json').read_text())
    for size in (256,512):
        for threshold in (.3,.5,.74):
            cases[f'crop-{size}-{threshold}']={r['frame']:r['predictions'][0]['bbox'] for r in zoom['rows']
                if r.get('size')==size and r['predictions'] and r['predictions'][0]['confidence']>=threshold}
    result={'original_labels_sha256':original_hash,'revision_labels_sha256':revision_hash,
            'override':{'frame':274,'old_bbox':old[274],'new_bbox':new[274]},'cases':{},
            'production_changed':False,'training_labels_changed':False,
            'limitations':'One model-assisted boundary revision confirmed by user; selected 33 development frames, not independent accuracy. All predictions unchanged. Crop detections are not integrated tracking.'}
    for name,p in cases.items():
        result['cases'][name]={'original':score(p,old),'revised':score(p,new)}
        print(name,{k:v for k,v in result['cases'][name]['revised'].items() if not k.endswith('_frames')})
    assert sha256_file(original)==original_hash and sha256_file(revision)==revision_hash
    output=OUT/'boundary-revision-rescore.json'
    if output.exists():raise ValueError('Never overwrite a versioned evaluation')
    _write_json_atomic(output,result)

if __name__=='__main__':main()
