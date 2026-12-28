"""Freeze a development-selected cutoff and test continuous tracking against saved labels."""
import json
from pathlib import Path
from football_vision.common.config import load_config
from football_vision.pipeline import run_analysis
from football_vision.training.review import _write_json_atomic
from football_vision.training.integrity import sha256_file
from inspect_continuous_ball_changes import tracks
from evaluate_continuous_hard_review import iou

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/contact-confidence-20260924'

def main():
    report=json.loads((OUT/'1280/report.json').read_text())
    eligible=[r for r in report['threshold_sweep'] if r['false_positives']<=1]
    chosen=max(eligible,key=lambda r:(r['true_positives'],-r['false_positives'],r['confidence_threshold']))
    threshold=chosen['confidence_threshold']
    config=json.loads((ROOT/'outputs/continuous-ball-20260923/candidate-continuation-040.json').read_text())
    config['ball_detector'].update(checkpoint_path='models/checkpoints/rfdetr-small-contact-v1/checkpoint_best_total.pth',threshold=threshold,class_thresholds={'0':threshold})
    config['ball_tracking']['minimum_confidence']=threshold
    config['output_root']=str(OUT/'continuous')
    assert threshold<=config['ball_tracking']['high_confidence_start']
    _write_json_atomic(OUT/'continuous-config.json',config)
    _write_json_atomic(OUT/'tracking-status.json',{'status':'running','threshold':threshold,'selection':'max recall with <=1 FP on Chelsea development at 1280'})
    job=run_analysis(ROOT/'data/samples/france-v-usa-unseen-109m48s-20s.mp4',load_config(OUT/'continuous-config.json'))
    selected=tracks(job)
    label_path=ROOT/'data/annotations/ball-continuous-france-hard-33-v1/annotations.reviewed.coco.json'
    data=json.loads(label_path.read_text());boxes={a['image_id']:a['bbox'] for a in data['annotations']}
    correct=[];wrong=[];missing=[]
    for im in data['images']:
        f=im['source_frame_index']
        if f not in selected:missing.append(f);continue
        b=selected[f]['bbox'];box=[b['x1'],b['y1'],b['x2']-b['x1'],b['y2']-b['y1']]
        (correct if iou(box,boxes[im['id']])>=.5 else wrong).append(f)
    _write_json_atomic(OUT/'tracking-result.json',{'job':str(job),'threshold':threshold,'tracked_frames':len(selected),
        'correct_reviewed_frames':correct,'wrong_reviewed_frames':wrong,'missing_reviewed_frames':missing,
        'labels_sha256':sha256_file(label_path),'production_changed':False,
        'limitations':'33 selected development frames, not full-clip accuracy. Source match has training exposure. Threshold selected on repeatedly used Chelsea validation.'})
    _write_json_atomic(OUT/'tracking-status.json',{'status':'completed'})
    print('correct',len(correct),'wrong',len(wrong),'missing',len(missing),'tracked',len(selected))

if __name__=='__main__':main()
