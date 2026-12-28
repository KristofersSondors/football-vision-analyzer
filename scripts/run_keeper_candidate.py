"""Train candidate, compare general validation, then frozen held-ball diagnostic."""
import json
import argparse
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np
from football_vision.common.config import load_config
from football_vision.detection import create_detector
from football_vision.training.integrity import _verify_review_export,sha256_file
from football_vision.training.review import _write_json_atomic
from train_compare_ball_candidate import run
from score_keeper_hand_review import score

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/training-experiments/keeper-v1'
STATUS=ROOT/'outputs/training-experiments/keeper-v1-workflow.json'
LABELS=ROOT/'data/annotations/ball-keeper-hands-diagnostic-8-v1/annotations.reviewed.coco.json'
CONFIG=ROOT/'configs/training/rfdetr-small-keeper-v1.json'

def main():
    global OUT, STATUS, CONFIG
    parser=argparse.ArgumentParser()
    parser.add_argument('--version',choices=['v1','v2','v3'],default='v1')
    args=parser.parse_args()
    OUT=ROOT/f'outputs/training-experiments/keeper-{args.version}'
    STATUS=ROOT/f'outputs/training-experiments/keeper-{args.version}-workflow.json'
    CONFIG=ROOT/f'configs/training/rfdetr-small-keeper-{args.version}.json'
    if STATUS.exists() or OUT.exists():raise ValueError('Never overwrite an experiment')
    _verify_review_export(LABELS);digest=sha256_file(LABELS)
    config_digest=sha256_file(CONFIG)
    old=json.loads((ROOT/'outputs/keeper-hand-detail-20260925/reviewed-comparison.json').read_text())
    assert digest==old['labels_sha256']
    state={'status':'running','phase':'general-training-and-evaluation',
        'keeper_labels_sha256':digest,'config_sha256':config_digest,'production_changed':False}
    _write_json_atomic(STATUS,state)
    try:
        run(CONFIG,ROOT/'configs/chelsea-trained-ball-v3-validation.json',OUT)
        state['phase']='keeper-diagnostic';_write_json_atomic(STATUS,state)
        assert sha256_file(LABELS)==digest and sha256_file(CONFIG)==config_digest
        data=json.loads(LABELS.read_text());byid={a['image_id']:a['bbox'] for a in data['annotations']}
        labels={im['source_frame_index']:byid[im['id']] for im in data['images']}
        checkpoint=ROOT/f'models/checkpoints/rfdetr-small-keeper-{args.version}/checkpoint_best_total.pth'
        cfg=load_config(ROOT/'outputs/zoom-cross-video-20260925/night.json').ball_detector
        cfg=replace(cfg,checkpoint_path=str(checkpoint),inference_resolution=896,
                    threshold=.3,class_thresholds={0:.3},tiled_class_ids=[])
        detector=create_detector(cfg);rows={}
        for im in data['images']:
            f=im['source_frame_index'];image=cv2.imread(str(LABELS.parent/'images'/im['file_name']))
            assert image is not None
            ds=detector.detect(image[550:806,2770:3026],frame_index=f,timestamp_seconds=f/25)
            proposals=[{'bbox':[d.bbox.x1+2770,d.bbox.y1+550,d.bbox.width,d.bbox.height],
                        'confidence':d.confidence} for d in ds]
            ids=cv2.dnn.NMSBoxes([p['bbox'] for p in proposals],[p['confidence'] for p in proposals],.3,.3) if proposals else []
            rows[f]=[proposals[int(i)] for i in np.asarray(ids).reshape(-1)]
        comparison={str(t):{'parent':old['cases'][f'keeper256-{t}'],
                            'candidate':score(rows,labels,t)} for t in (.3,.5,.74)}
        assert sha256_file(LABELS)==digest
        _write_json_atomic(OUT/'keeper-comparison.json',{'labels_sha256':digest,
            'candidate_sha256':sha256_file(checkpoint),'predictions':rows,'comparison':comparison,
            'production_changed':False,'limitations':'Eight selected correlated development frames from a previously trained match. Candidate detections, not full tracking. No independent generalization claim.'})
        state.update(status='completed',phase='all-comparisons-complete')
    except BaseException as exc:
        state.update(status='failed',error=str(exc));raise
    finally:_write_json_atomic(STATUS,state)

if __name__=='__main__':main()
