"""Separate 250-frame candidate run and training-fit comparison; never deploy."""
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from football_vision.common.config import load_config
from football_vision.pipeline import run_analysis
from football_vision.training.integrity import _verify_review_export, sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/tracking-experiments/human-crops-clip-v1'
BASE = ROOT/'outputs/soccertrack-117092-low-floor/20260907T102508Z-a6e2d315b6'
LABELS = ROOT/'data/annotations/soccertrack-ball-boot-assisted-v1/annotations.reviewed.coco.json'
AUDIT = ROOT/'outputs/reports/ball-boot-human-correction-audit-v1/visual-findings.json'
WEIGHTS = ROOT/'models/checkpoints/rfdetr-small-football-human-crops-v1/checkpoint_best_total.pth'
SOURCE = ROOT/'data/external/soccertrack-v2/117092-mot/117092.mp4'
SOURCE_SHA = 'a6e2d315b64a65bd659f3fd09c968bbc73563d122e6a9946c23175912d95ad44'


def iou(box, target):
    x,y,w,h = target
    intersection = max(0,min(box['x2'],x+w)-max(box['x1'],x))*max(0,min(box['y2'],y+h)-max(box['y1'],y))
    union = (box['x2']-box['x1'])*(box['y2']-box['y1'])+w*h-intersection
    return intersection/union if union>0 else 0


def score(job, truth):
    manifest = json.loads((job/'manifest.json').read_text())
    if manifest['status']!='succeeded' or manifest['source_sha256']!=SOURCE_SHA:
        raise ValueError('Incomplete or wrong-source job')
    if manifest.get('kind')=='guided-ball-replay' or manifest['configuration'].get('ball_controls'):
        raise ValueError('Guided tracking is not allowed')
    if manifest['counters']['processed_frames']!=250:
        raise ValueError('Expected exactly 250 processed frames')
    by_frame = {}
    for line in (job/'detections.jsonl').read_text().splitlines():
        d = json.loads(line)
        if d['label']=='ball' and d['track_id'] is not None and d['field_filter_accepted'] and d['participant_status']!='off_field':
            by_frame.setdefault(d['frame_index'],[]).append(d)
    rows = []
    for frame, box in truth.items():
        predictions = by_frame.get(frame,[])
        overlap = max((iou(p['bbox'],box) for p in predictions),default=0)
        rows.append({'frame':frame,'best_iou':overlap,'matched':overlap>=.5,
                     'emitted_boxes':len(predictions),
                     'wrong_boxes':len(predictions)-int(overlap>=.5)})
    return {'job':str(job),'records_sha256':sha256_file(job/'detections.jsonl'),
            'scored_visible_frames':len(rows),'matched_frames':sum(r['matched'] for r in rows),
            'missed_frames':sum(not r['matched'] for r in rows),
            'wrong_boxes_on_scored_frames':sum(r['wrong_boxes'] for r in rows),
            'marker_frames_over_all_250_not_accuracy':len(by_frame),'frames':rows}


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    state = {'status':'running','phase':'preflight','production_model_changed':False,
             'started_at':datetime.now(UTC).isoformat()}
    def save():
        temporary = OUT/'status.tmp'
        temporary.write_text(json.dumps(state,indent=2)+'\n')
        temporary.replace(OUT/'status.json')
    save()
    try:
        _verify_review_export(LABELS)
        audit = json.loads(AUDIT.read_text())
        digest = sha256_file(LABELS)
        audit_digest = sha256_file(AUDIT)
        if digest!=audit['reviewed_labels_sha256'] or sha256_file(SOURCE)!=SOURCE_SHA:
            raise ValueError('Stale source/audit')
        if sha256_file(WEIGHTS)!='1971a79779397f37cad2de9c5f19821c78adccb986a72e7f0703998c57e10219':
            raise ValueError('Candidate weights changed')
        data = json.loads(LABELS.read_text())
        boxes = {a['image_id']:a['bbox'] for a in data['annotations']}
        excluded = set(audit['identity_recheck_frames']+audit['tightness_recheck_frames'])
        truth = {i['source_frame_index']:boxes[i['id']] for i in data['images']
                 if i['id'] in boxes and i['source_frame_index'] not in excluded}
        if len(truth)!=120:
            raise ValueError('Expected 120 audited positive frames')
        baseline = score(BASE,truth)
        config = load_config(ROOT/'configs/soccertrack-117092-low-floor.json')
        config = replace(config,output_root=str(OUT/'jobs'),
                         ball_detector=replace(config.ball_detector,checkpoint_path=str(WEIGHTS)))
        state.update(phase='candidate-inference',baseline=baseline,labels_sha256=digest)
        save()
        job = run_analysis(SOURCE,config)
        _verify_review_export(LABELS)
        if sha256_file(LABELS)!=digest or sha256_file(AUDIT)!=audit_digest:
            raise ValueError('Labels or audit changed during inference')
        candidate = score(job,truth)
        report = {'baseline':baseline,'candidate':candidate,'iou_threshold':.5,
                  'labels_sha256':digest,'audit_sha256':audit_digest,
                  'production_model_changed':False,
                  'limitations':'Training-fit diagnostic on 120 selected positive frames from this training match, not unseen-match validation. Other 130 frames lack audited scoring labels. Marker count is not accuracy. No post-hoc threshold tuning or gap recovery added.'}
        (OUT/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
        state.update(status='completed',phase='comparison-complete',candidate_job=str(job),
                     completed_at=datetime.now(UTC).isoformat())
    except BaseException as exc:
        state.update(status='failed',error=str(exc))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
