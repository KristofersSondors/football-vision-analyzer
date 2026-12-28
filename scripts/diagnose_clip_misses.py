"""Separate detector, localization and selection failures on audited training frames."""
import json
import math
from collections import Counter
from pathlib import Path

from run_human_crop_clip_comparison import iou

from football_vision.training.integrity import _verify_review_export, sha256_file

ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT/'outputs/tracking-experiments/human-crops-clip-v1/jobs/20260908T204312Z-a6e2d315b6'
LABELS = ROOT/'data/annotations/soccertrack-ball-boot-assisted-v1/annotations.reviewed.coco.json'
AUDIT = ROOT/'outputs/reports/ball-boot-human-correction-audit-v1/visual-findings.json'
OUT = ROOT/'outputs/reports/human-crops-miss-diagnosis-v1.json'


def distance(d, box):
    b = d['bbox']
    return math.hypot((b['x1']+b['x2'])/2-box[0]-box[2]/2,
                      (b['y1']+b['y2'])/2-box[1]-box[3]/2)


def classify(candidates, box, tracked_match):
    if tracked_match:
        return 'tracked_match'
    matches = [d for d in candidates if iou(d['bbox'],box)>=.5]
    if matches:
        score = max(d['confidence'] for d in matches)
        return ('available_above_start_but_not_selected' if score>=.74 else
                'available_continuation_only' if score>=.3 else 'available_below_tracking_floor')
    if any(distance(d,box)<=max(8,math.hypot(box[2],box[3])) for d in candidates):
        return 'nearby_candidate_localization_or_wrong_object'
    return 'no_nearby_candidate_at_saved_detector_floor'


def main():
    _verify_review_export(LABELS)
    audit = json.loads(AUDIT.read_text())
    if sha256_file(LABELS)!=audit['reviewed_labels_sha256']:
        raise ValueError('Stale audit')
    manifest = json.loads((JOB/'manifest.json').read_text())
    raw_path = JOB/'raw-detections.jsonl'
    if sha256_file(raw_path)!=manifest['summaries']['raw_detections_sha256']:
        raise ValueError('Raw records changed')
    data = json.loads(LABELS.read_text())
    boxes = {a['image_id']:a['bbox'] for a in data['annotations']}
    excluded = set(audit['identity_recheck_frames']+audit['tightness_recheck_frames'])
    truth = {i['source_frame_index']:(boxes[i['id']],i['ball_visibility']) for i in data['images']
             if i['id'] in boxes and i['source_frame_index'] not in excluded}
    raw = {r['frame_index']:[d for d in r['detections'] if d['label']=='ball']
           for r in map(json.loads,raw_path.read_text().splitlines())}
    tracked = {}
    for d in map(json.loads,(JOB/'detections.jsonl').read_text().splitlines()):
        if d['label']=='ball' and d['track_id'] is not None and d['field_filter_accepted'] and d['participant_status']!='off_field':
            tracked.setdefault(d['frame_index'],[]).append(d)
    rows = []
    for frame,(box,visibility) in truth.items():
        candidates = raw[frame]
        emitted = tracked.get(frame,[])
        matched = any(iou(d['bbox'],box)>=.5 for d in emitted)
        nearby = [d for d in candidates if distance(d,box)<=max(8,math.hypot(box[2],box[3]))]
        rows.append({'frame':frame,'visibility':visibility,'box':box,
                     'category':classify(candidates,box,matched),
                     'best_raw_iou':max((iou(d['bbox'],box) for d in candidates),default=0),
                     'matching_raw_scores':[d['confidence'] for d in candidates if iou(d['bbox'],box)>=.5],
                     'nearby_candidates':nearby,'tracked':emitted})
    report = {'job':str(JOB),'labels_sha256':sha256_file(LABELS),
              'raw_sha256':sha256_file(raw_path),'audit_sha256':sha256_file(AUDIT),
              'counts':dict(Counter(r['category'] for r in rows)),
              'by_visibility':{v:dict(Counter(r['category'] for r in rows if r['visibility']==v))
                               for v in sorted({r['visibility'] for r in rows})},
              'limitations':'120 audited positive training frames only. Raw availability is before NMS/filters; not proof association alone caused loss. Nearby candidate is not necessarily the ball. Saved detector floor 0.15; unseen lower scores unknown.',
              'frames':rows}
    with OUT.open('x') as handle:
        json.dump(report,handle,indent=2)
    print(json.dumps({k:report[k] for k in ('counts','by_visibility')},indent=2))


if __name__ == '__main__':
    main()
