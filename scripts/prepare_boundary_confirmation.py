"""Separate one-frame label revision proposal; preserves the original evaluation."""
import copy
import json
import shutil
from pathlib import Path
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore,_write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/annotations/ball-continuous-france-hard-33-v1'
DEST=ROOT/'data/annotations/ball-france-frame274-boundary-v2'

def main():
    if DEST.exists():raise ValueError('Never overwrite reviews')
    path=SOURCE/'annotations.reviewed.coco.json';digest=sha256_file(path)
    data=json.loads(path.read_text())
    im=copy.deepcopy(next(i for i in data['images'] if i['source_frame_index']==274))
    original=next(a for a in data['annotations'] if a['image_id']==im['id'])
    for key in ('review_status','review_source'):im.pop(key,None)
    im['ball_visibility']='unreviewed'
    (DEST/'images').mkdir(parents=True)
    shutil.copy2(SOURCE/'images'/im['file_name'],DEST/'images'/im['file_name'])
    info={k:v for k,v in data['info'].items() if not k.startswith('review') and k not in ('machine_drafts_sha256','machine_draft_comparison','source_annotations_sha256')}
    info.update(annotation_status='unreviewed',description='Boundary correction proposal for frame 274; not yet approved',
        supersedes_annotation_sha256=digest,training_admitted=False)
    _write_json_atomic(DEST/'annotations.coco.json',{'info':info,'images':[im],'annotations':[],
        'categories':data['categories'],'licenses':data.get('licenses',[])})
    _write_json_atomic(DEST/'review-drafts.json',{'schema_version':'1.0','annotation_task':'ball',
        'source_annotations_sha256':sha256_file(DEST/'annotations.coco.json'),
        'author':'assistant_boundary_audit','human_approved':False,
        'method':'Proposed tight visible-ball boundary after source-pixel and neighboring-frame inspection. Model-assisted audit, not blind ground truth.',
        'drafts':{str(im['id']):{'visibility':'visible_partial','bbox':[758.5,335,7,7.5],
            'source_annotation_id':None,'reason':'audit_override_boundary_revision_verify_visible_ball_not_player'}}})
    _write_json_atomic(DEST/'revision-provenance.json',{'original_batch':str(SOURCE),
        'original_labels_sha256':digest,'original_bbox':original['bbox'],'frame':274,
        'proposed_bbox':[758.5,335,7,7.5],'human_approved':False,
        'policy':'Do not replace original labels or rescore until confirmed. Retain old and new score versions. Never admit this diagnostic frame to training.'})
    session=BallAnnotationReviewStore(DEST).session_payload()
    assert session['progress']['total']==1 and session['progress']['reviewed']==0
    assert sha256_file(path)==digest
    print(session['progress'])

if __name__=='__main__':main()
