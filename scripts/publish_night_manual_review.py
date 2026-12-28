"""Fork manual visual drafts while preserving current human reviews exactly."""
import copy
import json
import shutil
from pathlib import Path

from night_visual_boxes import decisions
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/annotations/ball-fresh-soccertrack-100-v1'
DEST=ROOT/'data/annotations/ball-fresh-soccertrack-100-manual-v2'

def main():
    if DEST.exists():
        raise ValueError('Never overwrite an existing review batch')
    original=BallAnnotationReviewStore(SOURCE)
    with original._transaction():
        source_state_hash=sha256_file(original.state_path)
        reviews=copy.deepcopy(original._state['reviews'])
        DEST.mkdir()
        shutil.copy2(SOURCE/'annotations.coco.json',DEST/'annotations.coco.json')
        shutil.copytree(SOURCE/'images',DEST/'images')
        data=json.loads((DEST/'annotations.coco.json').read_text())
        for im in data['images']:
            assert sha256_file(SOURCE/'images'/im['file_name']) == sha256_file(DEST/'images'/im['file_name'])
        drafts={k:v for k,v in decisions().items() if k not in reviews}
        _write_json_atomic(DEST/'review-drafts.json',{
            'schema_version':'1.0','annotation_task':'ball',
            'source_annotations_sha256':sha256_file(DEST/'annotations.coco.json'),
            'author':'assistant_manual_full_frame_and_temporal_inspection',
            'human_approved':False,
            'method':'Inspected all 100 frames in action-context sequences, enlarged source-pixel crops, four-second video context around difficult bursts, and every drafted box in close-up. Uncertain frames intentionally unboxed, never automatically absent.',
            'drafts':drafts,
        })
        store=BallAnnotationReviewStore(DEST)
        store._state['reviews']=reviews
        store._state['assistant_fork_provenance']={
            'parent':str(SOURCE),'parent_state_sha256':source_state_hash,
            'human_reviews_preserved':len(reviews)}
        _write_json_atomic(store.state_path,store._state)
        session=BallAnnotationReviewStore(DEST).session_payload()
        assert len(session['items'])==100
        assert session['progress']['reviewed']==len(reviews)
        assert BallAnnotationReviewStore(DEST)._state['reviews']==reviews
        assert sha256_file(original.state_path)==source_state_hash
    report={'frames':100,'preserved_human_reviews':len(reviews),
            'manual_drafts':len(drafts),'uncertain_image_ids':[
                i['id'] for i in data['images'] if str(i['id']) not in drafts and str(i['id']) not in reviews],
            'training_admitted':False,'original_batch_unchanged':True}
    _write_json_atomic(DEST/'assistant-pass-report.json',report)
    print(json.dumps(report))

if __name__=='__main__':
    main()
