"""Nine manually inspected keeper-event crops, pending human review."""
import json
from pathlib import Path
import cv2
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic
ROOT=Path(__file__).resolve().parents[1]
DISC=ROOT/'outputs/keeper-round2-discovery'
DEST=ROOT/'data/annotations/ball-keeper-events-9-v2'
BOXES={6448:[78,163,24,19],6448.5:[136,151,19,18],6449.5:[133,145,18,18],
       6450:[172,216,19,17],6450.5:[217,234,25,21],
       5647:[376,138,16,15],5648:[316,141,21,16],5648.25:[292,142,18,15],5648.5:[269,145,18,14]}
def main():
    if DEST.exists():raise ValueError('Never overwrite review')
    meta=json.loads((DISC/'inventory.json').read_text());source=Path(meta['source']);digest=sha256_file(source)
    registry=json.loads((ROOT/'data/annotations/keeper-training-round-v1/training-splits.json').read_text())
    assert digest in json.dumps(registry['splits']['train'])
    assert all(digest not in json.dumps(registry['splits'][s]) for s in ('valid','test'))
    (DEST/'images').mkdir(parents=True);images=[];drafts={}
    for i,(t,box) in enumerate(BOXES.items(),1):
        crop=[650,400,550,350] if t>6400 else [1100,400,600,300]
        im=cv2.imread(str(DISC/f'crop-{t}.png'));assert im is not None
        name=f'keeper-{t}.png';assert cv2.imwrite(str(DEST/'images'/name),im)
        f=round(t*meta['fps']);vis='visible_partial' if t in (6448,6448.5,6449.5,5647) else 'visible_blurred'
        images.append(dict(id=i,file_name=name,width=im.shape[1],height=im.shape[0],
            source_frame_index=f,source_timestamp_seconds=f/meta['fps'],parent_source_frame_index=f,
            parent_source_timestamp_seconds=f/meta['fps'],crop_xywh=crop,ball_visibility='unreviewed',
            event_id='amateur-6448-hold-release' if t>6400 else 'amateur-5647-ground-release',
            scenario='keeper-hold-release' if t>6400 else 'keeper-ground-ball'))
        assert 0<=box[0]<box[0]+box[2]<=im.shape[1] and 0<=box[1]<box[1]+box[3]<=im.shape[0]
        drafts[str(i)]=dict(visibility=vis,bbox=box,source_annotation_id=None,
            reason='Manual native-pixel draft checked against neighboring frames. Verify ball boundary and visibility.')
    base=DEST/'annotations.coco.json'
    _write_json_atomic(base,dict(info=dict(annotation_task='ball',annotation_status='unreviewed',
        source_video=str(source),source_sha256=digest,parent_source_video=str(source),parent_source_sha256=digest,
        source_match_id='afa-olaine-v-fs-metta',parent_source_relation='derived_crops',training_admitted=False,
        intended_split='train',description='Two second-half keeper events; nine proposals, not independent match coverage'),
        images=images,annotations=[],categories=[dict(id=1,name='ball')],licenses=[]))
    _write_json_atomic(DEST/'review-drafts.json',dict(schema_version='1.0',annotation_task='ball',
        source_annotations_sha256=sha256_file(base),author='assistant_visual_review',human_approved=False,
        method='Manual visual inspection of native crops and adjacent frames; ambiguous frames excluded',drafts=drafts))
    progress=BallAnnotationReviewStore(DEST).session_payload()['progress']
    assert progress['total']==9 and progress['reviewed']==0
    print(progress)
if __name__=='__main__':main()
