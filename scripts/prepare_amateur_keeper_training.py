"""Reviewable keeper-specific training candidates, not automatically admitted."""
import json
from pathlib import Path
import cv2
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore,_write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('data/local/amateur-game.mp4')
DISC=ROOT/'outputs/keeper-training-discovery-20260925'
DEST=ROOT/'data/annotations/ball-amateur-keeper-crops-12-v1'
BOXES={142087:[972,512,12,14],142117:[956,510,10,13],142132:[940,524,12,13],
       142147:[929,527,12,13],142162:[930,536,12,13],142177:[936,548,13,13],
       142192:[947,551,13,13],142207:[960,556,13,13]}
NEGATIVES=[(142147,[900,565,100,100]),(142177,[1000,520,100,140]),
           (142207,[980,470,80,65]),(142132,[870,510,50,80])]

def main():
    if DEST.exists():raise ValueError('Never overwrite review')
    digest=sha256_file(SOURCE)
    registry=json.loads((ROOT/'data/annotations/contact-training-round-v1/training-splits.json').read_text())
    assert digest in json.dumps(registry['splits']['train'])
    assert all(digest not in json.dumps(registry['splits'][s]) for s in ('valid','test'))
    (DEST/'images').mkdir(parents=True)
    meta=json.loads((DISC/'amateur-hold-frames.json').read_text());fps=meta['fps']
    examples=[(f,[750,400,400,300],b) for f,b in BOXES.items()]+[(f,c,None) for f,c in NEGATIVES]
    images=[];drafts={}
    for i,(f,crop,box) in enumerate(examples,1):
        im=cv2.imread(str(DISC/f'amateur-native-{f}.png'));assert im is not None
        x,y,w,h=crop;patch=im[y:y+h,x:x+w];name=f'keeper-{i:02d}-f{f}.png'
        assert cv2.imwrite(str(DEST/'images'/name),patch)
        images.append({'id':i,'file_name':name,'width':w,'height':h,
            'source_frame_index':f,'source_timestamp_seconds':f/fps,
            'parent_source_frame_index':f,'parent_source_timestamp_seconds':f/fps,
            'crop_xywh':crop,'parent_image_sha256':sha256_file(DISC/f'amateur-native-{f}.png'),
            'ball_visibility':'unreviewed'})
        bbox=[box[0]-x,box[1]-y,box[2],box[3]] if box else None
        if bbox:assert 0<=bbox[0]<bbox[0]+bbox[2]<=w and 0<=bbox[1]<bbox[1]+bbox[3]<=h
        drafts[str(i)]={'visibility':'visible_partial' if box else 'out_of_frame',
            'bbox':bbox,'source_annotation_id':None,
            'reason':'Verify held-ball boundary' if box else 'Verify no ball INSIDE THIS CROP; ball exists elsewhere in the full frame'}
    _write_json_atomic(DEST/'annotations.coco.json',{'info':{'annotation_task':'ball','annotation_status':'unreviewed',
        'description':'8 held-ball crops + 4 glove/boot/player crops; outside picture means outside crop only',
        'source_video':str(SOURCE),'source_sha256':digest,'parent_source_video':str(SOURCE),
        'parent_source_sha256':digest,'parent_source_relation':'derived_crops',
        'source_match_id':'afa-olaine-v-fs-metta','training_admitted':False,
        'intended_split':'train','sequence_group':'amateur-2367.5-2369.5',
        'limitations':'One correlated sequence from an existing training match, not 12 independent examples; check duplicates/weighting at admission. Never split crops across train/validation.'},
        'images':images,'annotations':[],'categories':[{'id':1,'name':'ball'}],'licenses':[]})
    _write_json_atomic(DEST/'review-drafts.json',{'schema_version':'1.0','annotation_task':'ball',
        'source_annotations_sha256':sha256_file(DEST/'annotations.coco.json'),
        'author':'assistant_keeper_visual_drafts','human_approved':False,
        'method':'Manual source-pixel visual boxes, not interpolated model labels; all must be verified.', 'drafts':drafts})
    session=BallAnnotationReviewStore(DEST).session_payload()
    assert session['progress']['total']==12 and session['progress']['reviewed']==0
    print(session['progress'])

if __name__=='__main__':main()
