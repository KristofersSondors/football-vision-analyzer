"""Publish visually drafted contact examples; never admit unverified labels."""
import json
import cv2
from prepare_night_contact_review import ROOT,OUT,SOURCE,HASH
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore,_write_json_atomic

DEST=ROOT/'data/annotations/ball-night-contact-16-v1'
CENTERS={575:(2027.5,583.5),578:(2010,582.5),581:(2012,581),584:(2020,578),
587:(2027.5,578.5),590:(2035.5,582),593:(2040.5,581.5),596:(2052,580.5),
1700:(2629,611),1703:(2627,610),1718:(2622.5,601),1721:(2623.5,601.5)}

def main():
    if DEST.exists():raise ValueError('Never overwrite existing reviews')
    assert sha256_file(SOURCE)==HASH
    registry=json.loads((ROOT/'data/annotations/reviewed-fresh-200-round-v1/training-splits.json').read_text())
    for split in ('valid','test'):
        assert HASH not in json.dumps(registry['splits'][split]), 'Held-out source prohibited'
    assert HASH in json.dumps(registry['splits']['train'])
    frames=[t*25+i*3 for t in (23,68) for i in range(8)]
    known=json.loads((OUT/'discovery.json').read_text())['existing_times']
    assert all(abs(f/25-t)>1 for f in frames for t in known)
    (DEST/'images').mkdir(parents=True)
    cap=cv2.VideoCapture(str(SOURCE));images=[];drafts={}
    for i,f in enumerate(frames,1):
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok
        name=f'frame-{f:06d}.png';assert cv2.imwrite(str(DEST/'images'/name),im)
        images.append({'id':i,'file_name':name,'width':3840,'height':1906,
            'source_frame_index':f,'source_timestamp_seconds':f/25,'ball_visibility':'unreviewed'})
        if f in CENTERS:
            x,y=CENTERS[f]
            drafts[str(i)]={'visibility':'visible_clear' if f<1000 else 'visible_partial',
                'bbox':[x-3.5,y-3,7,6],'source_annotation_id':None,
                'reason':'assistant_temporally_supported_manual_visual_box_verify_bounds_and_visibility'}
    cap.release()
    _write_json_atomic(DEST/'annotations.coco.json',{'info':{'annotation_task':'ball',
        'annotation_status':'unreviewed','description':'Active-play night contact training candidates',
        'source_video':str(SOURCE),'source_sha256':HASH,'parent_source_video':str(SOURCE),
        'parent_source_sha256':HASH,'parent_source_relation':'input_is_parent',
        'source_match_id':'soccertrack-v2-117092','training_admitted':False},
        'images':images,'annotations':[],'categories':[{'id':1,'name':'ball'}],'licenses':[]})
    _write_json_atomic(DEST/'review-drafts.json',{'schema_version':'1.0','annotation_task':'ball',
        'source_annotations_sha256':sha256_file(DEST/'annotations.coco.json'),
        'author':'assistant_manual_visual_context','human_approved':False,
        'method':'Manually located ball in enlarged source crops across eight-frame sequences. Four ambiguous frames left undecided.',
        'drafts':drafts})
    session=BallAnnotationReviewStore(DEST).session_payload()
    assert session['progress']['total']==16 and session['progress']['reviewed']==0
    print(json.dumps({'frames':16,'drafts':len(drafts),'progress':session['progress']}))

if __name__=='__main__':main()
