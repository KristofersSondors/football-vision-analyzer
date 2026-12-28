"""Small held-ball diagnostic review; preserve all prior labels and splits."""
import cv2
from pathlib import Path
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'outputs/zoom-cross-video-20260925/night-active-36s.mkv'
PARENT=ROOT/'data/external/soccertrack-v2/117092-mot/117092.mp4'
DEST=ROOT/'data/annotations/ball-keeper-hands-diagnostic-8-v1'
BOXES={40:[2902,647,7,6],50:[2875.5,646.5,6,7],60:[2846,642,6,7],
       70:[2826,637,6,6],100:[2818,641,7,7],120:[2853,650,6,7],140:[2900,659,6,7]}

def main():
    if DEST.exists():raise ValueError('Never overwrite an existing review')
    (DEST/'images').mkdir(parents=True)
    cap=cv2.VideoCapture(str(SOURCE));images=[];drafts={}
    for i,f in enumerate((40,50,60,70,80,100,120,140),1):
        cap.set(cv2.CAP_PROP_POS_FRAMES,f);ok,im=cap.read();assert ok
        name=f'keeper-{f:04d}.png';assert cv2.imwrite(str(DEST/'images'/name),im)
        images.append({'id':i,'file_name':name,'width':im.shape[1],'height':im.shape[0],
            'source_frame_index':f,'source_timestamp_seconds':f/25,
            'parent_source_frame_index':900+f,'parent_source_timestamp_seconds':36+f/25,
            'ball_visibility':'unreviewed'})
        if f in BOXES:
            drafts[str(i)]={'visibility':'visible_partial','bbox':BOXES[f],
                'source_annotation_id':None,
                'reason':'Assistant visual draft of held/caught ball; verify tight box and visibility. Not a model truth label.'}
    cap.release()
    _write_json_atomic(DEST/'annotations.coco.json',{'info':{'annotation_task':'ball',
        'annotation_status':'unreviewed','description':'Keeper catch/held-ball diagnostic; seven manual drafts, frame 80 undecided',
        'source_video':str(SOURCE),'source_sha256':sha256_file(SOURCE),
        'parent_source_video':str(PARENT),'parent_source_sha256':sha256_file(PARENT),
        'parent_source_relation':'lossless_clip_start_36_seconds','source_match_id':'soccertrack-v2-117092',
        'training_admitted':False,'intended_use':'diagnostic evaluation; no automatic training admission'},
        'images':images,'annotations':[],'categories':[{'id':1,'name':'ball'}],'licenses':[]})
    _write_json_atomic(DEST/'review-drafts.json',{'schema_version':'1.0','annotation_task':'ball',
        'source_annotations_sha256':sha256_file(DEST/'annotations.coco.json'),
        'author':'assistant_keeper_visual_review','human_approved':False,
        'method':'Manual boxes after source-pixel close-up and temporal context inspection; ambiguous frame 80 intentionally undecided.',
        'drafts':drafts})
    session=BallAnnotationReviewStore(DEST).session_payload()
    assert session['progress']['total']==8 and session['progress']['reviewed']==0
    print(session['progress'])

if __name__=='__main__':main()
