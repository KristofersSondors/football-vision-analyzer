"""Prepare a mixed ball/kit crop review from already reviewed training-source frames."""
import argparse
import json
import cv2
import numpy as np
from prepare_night_contact_review import ROOT,HASH
from football_vision.training.integrity import sha256_file,_verify_review_export
from football_vision.training.review import _write_json_atomic,BallAnnotationReviewStore

PARENT=ROOT/'data/annotations/ball-night-contact-16-v1'
OUT=ROOT/'outputs/night-contact-contrast-20260924'
DEST=ROOT/'data/annotations/ball-night-contact-contrast-12-v1'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    labels=PARENT/'annotations.reviewed.coco.json';_verify_review_export(labels)
    data=json.loads(labels.read_text());boxes={a['image_id']:a['bbox'] for a in data['annotations']}
    items=[];panels=[]
    for im in data['images']:
        if im['source_frame_index'] not in (575,581,587,593):continue
        image=cv2.imread(str(PARENT/'images'/im['file_name']))
        for x,y in [(1940,530),(2260,555),(2440,620)]:
            crop=image[y:y+180,x:x+180].copy();identifier=len(items)+1
            box=boxes[im['id']];inside=x<=box[0] and y<=box[1] and box[0]+box[2]<=x+180 and box[1]+box[3]<=y+180
            bbox=[box[0]-x,box[1]-y,box[2],box[3]] if inside else None
            items.append((identifier,im,x,y,crop,bbox))
            p=np.zeros((390,360,3),np.uint8);p[30:]=cv2.resize(crop,(360,360))
            cv2.putText(p,f'I{identifier} frame {im["source_frame_index"]} {x},{y}',(4,20),0,.48,(255,255,255),1)
            panels.append(p)
    cv2.imwrite(str(OUT/'inspection.jpg'),np.vstack([np.hstack(panels[i:i+3]) for i in range(0,12,3)]))
    if not args.publish:return
    if DEST.exists():raise ValueError('Do not overwrite reviews')
    (DEST/'images').mkdir(parents=True)
    images=[];drafts={}
    for identifier,im,x,y,crop,bbox in items:
        name=f'crop-{identifier:03d}.png';assert cv2.imwrite(str(DEST/'images'/name),crop)
        images.append({'id':identifier,'file_name':name,'width':180,'height':180,
            'source_frame_index':im['source_frame_index'],'source_timestamp_seconds':im['source_timestamp_seconds'],
            'ball_visibility':'unreviewed','crop_xywh':[x,y,180,180],
            'parent_image_sha256':sha256_file(PARENT/'images'/im['file_name'])})
        drafts[str(identifier)]={'visibility':'visible_clear' if bbox else 'out_of_frame','bbox':bbox,
            'source_annotation_id':None,'reason':'assistant_visual_crop_review_ball_outside_crop_not_outside_original_camera' if not bbox else 'assistant_temporally_supported_verified_parent_ball_box_translated_to_crop'}
    info={k:data['info'][k] for k in ('source_sha256','parent_source_sha256','source_match_id','source_video','parent_source_video')}
    info.update(annotation_task='ball',annotation_status='unreviewed',parent_source_relation='spatial_crop',
        description='CROPPED IMAGES: Outside picture means outside THIS CROP, not outside original camera.',
        parent_reviewed_annotations_sha256=sha256_file(labels),training_admitted=False)
    _write_json_atomic(DEST/'annotations.coco.json',{'info':info,'images':images,'annotations':[],
        'categories':[{'id':1,'name':'ball'}],'licenses':[]})
    _write_json_atomic(DEST/'review-drafts.json',{'schema_version':'1.0','annotation_task':'ball',
        'source_annotations_sha256':sha256_file(DEST/'annotations.coco.json'),'author':'assistant_visual_crop_inspection',
        'human_approved':False,'method':'Direct inspection of all 12 crops plus verified parent ball coordinates. Four positive and eight proposed negative crops.', 'drafts':drafts})
    print(BallAnnotationReviewStore(DEST).session_payload()['progress'])

if __name__=='__main__':main()
