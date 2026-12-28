"""Export audited human boxes as native-resolution, training-only context crops."""
import copy
import json
from pathlib import Path

import cv2

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import _verify_review_export, sha256_file

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT/'data/annotations/soccertrack-ball-boot-assisted-v1'
AUDIT = ROOT/'outputs/reports/ball-boot-human-correction-audit-v1/visual-findings.json'
TARGET = ROOT/'data/annotations/soccertrack-human-ball-crops-v1'
REGISTRY = ROOT/'data/annotations/soccertrack-117092-boot-negatives-v1/training-splits.json'
SOURCE = ROOT/'data/external/soccertrack-v2/117092-mot/117092.mp4'
SOURCE_SHA = 'a6e2d315b64a65bd659f3fd09c968bbc73563d122e6a9946c23175912d95ad44'


def crop_bounds(box, width, height, frame_index, size=512):
    x,y,w,h = box
    if min(w,h)<=0 or x<0 or y<0 or x+w>width or y+h>height or max(w,h)>size:
        raise ValueError('Invalid or truncated box')
    if min(width,height)<size:
        raise ValueError('Image smaller than crop')
    # Deterministic offsets avoid teaching that the ball is always at crop centre.
    ox,oy = 128+(frame_index*37)%257,128+(frame_index*53)%257
    left = max(0,min(width-size,int(x+w/2)-ox))
    top = max(0,min(height-size,int(y+h/2)-oy))
    if not (left<=x and top<=y and x+w<=left+size and y+h<=top+size):
        raise ValueError('Crop truncates label')
    return [left,top,size,size]


def write(path, payload):
    with path.open('x',encoding='utf-8') as handle:
        json.dump(payload,handle,indent=2)
        handle.write('\n')


def main():
    labels = PARENT/'annotations.reviewed.coco.json'
    audit = json.loads(AUDIT.read_text())
    digest = sha256_file(labels)
    if digest != audit['reviewed_labels_sha256'] or sha256_file(SOURCE)!=SOURCE_SHA:
        raise ValueError('Audit/source is stale')
    _verify_review_export(labels)
    state_digest = sha256_file(PARENT/'review-state.json')
    data = json.loads(labels.read_text())
    excluded = set(audit['identity_recheck_frames']+audit['tightness_recheck_frames'])
    boxes = {a['image_id']:a for a in data['annotations']}
    selected = {i['source_frame_index']:i for i in data['images']
                if i['id'] in boxes and i['source_frame_index'] not in excluded}
    if len(selected)!=120:
        raise ValueError('Audited subset changed')
    registry = json.loads(REGISTRY.read_text())
    for split,entry in registry['splits'].items():
        if split!='train' and any(SOURCE_SHA in (b.get('source_sha256'),b.get('parent_source_sha256'))
                                 for b in entry.get('batches',[entry])):
            raise ValueError('Source is assigned to evaluation')
    TARGET.mkdir(parents=True,exist_ok=False)
    (TARGET/'images').mkdir()
    images,annotations = [],[]
    cap = cv2.VideoCapture(str(SOURCE))
    try:
        for index in range(max(selected)+1):
            ok,pixels = cap.read()
            if not ok:
                raise ValueError('Source decode failed')
            if index not in selected:
                continue
            original = selected[index]
            if pixels.shape[:2] != (original['height'],original['width']):
                raise ValueError('Source dimensions changed')
            annotation = boxes[original['id']]
            crop = crop_bounds(annotation['bbox'],original['width'],original['height'],index)
            left,top,w,h = crop
            name = f'frame-{index:06d}-native512.png'
            if not cv2.imwrite(str(TARGET/'images'/name),pixels[top:top+h,left:left+w]):
                raise RuntimeError('Crop write failed')
            image = copy.deepcopy(original)
            image.update(id=len(images)+1,file_name=name,width=w,height=h,
                         parent_image_id=original['id'],source_crop_xywh=crop,
                         derivation='native_source_crop_of_human_reviewed_box',
                         sha256=sha256_file(TARGET/'images'/name))
            images.append(image)
            box = copy.deepcopy(annotation)
            x,y,bw,bh = annotation['bbox']
            box.update(id=len(annotations)+1,image_id=image['id'],bbox=[x-left,y-top,bw,bh],area=bw*bh)
            annotations.append(box)
    finally:
        cap.release()
    if sha256_file(labels)!=digest or sha256_file(PARENT/'review-state.json')!=state_digest:
        raise ValueError('User review changed during export')
    info = {'annotation_task':'ball','annotation_status':'reviewed',
            'source_sha256':SOURCE_SHA,'parent_source_sha256':SOURCE_SHA,
            'source_match_id':'soccertrack-v2-117092',
            'derived_human_review':{'labels_path':str(labels),'labels_sha256':digest,
                                    'state_sha256':state_digest,'audit_path':str(AUDIT),
                                    'audit_sha256':sha256_file(AUDIT)},
            'limitations':'120 correlated frames, one training match. Original human boxes translated only; no negative or pseudo labels. Cropped PNG pixels decoded from original source without resizing.'}
    write(TARGET/'annotations.reviewed.coco.json',{'info':info,'images':images,
          'annotations':annotations,'categories':data['categories'],'licenses':data.get('licenses',[])})
    _verify_review_export(TARGET/'annotations.reviewed.coco.json')
    validate_coco_file(TARGET/'annotations.reviewed.coco.json',require_reviewed=True,task='ball')
    registry['splits']['train']['batches'].append({
        'batch_dir':TARGET.relative_to(ROOT).as_posix(),'source_sha256':SOURCE_SHA,
        'parent_source_sha256':SOURCE_SHA,'source_match_id':info['source_match_id'],
        'images':120,'review_status':'reviewed','reviewed_annotations':120,'reviewed_negatives':0})
    write(TARGET/'training-splits.json',registry)
    write(TARGET/'export-provenance.json',{'source_sha256':SOURCE_SHA,'parent_labels_sha256':digest,
        'parent_state_sha256':state_digest,'audit_sha256':sha256_file(AUDIT),
        'script_sha256':sha256_file(Path(__file__)),'images':120,'negative_images':0,
        'excluded_positive_frames':sorted(excluded),'training_started':False})
    print('Exported 120 native-resolution human-reviewed positive crops.')


if __name__ == '__main__':
    main()
