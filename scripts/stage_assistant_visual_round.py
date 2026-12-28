"""User-authorized assistant visual labels, explicitly not human-reviewed."""
import json
import shutil
from pathlib import Path
from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import sha256_file, verify_frozen_dataset
from football_vision.training.materialize import materialize_reviewed_ball_dataset
from football_vision.training.review import _write_json_atomic
ROOT=Path(__file__).resolve().parents[1]
DISC=ROOT/'outputs/assistant-label-round-20260928'
BATCH=ROOT/'data/annotations/ball-assistant-visual-9-20260928'
OUT=ROOT/'data/annotations/assistant-training-round-v1'
DATASET=ROOT/'data/processed/football-ball-assistant-v1'
# Native inspection-crop coordinates. Export offsets them to the full frame.
BOXES={'5129.75':[202,178,28,24],'5130':[219,155,28,26],'5130.25':[198,151,29,23],
       '6329.75':[247,173,27,25],'6330':[224,177,25,29],'6330.25':[162,177,30,29],
       '6029.75':[263,122,27,25],'6030':[284,149,26,25],'6030.25':[214,146,31,23]}
def main():
    if any(p.exists() for p in (BATCH,OUT,DATASET)):raise ValueError('Never overwrite a dataset')
    meta=json.loads((DISC/'inventory.json').read_text());digest=sha256_file(Path(meta['source']))
    registry=json.loads((ROOT/'data/annotations/keeper-training-round-v2/training-splits.json').read_text())
    assert digest in json.dumps(registry['splits']['train'])
    held=json.dumps([registry['splits'][s] for s in ('valid','test')],sort_keys=True)
    assert digest not in held
    frames={r['frame'] for r in meta['rows']}
    for rec in registry['splits']['train']['batches']:
        old=json.loads((ROOT/rec['batch_dir']/'annotations.reviewed.coco.json').read_text())
        for im in old['images']:
            source=im.get('source_sha256',old['info'].get('source_sha256'))
            if source==digest:assert im.get('source_frame_index') not in frames,'Existing source frame'
    (BATCH/'images').mkdir(parents=True);images=[];annotations=[];evidence=[]
    for i,row in enumerate(meta['rows'],1):
        name=row['name'];x,y,w,h=BOXES[name];cx,cy,_,_=row['crop'];box=[x+cx,y+cy,w,h]
        file=f'{name}.png';native=DISC/f'{name}-native.png'
        shutil.copy2(native,BATCH/'images'/file)
        images.append(dict(id=i,file_name=file,width=1920,height=1080,source_frame_index=row['frame'],
            source_timestamp_seconds=row['time'],parent_source_frame_index=row['frame'],
            parent_source_timestamp_seconds=row['time'],event_id=f"amateur-{row['event']}",
            ball_visibility='visible_blurred',review_status='reviewed',review_source='assistant_visual_review',
            reviewed_by='assistant',human_reviewed=False))
        annotations.append(dict(id=i,image_id=i,category_id=1,bbox=box,area=w*h,iscrowd=0,
            review_source='assistant_visual_review'))
        evidence.append(dict(image_id=i,image_sha256=sha256_file(native),bbox=box,
            inspection_crop=row['crop'],neighbor_frames=[r['frame'] for r in meta['rows'] if r['event']==row['event']]))
    labels=BATCH/'annotations.reviewed.coco.json'
    _write_json_atomic(labels,dict(info=dict(annotation_task='ball',annotation_status='reviewed',
        reviewer_type='assistant',human_reviewed=False,user_authorized_assistant_admission=True,
        source_video=meta['source'],source_sha256=digest,parent_source_sha256=digest,
        source_match_id='afa-olaine-v-fs-metta',review_tool='assistant-native-visual-v1',
        method='Native crops inspected in conversation with adjacent frames, then coordinates mapped back to full frames. Not detector pseudo-labels.'),
        images=images,annotations=annotations,categories=[dict(id=1,name='ball')],licenses=[]))
    counts=validate_coco_file(labels,task='ball',require_reviewed=True)
    _write_json_atomic(BATCH/'assistant-review-evidence.json',dict(labels_sha256=sha256_file(labels),
        reviewer_type='assistant',human_reviewed=False,examples=evidence))
    registry['splits']['train']['batches'].append(dict(batch_dir=BATCH.relative_to(ROOT).as_posix(),
        source_sha256=digest,parent_source_sha256=digest,source_match_id='afa-olaine-v-fs-metta',
        images=9,review_status='reviewed',reviewer_type='assistant',reviewed_annotations=9,reviewed_negatives=0))
    assert held==json.dumps([registry['splits'][s] for s in ('valid','test')],sort_keys=True)
    OUT.mkdir();_write_json_atomic(OUT/'training-splits.json',registry)
    materialize_reviewed_ball_dataset(OUT/'training-splits.json',DATASET,project_root=ROOT,splits=('train','valid'))
    verification=verify_frozen_dataset(DATASET,registry_path=OUT/'training-splits.json',project_root=ROOT,task='ball')
    _write_json_atomic(OUT/'preparation-report.json',dict(status='ready',new_images=9,new_events=3,
        assistant_reviewed=True,human_reviewed=False,counts=counts,verification=verification,
        production_changed=False,training_started=False,
        limitations='Small first assistant-admitted batch from an existing training match. Not independent coverage; labels may still have boundary errors. No extra oversampling.'))
    print(json.dumps(verification,indent=2))
if __name__=='__main__':main()
