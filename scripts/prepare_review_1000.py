"""Build 1,000 new review candidates; proposals never become training labels."""
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np
from football_vision.common.config import load_config
from football_vision.detection import create_detector, class_aware_nms
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/review-1000-20260928'
BASE=ROOT/'data/annotations/review-1000-20260928'
SOURCES=[('amateur','data/local/amateur-game.mp4',[(900,3300),(4500,6600)],'afa-olaine-v-fs-metta'),
 ('france','data/local/tactical-match.mp4',[(600,2400)],'france-v-united-states-2019-wwc')]

def choose_times(ranges,excluded,count=500):
    candidates=[float(t)+.37 for start,end in ranges for t in range(start,end,2)
                if all(abs(float(t)+.37-e)>1.0 for e in excluded)]
    if len(candidates)<count:raise ValueError(f'Only {len(candidates)} separated moments available')
    return [candidates[int(i)] for i in np.linspace(0,len(candidates)-1,count)]

def build():
    if OUT.exists() or BASE.exists():raise ValueError('Never overwrite reviews')
    OUT.mkdir();BASE.mkdir()
    state=dict(status='running',phase='extracting',extracted=0,labeled=0,total=1000,
        reviewed=0,training_admitted=False,model_drafts_not_visual_verification=True)
    def save():_write_json_atomic(OUT/'status.json',state)
    save()
    try:
        registry=json.loads((ROOT/'data/annotations/assistant-training-round-v1/training-splits.json').read_text())
        held=json.dumps([registry['splits'][s] for s in ('valid','test')])
        existing=[]
        for path in (ROOT/'data/annotations').rglob('annotations*.coco.json'):
            existing.append((path,json.loads(path.read_text(encoding='utf-8'))))
        batches=[];exclusion_report=[]
        for name,source,ranges,match in SOURCES:
            digest=sha256_file(Path(source))
            assert digest in json.dumps(registry['splits']['train']) and digest not in held and match not in held
            excluded=[];unresolved=set()
            for path,data in existing:
                info=data.get('info',{})
                for im in data.get('images',[]):
                    direct=im.get('source_sha256',info.get('source_sha256'))
                    parent=im.get('parent_source_sha256',info.get('parent_source_sha256'))
                    if direct==digest and 'source_timestamp_seconds' in im:excluded.append(im['source_timestamp_seconds'])
                    elif parent==digest and 'parent_source_timestamp_seconds' in im:excluded.append(im['parent_source_timestamp_seconds'])
                    elif parent==digest:unresolved.add(str(path))
            times=choose_times(ranges,excluded)
            exclusion_report.append(dict(source=name,excluded_timestamps=len(excluded),unresolved_derived_clip_offsets=sorted(unresolved)))
            cap=cv2.VideoCapture(source);assert cap.isOpened()
            fps=cap.get(cv2.CAP_PROP_FPS)
            for shard in range(5):
                batch=BASE/f'{name}-{shard+1:02d}';(batch/'images').mkdir(parents=True)
                images=[]
                for i,t in enumerate(times[shard*100:(shard+1)*100],1):
                    frame=round(t*fps);cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,pixels=cap.read()
                    if not ok:raise ValueError(f'Failed decoding {source} at {t}')
                    file=f'f{frame}.jpg';assert cv2.imwrite(str(batch/'images'/file),pixels,[cv2.IMWRITE_JPEG_QUALITY,95])
                    images.append(dict(id=i,file_name=file,width=pixels.shape[1],height=pixels.shape[0],
                        source_frame_index=frame,source_timestamp_seconds=frame/fps,parent_source_frame_index=frame,
                        parent_source_timestamp_seconds=frame/fps,ball_visibility='unreviewed'))
                    state['extracted']+=1
                    if state['extracted']%20==0:save()
                _write_json_atomic(batch/'annotations.coco.json',dict(info=dict(annotation_task='ball',annotation_status='unreviewed',
                    source_video=source,source_sha256=digest,parent_source_sha256=digest,source_match_id=match,
                    training_admitted=False,intended_split='train',sampling_policy='500 spread-out moments per match; >=2 seconds apart; known source timestamps excluded within 1 second'),
                    images=images,annotations=[],categories=[dict(id=1,name='ball')],licenses=[]))
                batches.append(batch)
            cap.release()
        _write_json_atomic(OUT/'selection-audit.json',dict(sources=exclusion_report,batches=[str(b) for b in batches],
            limitation='Known frame/time overlap excluded; derived clips without source offsets and perceptual near-duplicates not fully resolved. Scheduled windows not individually verified as active play.'))
        state['phase']='waiting-for-current-training';save()
        workflow=ROOT/'outputs/training-experiments/keeper-v3-workflow.json'
        deadline=time.monotonic()+7200
        while workflow.exists() and json.loads(workflow.read_text()).get('status')=='running':
            if time.monotonic()>deadline:raise TimeoutError('Existing training still marked running; retry inference after checking it')
            time.sleep(15)
        state['phase']='generating-model-drafts';save()
        cfg=load_config(ROOT/'configs/chelsea-trained-ball-v3-validation.json').ball_detector
        checkpoint=ROOT/'models/checkpoints/rfdetr-small-contact-v1/checkpoint_best_total.pth'
        cfg=replace(cfg,checkpoint_path=str(checkpoint),inference_resolution=896,threshold=.15,
                    class_thresholds={0:.15},tiled_class_ids=[0],tile_rows=2,tile_columns=2,tile_overlap_ratio=.15)
        detector=create_detector(cfg);summary=[]
        for batch in batches:
            base=batch/'annotations.coco.json';data=json.loads(base.read_text());annotations=[];drafts={};uncertain=[]
            for im in data['images']:
                pixels=cv2.imread(str(batch/'images'/im['file_name']))
                ds=class_aware_nms(detector.detect(pixels,frame_index=im['source_frame_index'],timestamp_seconds=im['source_timestamp_seconds']),iou_threshold=.3)
                ds=sorted(ds,key=lambda d:d.confidence,reverse=True)[:4];rows=[]
                for d in ds:
                    box=[d.bbox.x1,d.bbox.y1,d.bbox.width,d.bbox.height]
                    ann=dict(id=len(annotations)+1,image_id=im['id'],category_id=1,bbox=box,area=box[2]*box[3],
                             iscrowd=0,score=d.confidence,proposal_status='unreviewed_trained_ball')
                    annotations.append(ann);rows.append(ann)
                if rows and rows[0]['score']>=.5 and (len(rows)==1 or rows[0]['score']-rows[1]['score']>=.15):
                    top=rows[0];drafts[str(im['id'])]=dict(visibility='visible_unspecified',bbox=top['bbox'],source_annotation_id=top['id'],
                        reason='Automatic detector suggestion, NOT visually verified. Confirm active ball, box and visibility; may be a boot, marking or spare ball.')
                else:uncertain.append(im['id'])
                state['labeled']+=1
                if state['labeled']%10==0:save()
            data['annotations']=annotations;data['info']['prelabel_checkpoint_sha256']=sha256_file(checkpoint)
            _write_json_atomic(base,data)
            _write_json_atomic(batch/'review-drafts.json',dict(schema_version='1.0',annotation_task='ball',
                source_annotations_sha256=sha256_file(base),author='automatic_detector_not_visual_review',human_approved=False,
                method='2x2 tiled trained detector, score>=0.5 and margin>=0.15 selects provisional box. Otherwise undecided, never inferred absent.',drafts=drafts))
            _write_json_atomic(batch/'uncertain-frames.json',dict(image_ids=uncertain))
            progress=BallAnnotationReviewStore(batch).session_payload()['progress'];assert progress['reviewed']==0
            summary.append(dict(batch=str(batch),images=100,draft_boxes=len(drafts),uncertain=len(uncertain),proposals=len(annotations)))
            _write_json_atomic(OUT/'batch-summary.json',summary)
        state.update(status='completed',phase='ready-for-human-review',draft_boxes=sum(s['draft_boxes'] for s in summary),
                     uncertain=sum(s['uncertain'] for s in summary));save()
    except BaseException as exc:
        state.update(status='failed',error=str(exc));save();raise

if __name__=='__main__':build()
