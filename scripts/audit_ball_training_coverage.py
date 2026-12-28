"""Inventory actual frozen training coverage; no annotation or model changes."""
import json
from collections import Counter
from pathlib import Path
from statistics import median
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/ball-system-audit-20260926'

def main():
    OUT.mkdir(exist_ok=False)
    reg=json.loads((ROOT/'data/annotations/keeper-training-round-v1/training-splits.json').read_text())
    matches=Counter();vis=Counter();batches=[];widths=[];heights=[];short=[]
    for record in reg['splits']['train']['batches']:
        path=ROOT/record['batch_dir']/'annotations.reviewed.coco.json'
        data=json.loads(path.read_text());images={im['id']:im for im in data['images']}
        matches[record.get('source_match_id','unknown')]+=len(images)
        visibility=Counter(im.get('ball_visibility','unspecified') for im in images.values());vis.update(visibility)
        for a in data['annotations']:
            im=images[a['image_id']];w=a['bbox'][2]*896/im['width'];h=a['bbox'][3]*896/im['height']
            widths.append(w);heights.append(h);short.append(min(w,h))
        batches.append({'batch':record['batch_dir'],'images':len(images),'balls':len(data['annotations']),
            'visibility':dict(visibility),'human_approved_flag':record.get('human_approved'),
            'review_source':record.get('review_source'),
            'explicit_keeper_scenario_images':sum('keeper' in record['batch_dir'] for _ in images)})
    report={'matches':dict(matches),'visibility':dict(vis),'batches':batches,
        'total_images':sum(matches.values()),'ball_boxes':len(short),
        'square_896_projection':{'median_width':median(widths),'median_height':median(heights),
            'short_side_under4':sum(x<4 for x in short),'short_side_under8':sum(x<8 for x in short)},
        'explicit_new_keeper_positive_share':8/sum(matches.values()),
        'limitations':'Projection assumes configured square resize, before other transforms. Visibility is not scenario: partial does not mean keeper possession. Match image counts include correlated crops. Missing approval flags do not prove unreviewed labels.'}
    _write_json_atomic(OUT/'coverage.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='batches'},indent=2))

if __name__=='__main__':main()
