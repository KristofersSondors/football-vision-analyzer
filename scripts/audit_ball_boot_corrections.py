"""Read-only source audit and close-up sheets for completed human corrections."""
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import _verify_review_export, sha256_file

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT/'data/annotations/soccertrack-ball-boot-assisted-v1'
OUT = ROOT/'outputs/reports/ball-boot-human-correction-audit-v1'


def main():
    labels = BATCH/'annotations.reviewed.coco.json'
    before = {p.name:sha256_file(p) for p in BATCH.glob('*.json')}
    validate_coco_file(labels, require_reviewed=True, task='ball')
    _verify_review_export(labels)
    data = json.loads(labels.read_text())
    state = json.loads((BATCH/'review-state.json').read_text())
    boxes = {a['image_id']:a['bbox'] for a in data['annotations']}
    OUT.mkdir(parents=True,exist_ok=False)
    tiles, flagged = [], []
    for item in data['images']:
        if item['id'] not in boxes:
            continue
        box = boxes[item['id']]
        x,y,w,h = box
        pixels = cv2.imread(str(BATCH/'images'/item['file_name']))
        if pixels is None or pixels.shape[:2] != (item['height'],item['width']):
            raise ValueError('Missing image or dimensions mismatch')
        left,top = round(x+w/2)-32,round(y+h/2)-32
        tile = cv2.resize(pixels[top:top+64,left:left+64],(256,256),interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(tile,(round((x-left)*4),round((y-top)*4)),
                      (round((x+w-left)*4),round((y+h-top)*4)),(255,0,255),1)
        tile = cv2.copyMakeBorder(tile,24,0,0,0,cv2.BORDER_CONSTANT)
        cv2.putText(tile,f"F{item['source_frame_index']} {w:.1f}x{h:.1f}",(4,17),0,.45,(255,255,255),1)
        tiles.append(tile)
        if min(w,h)<2 or max(w,h)>30 or max(w,h)/min(w,h)>4:
            flagged.append({'frame':item['source_frame_index'],'bbox':box})
    for start in range(0,len(tiles),25):
        page = tiles[start:start+25]
        page += [np.zeros_like(tiles[0])]*(25-len(page))
        sheet = np.vstack([np.hstack(page[i:i+5]) for i in range(0,25,5)])
        cv2.imwrite(str(OUT/f'boxes-{start//25+1}.jpg'),sheet)
    negative_frames = [i['source_frame_index'] for i in data['images'] if i['id'] not in boxes]
    report = {'source_batch':str(BATCH),'source_json_sha256':before,
              'reviewed':len(state['reviews']),'images':len(data['images']),
              'boxes':len(boxes),'visibility':dict(Counter(i['ball_visibility'] for i in data['images'])),
              'geometry_flags':flagged,'negative_frames_held_out':negative_frames,
              'structural_and_live_export_checks':'passed','training_started':False,
              'visual_audit':'pending','source_labels_modified':False}
    assert before == {p.name:sha256_file(p) for p in BATCH.glob('*.json')}
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
