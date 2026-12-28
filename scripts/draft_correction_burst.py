"""Build inspectable, unverified ball drafts from visual anchors and local pixels.

This is annotation assistance, NOT detector inference or ground truth. Never
modifies human review state or COCO annotations. Publishing is a separate step.
"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'data/annotations/soccertrack-ball-boot-correction-v1'
OUT = ROOT / 'outputs/tmp/ball-boot-draft-inspection'
ANCHORS = [(80,1309,658),(90,1222,687),(100,1151,708),(110,1102,724),
           (120,1054,738),(125,1025,744),(130,1029,735),(140,1184,631),
           (150,1329,562),(160,1479,538),(170,1628,552),(180,1757,612),
           (190,1719,635),(200,1696,644),(210,1708,648),(220,1719,651),
           (230,1725,650),(240,1734,648),(249,1743,645)]


def locate(frame, expected):
    """Snap within 12 pixels to a small locally bright component, or abstain."""
    x, y = (round(v) for v in expected)
    if x < 20 or y < 20 or x+21 > frame.shape[1] or y+21 > frame.shape[0]:
        return None
    gray = cv2.cvtColor(frame[y-20:y+21,x-20:x+21], cv2.COLOR_BGR2GRAY)
    if gray.shape != (41,41):
        return None
    threshold = max(65, float(np.percentile(gray,80))+20)
    mask = (gray > threshold).astype(np.uint8)
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    options = []
    for k in range(1,count):
        bx,by,w,h,area = stats[k]
        distance = float(np.linalg.norm(centers[k]-20))
        if 2 <= area <= 170 and 2 <= w <= 23 and 2 <= h <= 16 and distance <= 12:
            options.append((distance, [int(x-20+bx-1),int(y-20+by-1),int(w+2),int(h+2)]))
    return min(options, key=lambda v:v[0])[1] if options else None


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads((BATCH/'annotations.coco.json').read_text())
    anchors = np.array(ANCHORS)
    results = []
    for item in data['images']:
        n = item['source_frame_index']
        expected = [np.interp(n,anchors[:,0],anchors[:,d]) for d in (1,2)]
        frame = cv2.imread(str(BATCH/'images'/item['file_name']))
        box = locate(frame,expected)
        results.append({'image_id':item['id'],'frame':n,'bbox':box,'expected':expected})
    (OUT/'proposed-boxes.json').write_text(json.dumps(results,indent=2)+'\n')
    for start in range(0,len(results),25):
        sheet = np.zeros((5*280,5*256,3),np.uint8)
        for slot, result in enumerate(results[start:start+25]):
            item = data['images'][result['image_id']-1]
            frame = cv2.imread(str(BATCH/'images'/item['file_name']))
            x,y = [round(v)-32 for v in result['expected']]
            crop = cv2.resize(frame[y:y+64,x:x+64],(256,256),interpolation=cv2.INTER_NEAREST)
            if result['bbox']:
                bx,by,w,h = result['bbox']
                cv2.rectangle(crop,((bx-x)*4,(by-y)*4),((bx+w-x)*4,(by+h-y)*4),(180,0,255),1)
            sx,sy = slot%5*256,slot//5*280
            sheet[sy+24:sy+280,sx:sx+256] = crop
            cv2.putText(sheet,f"{result['frame']} {'DRAFT' if result['bbox'] else 'UNSURE'}",(sx+5,sy+18),0,.5,(255,255,255),1)
        cv2.imwrite(str(OUT/f'candidates-{start//25+1}.png'),sheet)
    print('Pixel-supported proposals:',sum(r['bbox'] is not None for r in results))
