"""Manually read source-pixel ball centers; drafts only, not ground truth."""
import json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'data/annotations/ball-fresh-soccertrack-100-v1'
OUT = ROOT / 'outputs/fresh-hardcase-pool-v1/night-manual'

GROUPS = [
    (10, [(2749.5,644)], 10,8),
    (11, [(2417.5,587),(2420.5,587),(2422.5,584.5),(2425,586),
          (2427.5,586),(2432,586),(2436.5,586.5),(2442.5,588),
          (2446.5,589),(2450.5,590.5)], 7,7),
    (21, [(2950,698.5),(2950,697.5),(2949,697.5),(2949,697),
          (2948.5,697.5),(2948.5,697.5),(2947,697.5),(2947,697.5),
          (2946,697.5),(2946,697.5)], 8,8),
    (31, [(2643.5,658.5),(2641.5,658),(2640.5,657.5),(2643,657.5),
          (2647,657),(2651,656),(2653,655.5),(2656,655),
          (2664.7,649),(2677,638.3)], 9,8),
    (41, [(1350,647),(1351.5,647),(1355,646.5),(1358.5,645),
          (1360.5,643.5),(1362.5,642),(1367,638.5),(1371.5,638.5),
          (1377,636.5),(1380,635)], 7,7),
    (51, [(479,1030),(485.5,1025.5),(489,1024),(491,1017),
          (496,1012),(502.5,1008),(506,1004.5),(509.5,1002.5),
          (513.5,998),(518,994)], 9,9),
    (71, [(880,816),(880,816),(880,816),(880,816),(880.5,816),
          (881,816),(881.5,816),(882,816),(882,816),(884,815.7)], 9,9),
    (81, [(1974.5,579),(1969,580),(1961,582.5),(1953.5,584),
          (1949.5,585),(1945.5,586.5),(1947.5,585.5),(1971.5,581.5),
          (1986.5,580),(2001.5,579.5)], 9,7),
    (94, [(1452,662),(1432,664),(1413,671),(1400,677.5),
          (1389,680.5),(1373,686.5),(1358,691)], 10,10),
]

def decisions():
    result = {}
    for start, centers, w,h in GROUPS:
        for n,(x,y) in enumerate(centers,start):
            visibility = 'visible_clear'
            if 21 <= n <= 30 or 71 <= n <= 78:
                visibility = 'visible_stationary'
            if n in (50,54,55,79,80):
                visibility = 'visible_partial'
            if n >= 94 or n in (10,39,40):
                visibility = 'visible_blurred'
            result[str(n)] = {'bbox':[x-w/2,y-h/2,w,h],
                              'visibility':visibility,'source_annotation_id':None,
                              'reason':'assistant_temporally_supported_manual_visual_box_verify_bounds_and_visibility'}
    return result

def main():
    data = json.loads((BATCH/'annotations.coco.json').read_text())
    images = {i['id']:i for i in data['images']}
    boxes = decisions()
    (OUT/'manual-boxes.json').write_text(json.dumps({'human_approved':False,'drafts':boxes,
        'uncertain_image_ids':list(range(61,71))+[91,92,93],
        'preserve_human_image_ids':list(range(1,10))},indent=2))
    panels=[]
    for key,draft in boxes.items():
        item=images[int(key)]
        im=cv2.imread(str(BATCH/'images'/item['file_name']))
        x,y,w,h=draft['bbox']; cx=round(x+w/2);cy=round(y+h/2)
        crop=im[cy-24:cy+24,cx-24:cx+24].copy()
        cv2.rectangle(crop,(round(x-cx+24)-1,round(y-cy+24)-1),
                      (round(x+w-cx+24)+1,round(y+h-cy+24)+1),(255,0,255),1)
        panel=np.zeros((220,192,3),np.uint8)
        panel[28:]=cv2.resize(crop,(192,192),interpolation=cv2.INTER_NEAREST)
        cv2.putText(panel,f'I{key} {cx},{cy}',(3,20),0,.45,(255,255,255),1)
        panels.append(panel)
    for start in range(0,len(panels),20):
        chunk=panels[start:start+20]
        chunk += [np.zeros_like(panels[0])]*(20-len(chunk))
        cv2.imwrite(str(OUT/f'box-qa-{start//20+1}.jpg'),np.vstack([np.hstack(chunk[k:k+4]) for k in range(0,20,4)]))
    print(f'{len(boxes)} manual drafts rendered for visual verification')

if __name__ == '__main__':
    main()
