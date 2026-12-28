"""Render every source frame with a magnified, coordinate-labelled ball region."""
from pathlib import Path
import json
import cv2
import numpy as np
import argparse

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'data/annotations/infactory-research-review-v1/b0558318-3605-4d54-9930-41c77fd4b20a'
OUT = ROOT / 'outputs/infactory-research-review-v1/frame-audit-160'


def main():
    global BATCH, OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',type=Path,default=BATCH)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--drafts',action='store_true')
    args=parser.parse_args()
    BATCH,OUT=args.batch,args.out
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads((BATCH / 'annotations.coco.json').read_text())
    anns = {}
    for ann in data['annotations']:
        anns.setdefault(ann['image_id'], []).append(ann['bbox'])
    if args.drafts:
        drafts=json.loads((BATCH/'review-drafts.json').read_text())['drafts']
        anns={int(k):[v['bbox']] for k,v in drafts.items() if v['bbox'] is not None}
    images = data['images']
    for offset in range(0, len(images), 16):
        sheet = np.full((4 * 230, 4 * 480, 3), 24, np.uint8)
        for index, im in enumerate(images[offset:offset+16]):
            pixels = cv2.imread(str(BATCH / 'images' / im['file_name']))
            boxes = anns.get(im['id'], [])
            panel = np.full((230, 480, 3), 24, np.uint8)
            small = cv2.resize(pixels, (320, 180))
            for box in boxes:
                x,y,w,h = box
                cv2.rectangle(small, (round(x/4), round(y/4)), (round((x+w)/4), round((y+h)/4)), (255,0,255), 1)
            panel[25:205, :320] = small
            text = f"#{im['id']} f{im['source_frame_index']} boxes={len(boxes)}"
            cv2.putText(panel, text, (5,18), 0, .48, (255,255,255), 1)
            if boxes:
                x,y,w,h=boxes[0]
                side=max(80, int(max(w,h)*3))
                cx,cy=x+w/2,y+h/2
                x0=max(0,min(pixels.shape[1]-side,int(cx-side/2)))
                y0=max(0,min(pixels.shape[0]-side,int(cy-side/2)))
                crop=pixels[y0:y0+side,x0:x0+side].copy()
                cv2.rectangle(crop,(round(x-x0),round(y-y0)),(round(x+w-x0),round(y+h-y0)),(255,0,255),1)
                panel[30:190,320:480]=cv2.resize(crop,(160,160),interpolation=cv2.INTER_NEAREST)
                label=f"xywh {x:.1f},{y:.1f},{w:.1f},{h:.1f}"
                cv2.putText(panel,label,(5,222),0,.43,(220,220,220),1)
            r,c=divmod(index,4)
            sheet[r*230:(r+1)*230,c*480:(c+1)*480]=panel
        path=OUT/f'sheet-{offset+1:03d}-{min(offset+16,len(images)):03d}.jpg'
        cv2.imwrite(str(path),sheet,[cv2.IMWRITE_JPEG_QUALITY,95])
        print(path)

    for offset in range(0, len(images), 16):
        sheet = np.full((4*300,4*256,3),24,np.uint8)
        for index, im in enumerate(images[offset:offset+16]):
            pixels=cv2.imread(str(BATCH/'images'/im['file_name']))
            boxes=anns.get(im['id'],[])
            if boxes:
                x,y,w,h=boxes[0]
                side=max(36,int(max(w,h)*1.8))
                cx,cy=x+w/2,y+h/2
            else:
                side=120;cx,cy=750,195
            x0=max(0,min(pixels.shape[1]-side,int(cx-side/2)))
            y0=max(0,min(pixels.shape[0]-side,int(cy-side/2)))
            panel=np.full((300,256,3),24,np.uint8)
            panel[24:280]=cv2.resize(pixels[y0:y0+side,x0:x0+side],(256,256),interpolation=cv2.INTER_NEAREST)
            cv2.putText(panel,f"#{im['id']} origin {x0},{y0} side {side}",(2,16),0,.40,(255,255,255),1)
            if boxes:
                cv2.putText(panel,f"old {x:g},{y:g},{w:g},{h:g}",(2,295),0,.42,(255,255,255),1)
            r,c=divmod(index,4)
            sheet[r*300:(r+1)*300,c*256:(c+1)*256]=panel
        cv2.imwrite(str(OUT/f'detail-{offset+1:03d}-{min(offset+16,len(images)):03d}.jpg'),sheet)


if __name__=='__main__':
    main()
