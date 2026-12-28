"""Create source-pixel context sheets for assistant ball draft inspection."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'data/annotations/soccertrack-ball-boot-correction-v1'
OUT = ROOT / 'outputs/tmp/ball-boot-draft-inspection'

if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads((BATCH / 'annotations.coco.json').read_text())
    selected = data['images'][::10] + data['images'][-1:]
    for page in range(0, len(selected), 8):
        sheet = np.zeros((4 * 380, 2 * 900, 3), np.uint8)
        for slot, item in enumerate(selected[page:page+8]):
            frame = cv2.imread(str(BATCH / 'images' / item['file_name']))
            crop = frame[500:850, 900:1800]
            x, y = slot % 2 * 900, slot // 2 * 380
            sheet[y+30:y+380, x:x+900] = crop
            cv2.putText(sheet, f"Frame {item['source_frame_index']} | crop origin 900,500", (x+8,y+22), 0, .6, (255,255,255), 1)
        cv2.imwrite(str(OUT / f'wide-{page//8+1}.jpg'), sheet)
    for start in (130, 190):
        selected = [i for i in data['images'] if i['source_frame_index'] in range(start, start+60, 10)]
        sheet = np.zeros((len(selected)*400,1600,3), np.uint8)
        for row,item in enumerate(selected):
            frame = cv2.imread(str(BATCH / 'images' / item['file_name']))
            crop = cv2.resize(frame[590:770,1000:1800],(1600,360))
            sheet[row*400+40:(row+1)*400] = crop
            for x in range(1000,1800,100):
                cv2.putText(sheet, f'{x}', ((x-1000)*2,row*400+35), 0,.6,(255,255,255),1)
            cv2.putText(sheet, f"FRAME {item['source_frame_index']} y590-770", (650,row*400+20),0,.6,(255,255,0),1)
        cv2.imwrite(str(OUT / f'zoom-{start}.png'),sheet)
    for n in (140,150,160,170,180,190,240,249):
        item = next(i for i in data['images'] if i['source_frame_index']==n)
        frame = cv2.imread(str(BATCH/'images'/item['file_name']))
        crop = frame[400:770,1000:1900].copy()
        for x in range(100,900,100):
            cv2.line(crop,(x,0),(x,370),(90,70,30),1)
            cv2.putText(crop,str(x+1000),(x,15),0,.4,(255,255,255),1)
        for y in range(50,370,50):
            cv2.line(crop,(0,y),(900,y),(90,70,30),1)
            cv2.putText(crop,str(y+400),(0,y),0,.4,(255,255,255),1)
        cv2.imwrite(str(OUT/f'grid-{n}.png'),cv2.resize(crop,(1800,740)))
