"""Render every added observation; never turn predicted boxes into training labels."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/experiments/motion-detail-replay-v1"
VIDEO = ROOT/"data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4"


def main():
    global OUT,VIDEO
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video",type=Path,default=VIDEO)
    parser.add_argument("--output-dir",type=Path,default=OUT)
    args = parser.parse_args()
    OUT,VIDEO = args.output_dir.resolve(),args.video.resolve()
    additions = json.loads((OUT/"new-observations.json").read_text())
    folder = OUT/"visual"
    folder.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    cards,ledger = [],[]
    try:
        for item in additions:
            index = item["image_id"]
            cap.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,frame = cap.read()
            if not ok:
                raise ValueError(f"Frame unavailable: {index}")
            x,y,w,h = item["bbox"]
            panel = np.full((370,960,3),22,dtype=np.uint8)
            for col,size in enumerate((320,96,96)):
                left = max(0,min(frame.shape[1]-size,round(x+w/2-size/2)))
                top = max(0,min(frame.shape[0]-size,round(y+h/2-size/2)))
                crop = frame[top:top+size,left:left+size].copy()
                if col != 1:
                    cv2.rectangle(crop,(round(x-left),round(y-top)),(round(x+w-left),round(y+h-top)),(255,255,0),1)
                panel[40:360,col*320:col*320+320] = cv2.resize(crop,(320,320),interpolation=cv2.INTER_NEAREST)
            cv2.putText(panel,f"frame {index} score {item['score']:.3f} crop {item['crop_verifier_ball_score']:.3f}",
                        (6,26),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1)
            cv2.imwrite(str(folder/f"frame-{index:04d}.png"),panel)
            cards.append(panel)
            ledger.append({"frame":index,"reviewed_by_human":False,"proposed_bbox":item["bbox"]})
    finally:
        cap.release()
    for offset in range(0,len(cards),5):
        cv2.imwrite(str(folder/f"all-additions-{offset//5+1:02d}.png"),np.vstack(cards[offset:offset+5]))
    _write_json_atomic(folder/"ledger.json",ledger)
    print(f"Rendered {len(cards)} new observations")


if __name__ == "__main__":
    main()
