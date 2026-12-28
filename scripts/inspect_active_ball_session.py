"""Read-only source inspection; writes derived review sheets, never controls."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from football_vision.tracking.control_review import ActiveBallReviewStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", help="Specific indices, otherwise missing-run boundaries")
    args = parser.parse_args()
    store = ActiveBallReviewStore(Path("outputs/audit-recovery-france-adaptive/20260905T080702Z"),
                                 args.session, Path("configs/france-usa-trained-ball-v3-preview.json"))
    payload = store.session_payload()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "session-snapshot.json").write_text(json.dumps(payload), encoding="utf-8")
    runs, start = [], None
    for f in payload["frames"] + [{"index":600,"guided":[1]}]:
        if not f["guided"] and start is None:
            start = f["index"]
        elif f["guided"] and start is not None:
            runs.append([start, f["index"]-1])
            start = None
    print("Guided missing intervals:", runs)
    print("Guided observations:", sum(bool(f["guided"]) for f in payload["frames"]))
    indices = ([int(i) for i in args.frames.split(",")] if args.frames else
               sorted({n for a,b in runs for n in (max(0,a-1), a, (a+b)//2, b, min(599,b+1))}))
    capture = cv2.VideoCapture(str(store.source))
    tiles = []
    known = [f for f in payload["frames"] if f["candidates"]]
    try:
        for index in indices:
            nearest = min(known, key=lambda f: abs(f["index"]-index))
            box = nearest["candidates"][0]["bbox"]
            cx, cy = round((box["x1"]+box["x2"])/2), round((box["y1"]+box["y2"])/2)
            x, y = min(1120,max(0,cx-80)), min(560,max(0,cy-80))
            capture.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot read {index}")
            crop = cv2.resize(frame[y:y+160,x:x+160],(480,480),interpolation=cv2.INTER_NEAREST)
            tile = cv2.copyMakeBorder(crop,50,0,0,0,cv2.BORDER_CONSTANT)
            cv2.putText(tile,f"FRAME {index} | origin {x},{y} scale 3x",(6,20),0,.55,(255,255,255),1)
            cv2.putText(tile,f"candidate context from frame {nearest['index']}",(6,42),0,.5,(255,255,255),1)
            tiles.append(tile)
    finally:
        capture.release()
    for batch in range(0,len(tiles),9):
        group = tiles[batch:batch+9]
        while len(group)%3:
            group.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(group[i:i+3]) for i in range(0,len(group),3)])
        cv2.imwrite(str(args.output/f"sheet-{batch//9+1}.jpg"),sheet)
    print("Frames inspected by sheets:", indices)


if __name__ == "__main__":
    main()
