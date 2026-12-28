"""Render exact training boxes on unmodified-image close-ups for visual QA."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.batch / "annotations.reviewed.coco.json").read_text(encoding="utf-8"))
    boxes = {a["image_id"]:a["bbox"] for a in data["annotations"]}
    tiles = []
    for record in data["images"]:
        pixels = cv2.imread(str(args.batch / "images" / record["file_name"]))
        if pixels is None:
            raise ValueError("Missing training image")
        x,y,w,h = boxes[record["id"]]
        left = max(0,min(pixels.shape[1]-64,round(x+w/2)-32))
        top = max(0,min(pixels.shape[0]-64,round(y+h/2)-32))
        tile = cv2.resize(pixels[top:top+64,left:left+64],(256,256),interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(tile,(round((x-left)*4),round((y-top)*4)),
                      (round((x+w-left)*4),round((y+h-top)*4)),(255,0,255),1)
        tile = cv2.copyMakeBorder(tile,40,0,0,0,cv2.BORDER_CONSTANT)
        label = "Your box" if record["review_source"] == "human_drawn_control" else "Approved AI box"
        cv2.putText(tile,f"Frame {record['source_frame_index']}",(6,16),0,.45,(255,255,255),1)
        cv2.putText(tile,label,(6,34),0,.4,(255,255,255),1)
        tiles.append(tile)
    while len(tiles)%5:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i+5]) for i in range(0,len(tiles),5)])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(args.output),sheet):
        raise RuntimeError("Could not save inspection sheet")
