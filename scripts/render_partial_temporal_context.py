"""Render neighboring validation frames for manual diagnosis, without changing labels."""
import json

import cv2
import numpy as np
from inspect_current_partial_misses import OUT, ROOT, crop_bounds


def main():
    folder = ROOT / "data/processed/football-ball-partial-identity-approved-v1/valid"
    data = json.loads((folder / "_annotations.coco.json").read_text())
    images = {i["id"]:i for i in data["images"]}
    boxes = {a["image_id"]:a["bbox"] for a in data["annotations"]}
    groups = ([11,12,13,14,15,16,17], [44,45,46,47,48,49,50],
              [64,65,66,67,69,71,72,73,74,75,76], [86,87,88,89,90,91,92],
              [96,97,98,99,100,101,102])
    for index, ids in enumerate(groups,1):
        tiles = []
        for idx in ids:
            item = images[idx]
            frame = cv2.imread(str(folder/item["file_name"]))
            if idx not in boxes:
                continue
            x1,y1,x2,y2 = crop_bounds(item["width"],item["height"],boxes[idx],320)
            view = cv2.resize(frame[y1:y2,x1:x2],(320,320),interpolation=cv2.INTER_NEAREST)
            panel = np.full((355,320,3),22,dtype=np.uint8)
            panel[35:,:] = view
            cv2.putText(panel,f"id {idx}, frame {item['source_frame_index']}",(5,23),
                        cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            tiles.append(panel)
        tiles += [np.zeros_like(tiles[0])] * ((-len(tiles))%4)
        sheet = np.vstack([np.hstack(tiles[j:j+4]) for j in range(0,len(tiles),4)])
        cv2.imwrite(str(OUT / f"visual/temporal-{index:02d}.png"),sheet)
    print("Rendered all five temporal groups; no labels written")


if __name__ == "__main__":
    main()
