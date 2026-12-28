"""Review evidence only: no automatic label decisions."""

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/fresh-hardcase-pool-v1/review"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for name in ("france", "soccertrack"):
        folder = ROOT / f"data/annotations/ball-fresh-{name}-100-v1"
        data = json.loads((folder / "annotations.coco.json").read_text())
        images = {i["id"]: i for i in data["images"]}
        panels = []
        for a in data["annotations"]:
            i = images[a["image_id"]]
            im = cv2.imread(str(folder / "images" / i["file_name"]))
            x, y, w, h = a["bbox"]
            radius = max(48, int(max(w, h) * 1.5))
            left = max(0, int(x + w / 2) - radius)
            top = max(0, int(y + h / 2) - radius)
            crop = im[
                top : min(im.shape[0], top + 2 * radius), left : min(im.shape[1], left + 2 * radius)
            ].copy()
            # Outline lightly; keep the object itself unmarked.
            cv2.rectangle(
                crop,
                (round(x - left) - 2, round(y - top) - 2),
                (round(x + w - left) + 2, round(y + h - top) + 2),
                (255, 0, 255),
                1,
            )
            tile = np.zeros((250, 256, 3), np.uint8)
            tile[26:250, :224] = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_NEAREST)
            cv2.putText(tile, f"I{i['id']} A{a['id']}", (3, 18), 0, 0.5, (255, 255, 255), 1)
            panels.append(tile)
            index.append(
                {
                    "source": name,
                    "image_id": i["id"],
                    "annotation_id": a["id"],
                    "sheet": len(panels) // 24 + int(len(panels) % 24 > 0),
                }
            )
        for start in range(0, len(panels), 24):
            chunk = panels[start : start + 24]
            chunk += [np.zeros_like(panels[0])] * (24 - len(chunk))
            cv2.imwrite(
                str(OUT / f"{name}-{start // 24 + 1}.jpg"),
                np.vstack([np.hstack(chunk[k : k + 4]) for k in range(0, 24, 4)]),
            )
        proposed = {a["image_id"] for a in data["annotations"]}
        missing = [i["id"] for i in data["images"] if i["id"] not in proposed]
        print(name, len(panels), "proposals; no proposals on images", missing)
    (OUT / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
