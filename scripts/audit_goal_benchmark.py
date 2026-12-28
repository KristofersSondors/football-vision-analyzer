"""Render every published reference box for benchmark validity inspection."""

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset/valid"
OUT = ROOT / "outputs/training-experiments/ball-goal-v1/benchmark-audit"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.loads((DATA / "_annotations.coco.json").read_text())
    anns = {a["image_id"]: a for a in data["annotations"]}
    for offset in range(0, len(data["images"]), 16):
        sheet = np.full((4 * 230, 4 * 300, 3), 25, np.uint8)
        for j, im in enumerate(data["images"][offset : offset + 16]):
            px = cv2.imread(str(DATA / im["file_name"]))
            x, y, w, h = anns[im["id"]]["bbox"]
            side = max(40, int(max(w, h) * 2.5))
            x0 = max(0, min(px.shape[1] - side, int(x + w / 2 - side / 2)))
            y0 = max(0, min(px.shape[0] - side, int(y + h / 2 - side / 2)))
            crop = px[y0 : y0 + side, x0 : x0 + side].copy()
            cv2.rectangle(
                crop,
                (round(x - x0), round(y - y0)),
                (round(x + w - x0), round(y + h - y0)),
                (255, 0, 255),
                1,
            )
            panel = np.full((230, 300, 3), 25, np.uint8)
            panel[24:214, 55:245] = cv2.resize(crop, (190, 190), interpolation=cv2.INTER_NEAREST)
            label = f"#{im['id']} {im['file_name'].split('-')[2]} {w:.0f}x{h:.0f}"
            cv2.putText(panel, label, (4, 17), 0, 0.43, (255, 255, 255), 1)
            r, c = divmod(j, 4)
            sheet[r * 230 : (r + 1) * 230, c * 300 : (c + 1) * 300] = panel
        cv2.imwrite(str(OUT / f"gt-{offset + 1:03d}.jpg"), sheet)
    counts = Counter(im["file_name"].split("-")[2].split("_")[0] for im in data["images"])
    print(dict(counts))
    wrong_path = OUT.parent / "zoom-wrong-object-audit.json"
    if wrong_path.exists():
        wrong = json.loads(wrong_path.read_text())["frames"]
        for row in wrong:
            im = row["image"]
            px = cv2.imread(str(DATA / im["file_name"]))
            for name, box in [("prediction", row["prediction"]["bbox"]), ("truth", row["truth"])]:
                x, y, w, h = box
                side = max(80, int(max(w, h) * 4))
                left = max(0, min(px.shape[1] - side, int(x + w / 2 - side / 2)))
                top = max(0, min(px.shape[0] - side, int(y + h / 2 - side / 2)))
                crop = px[top : top + side, left : left + side]
                cv2.imwrite(
                    str(OUT / f"wrong-{im['id']}-{name}.jpg"),
                    cv2.resize(crop, (400, 400), interpolation=cv2.INTER_NEAREST),
                )


if __name__ == "__main__":
    main()
