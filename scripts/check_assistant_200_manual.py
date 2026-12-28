"""Render each manually placed draft box at 4x native resolution for checking."""

import json
from pathlib import Path

import cv2
import numpy as np
from assistant_200_decisions import MANUAL

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/assistant-200-20260910"

for name, boxes in MANUAL.items():
    batch = ROOT / f"data/annotations/ball-assistant-{name}-100-v1"
    data = json.loads((batch / "annotations.coco.json").read_text())
    items = {i["id"]: i for i in data["images"]}
    panels = []
    for n, b in boxes.items():
        im = cv2.imread(str(batch / "images" / items[n]["file_name"]))
        x, y, w, h = b
        left = int(x + w / 2) - 40
        top = int(y + h / 2) - 40
        crop = cv2.resize(
            im[top : top + 80, left : left + 80], (320, 320), interpolation=cv2.INTER_NEAREST
        )
        cv2.rectangle(
            crop,
            (int((x - left) * 4), int((y - top) * 4)),
            (int((x + w - left) * 4), int((y + h - top) * 4)),
            (255, 0, 255),
            1,
        )
        panel = cv2.copyMakeBorder(crop, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(panel, f"{name} ID {n} {left},{top}", (4, 21), 0, 0.48, (255, 255, 255), 1)
        panels.append(panel)
    for start in range(0, len(panels), 8):
        chunk = panels[start : start + 8]
        chunk += [np.zeros_like(panels[0]) for _ in range(8 - len(chunk))]
        grid = np.vstack([np.hstack(chunk[k : k + 4]) for k in (0, 4)])
        cv2.imwrite(str(OUT / f"{name}-manual-check-{start // 8 + 1}.jpg"), grid)
print("Manual box check sheets ready")
