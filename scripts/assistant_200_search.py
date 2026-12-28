"""Render unlabelled search regions for visual inspection, never automatic labels."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from assistant_200_decisions import FRANCE, SOCCERTRACK

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/assistant-200-20260910"


def main(name, scene):
    batch = ROOT / f"data/annotations/ball-assistant-{name}-100-v1"
    data = json.loads((batch / "annotations.coco.json").read_text())
    ann = {a["id"]: a for a in data["annotations"]}
    selected = FRANCE if name == "france" else SOCCERTRACK
    rows = []
    mapping = []
    for item in data["images"][(scene - 1) * 25 : scene * 25]:
        n = item["id"]
        im = cv2.imread(str(batch / "images" / item["file_name"]))
        if name == "soccertrack" and scene < 4:
            x, y, w, h = {
                1: (2500, 570, 660, 400),
                2: (1550, 520, 850, 260),
                3: (440, 700, 800, 420),
            }[scene]
            scale = 1
        else:
            nearby = [k for k in selected if (k - 1) // 25 == (n - 1) // 25]
            before = max([k for k in nearby if k <= n], default=min(nearby))
            after = min([k for k in nearby if k >= n], default=max(nearby))

            def center(k):
                b = ann[selected[k]]["bbox"]
                return np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])

            frac = 0 if before == after else (n - before) / (after - before)
            cx, cy = center(before) * (1 - frac) + center(after) * frac
            w = h = 120
            x = max(0, min(im.shape[1] - w, round(cx) - 60))
            y = max(0, min(im.shape[0] - h, round(cy) - 60))
            scale = 3
            if name == "france" and scene == 2 and n <= 31:
                x, y, w, h, scale = 0, 130, 240, 140, 2
        crop = cv2.resize(
            im[y : y + h, x : x + w], (w * scale, h * scale), interpolation=cv2.INTER_NEAREST
        )
        panel = cv2.copyMakeBorder(crop, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(
            panel, f"ID {n} origin {x},{y} scale {scale}", (5, 22), 0, 0.55, (255, 255, 255), 1
        )
        rows.append(panel)
        mapping.append({"id": n, "origin": [x, y], "scale": scale})
    # Individual crop files give exact display-to-source coordinates.
    for panel, m in zip(rows, mapping):
        cv2.imwrite(str(OUT / f"{name}-search-{m['id']:03}.jpg"), panel)
    for offset in range(0, 25, 5):
        chunk = rows[offset : offset + 5]
        width = max(r.shape[1] for r in chunk)
        padded = [
            cv2.copyMakeBorder(r, 0, 0, 0, width - r.shape[1], cv2.BORDER_CONSTANT) for r in chunk
        ]
        cv2.imwrite(
            str(OUT / f"{name}-search-scene{scene}-{offset // 5 + 1}.jpg"), np.vstack(padded)
        )
    print(name, scene, "search regions ready")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("scene", type=int)
    a = p.parse_args()
    main(a.name, a.scene)
