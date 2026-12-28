"""Create candidate/context sheets for explicit assistant visual review."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/assistant-200-20260910"


def main(name):
    batch = ROOT / f"data/annotations/ball-assistant-{name}-100-v1"
    data = json.loads((batch / "annotations.coco.json").read_text())
    grouped = {i["id"]: [] for i in data["images"]}
    for a in data["annotations"]:
        grouped[a["image_id"]].append(a)
    rows = []
    for item in data["images"]:
        im = cv2.imread(str(batch / "images" / item["file_name"]))
        panel = np.zeros((170, 896, 3), np.uint8)
        overview = cv2.resize(im, (256, 128))
        panel[30:158, :256] = overview
        cv2.putText(
            panel,
            f"ID {item['id']} f{item['source_frame_index']}",
            (4, 21),
            0,
            0.5,
            (255, 255, 255),
            1,
        )
        for slot, a in enumerate(grouped[item["id"]][:4]):
            x, y, w, h = a["bbox"]
            cx, cy = x + w / 2, y + h / 2
            left = max(0, min(im.shape[1] - 64, round(cx) - 32))
            top = max(0, min(im.shape[0] - 64, round(cy) - 32))
            crop = cv2.resize(
                im[top : top + 64, left : left + 64], (160, 128), interpolation=cv2.INTER_NEAREST
            )
            cv2.rectangle(
                crop,
                (round((x - left) * 2.5), round((y - top) * 2)),
                (round((x + w - left) * 2.5), round((y + h - top) * 2)),
                (255, 0, 255),
                1,
            )
            px = 256 + slot * 160
            panel[30:158, px : px + 160] = crop
            cv2.putText(
                panel, f"A{a['id']} {a['score']:.2f}", (px + 3, 20), 0, 0.43, (255, 255, 255), 1
            )
            cv2.circle(
                panel,
                (round(cx / im.shape[1] * 256), 30 + round(cy / im.shape[0] * 128)),
                3,
                (255, 0, 255),
                1,
            )
        rows.append(panel)
    for n in range(10):
        cv2.imwrite(
            str(OUT / f"{name}-candidates-{n + 1:02d}.jpg"), np.vstack(rows[n * 10 : n * 10 + 10])
        )
    print(name, "10 sheets ready", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", choices=["france", "soccertrack"])
    a = p.parse_args()
    main(a.source)
