"""Inspect nearby exported frame indices, without treating labels as truth."""

import json
import re
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/external-ball-neighbors"


def index(item):
    match = re.search(r"_mp4-(\d+)", item["file_name"])
    if not match:
        raise ValueError("Missing exported frame index")
    return int(match[1])


def main():
    data = json.loads(
        (ROOT / "data/external/staged-football-ball-detection-v1/annotations.coco.json").read_text()
    )
    images = {i["id"]: i for i in data["images"]}
    boxes = {a["image_id"]: a["bbox"] for a in data["annotations"]}
    OUT.mkdir(parents=True, exist_ok=True)
    evidence = []
    for target in (415, 395, 1180, 729, 937):
        item = images[target]
        peers = sorted(
            (i for i in images.values() if i["source_video_group"] == item["source_video_group"]),
            key=index,
        )
        position = peers.index(item)
        selected = peers[max(0, position - 3) : position + 4]
        panels = []
        for peer in selected:
            frame = cv2.imread(str(ROOT / peer["file_name"]))
            if frame is None:
                raise ValueError(peer["file_name"])
            x, y, w, h = boxes[peer["id"]]
            cx, cy = x + w / 2, y + h / 2
            x0, y0 = max(0, int(cx) - 80), max(0, int(cy) - 80)
            crop = frame[y0 : min(frame.shape[0], y0 + 160), x0 : min(frame.shape[1], x0 + 160)]
            marked = crop.copy()
            cv2.rectangle(
                marked,
                (round(x - x0), round(y - y0)),
                (round(x + w - x0), round(y + h - y0)),
                (255, 0, 255),
                1,
            )
            panel = np.zeros((350, 640, 3), np.uint8)
            panel[30:, :320] = cv2.resize(crop, (320, 320), interpolation=cv2.INTER_NEAREST)
            panel[30:, 320:] = cv2.resize(marked, (320, 320), interpolation=cv2.INTER_NEAREST)
            cv2.putText(
                panel,
                f"id {peer['id']} index {index(peer)} "
                + ("TARGET" if peer["id"] == target else ""),
                (5, 20),
                0,
                0.55,
                (255, 255, 255),
                1,
            )
            panels.append(panel)
        panels += [np.zeros((350, 640, 3), np.uint8)] * (8 - len(panels))
        cv2.imwrite(
            str(OUT / f"case-{target}.jpg"),
            np.vstack([np.hstack(panels[i : i + 2]) for i in range(0, 8, 2)]),
        )
        evidence.append(
            {
                "target": target,
                "neighbors": [{"id": p["id"], "export_index": index(p)} for p in selected],
            }
        )
    (OUT / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence))


if __name__ == "__main__":
    main()
