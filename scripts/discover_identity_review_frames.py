"""Render local source pixels for manual inspection; no automatic ground truth."""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/identity-partial-discovery-v1"


def main():
    OUT.mkdir(exist_ok=False)
    batch = ROOT / "data/annotations/mettarfs-new-video-ball-300-20261001"
    coco = json.loads((batch / "annotations.coco.json").read_text())
    # Scan the existing full-source cache: original Desktop videos are unavailable.
    candidates = coco["images"][::8]
    for start in range(0, len(candidates), 8):
        sheet = np.zeros((4 * 390, 2 * 640, 3), dtype=np.uint8)
        for j, image in enumerate(candidates[start:start + 8]):
            pixels = cv2.imread(str(batch / "images" / image["file_name"]))
            tile = cv2.resize(pixels, (640, 360))
            y, x = (j // 2) * 390, (j % 2) * 640
            sheet[y:y + 360, x:x + 640] = tile
            cv2.putText(sheet, f"ID {image['id']}  t={image['source_timestamp_seconds']:.1f}s",
                        (x + 8, y + 382), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
        cv2.imwrite(str(OUT / f"metta-{start:03d}.jpg"), sheet)
    print(OUT)


if __name__ == "__main__":
    main()
