"""Contact sheets for inspecting pending sources without changing their labels."""

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/training-experiments/infactory-reviewed-160-v1/scout"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for clip, stride in [
        ("0f8fc039-1fc2-4cd5-ae78-3dcd0f7cc7e1", 8),
        ("2e3b6c35-72de-4135-8fab-d55ff4a6eb23", 20),
    ]:
        batch = ROOT / "data/annotations/infactory-research-review-v1" / clip
        data = json.loads((batch / "annotations.coco.json").read_text())
        selected = data["images"][::stride]
        for offset in range(0, len(selected), 16):
            sheet = np.full((4 * 210, 4 * 320, 3), 20, np.uint8)
            for j, im in enumerate(selected[offset : offset + 16]):
                px = cv2.imread(str(batch / "images" / im["file_name"]))
                panel = np.full((210, 320, 3), 20, np.uint8)
                panel[25:205] = cv2.resize(px, (320, 180))
                cv2.putText(
                    panel,
                    f"#{im['id']} {im['published_visibility']}",
                    (3, 18),
                    0,
                    0.45,
                    (255, 255, 255),
                    1,
                )
                row, col = divmod(j, 4)
                sheet[row * 210 : (row + 1) * 210, col * 320 : (col + 1) * 320] = panel
            path = OUT / f"{clip[:8]}-{offset}.jpg"
            cv2.imwrite(str(path), sheet)
            print(path)


if __name__ == "__main__":
    main()
