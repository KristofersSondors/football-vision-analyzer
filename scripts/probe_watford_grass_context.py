"""Read-only diagnostic of green field context around proposed ball boxes."""

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/watford-spaced-test-review-250-20260929-v1"
data = json.loads((BATCH / "annotations.coco.json").read_text())
images = {image["id"]: image for image in data["images"]}
annotations = {annotation["id"]: annotation for annotation in data["annotations"]}
drafts = json.loads((BATCH / "review-drafts-temporal-candidate.json").read_text())["drafts"]


def green_fraction(image_id: int, box: list[float]) -> float:
    image = images[image_id]
    pixels = cv2.imread(str(BATCH / "images" / image["file_name"]))
    x, y, width, height = box
    cx, cy = int(x + width / 2), int(y + height / 2)
    crop = pixels[max(0, cy - 18):min(pixels.shape[0], cy + 19),
                  max(0, cx - 18):min(pixels.shape[1], cx + 19)]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    green = (hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 35)
    return float(np.mean(green))


for image_id in (1, 25, 28, 35, 85, 100, 126, 150, 192, 225, 240):
    draft = drafts[str(image_id)]
    print(image_id, round(green_fraction(image_id, draft["bbox"]), 3))

print("all selected")
for image_id, draft in drafts.items():
    if draft["bbox"] is not None:
        print(image_id, round(green_fraction(int(image_id), draft["bbox"]), 3))
