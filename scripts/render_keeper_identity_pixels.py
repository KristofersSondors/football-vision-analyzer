"""Magnify cached native keeper and spare regions for explicit visual annotation."""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/keeper-training-discovery-20260925"
OUT = ROOT / "outputs/identity-partial-discovery-v1"


def main():
    paths = sorted(SOURCE.glob("amateur-native-*.png"))
    for start in range(0, len(paths), 6):
        sheet = np.zeros((3 * 440, 2 * 620, 3), dtype=np.uint8)
        for j, path in enumerate(paths[start:start + 6]):
            px = cv2.imread(str(path))
            active = cv2.resize(px[460:650, 860:1060], (400, 380), interpolation=cv2.INTER_NEAREST)
            spare = cv2.resize(px[560:650, 140:230], (180, 180), interpolation=cv2.INTER_NEAREST)
            y, x = (j // 2) * 440, (j % 2) * 620
            sheet[y:y+380, x:x+400] = active
            sheet[y:y+180, x+420:x+600] = spare
            cv2.putText(sheet, path.stem, (x+5,y+415), cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),1)
        cv2.imwrite(str(OUT / f"native-keeper-{start:02d}.jpg"), sheet)


if __name__ == "__main__":
    main()
