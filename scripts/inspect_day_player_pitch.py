"""Annotation-free source frame and ruler for a scene-specific pitch boundary."""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/player-tracking/day-pitch-calibration-v1"
VIDEO = ROOT / "data/external/player-identities/soccertrack-multimatch-v1/118575/118575.mp4"


def main():
    OUT.mkdir(exist_ok=False)
    capture = cv2.VideoCapture(str(VIDEO))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, 1500)
        ok, frame = capture.read()
        if not ok:
            raise ValueError("Cannot decode calibration frame")
    finally:
        capture.release()
    cv2.imwrite(str(OUT / "source-frame-1500.jpg"), frame)
    image = cv2.resize(frame, (2048, 540))
    for fraction in np.arange(0.05, 1, 0.05):
        x = round(fraction * image.shape[1])
        cv2.line(image, (x, 0), (x, 539), (150, 150, 150), 1)
        cv2.putText(
            image,
            f"{fraction:.2f}",
            (x + 2, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            1,
        )
        y = round(fraction * image.shape[0])
        cv2.line(image, (0, y), (2047, y), (150, 150, 150), 1)
        cv2.putText(
            image, f"{fraction:.2f}", (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1
        )
    cv2.imwrite(str(OUT / "ruler.jpg"), image)


if __name__ == "__main__":
    main()
