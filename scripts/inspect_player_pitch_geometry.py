"""Visual diagnostic only: the fixed polygon on four already exposed frames."""

import cv2
import numpy as np
from benchmark_player_motion_candidates import BASE, ROOT, VIDEO

from football_vision.common.config import load_config


def main():
    out = BASE / "pitch-geometry-audit-v1"
    out.mkdir(parents=True, exist_ok=False)
    config = load_config(ROOT / "configs/player-high-detail-night.json")
    cap = cv2.VideoCapture(str(VIDEO))
    images = []
    try:
        for index in [0, 4500, 5250, 5750]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = cap.read()
            if not ok:
                raise RuntimeError("Could not decode diagnostic frame")
            polygon = np.asarray(
                [
                    [x * image.shape[1], y * image.shape[0]]
                    for x, y in config.field_filter.normalized_polygon
                ],
                np.int32,
            )
            cv2.polylines(image, [polygon], True, (255, 255, 255), 3)
            image = cv2.resize(image, (1280, 636))
            cv2.putText(
                image,
                f"FRAME {index} - white: configured fixed pitch polygon",
                (20, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            cv2.imwrite(str(out / f"frame-{index}.jpg"), image)
            images.append(image)
    finally:
        cap.release()
    cv2.imwrite(
        str(out / "comparison.jpg"), np.vstack([np.hstack(images[:2]), np.hstack(images[2:])])
    )


if __name__ == "__main__":
    main()
