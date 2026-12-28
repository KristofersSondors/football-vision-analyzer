"""Paired pilot using full frames and six tiles, independent of labels."""

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from football_vision.detection.rfdetr import _tile_bounds

ROOT = Path("outputs/player-tracking")
BASE = ROOT / "expanded-player-training-v1"
OUT = ROOT / "detector-large-v18"
CLIPS = ("118575", "132831")
STARTS = (0, 1450, 2900)
WEIGHT = OUT / "rf-detr-large-2026.pth"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    from rfdetr import RFDETRLarge

    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    plan = json.loads((BASE / "locked-plan.json").read_text())
    with WEIGHT.open("rb") as f:
        assert hashlib.file_digest(f, "md5").hexdigest() == "5cb72153541cbcb9aa6efa26222acc75"
    detector = RFDETRLarge(resolution=896, pretrain_weights=str(WEIGHT.resolve()))
    detector.inference(dtype=torch.float16, batch_size=7)
    print("ready", flush=True)
    videos = {m: Path(plan["sources"][m]["video"]) for m in CLIPS}
    for m, path in videos.items():
        assert sha(path) == plan["sources"][m]["video_sha256"]
    for start in STARTS:
        for m in CLIPS:
            path = OUT / f"{m}-{start}.npz"
            if path.exists():
                continue
            begin = time.monotonic()
            cap = cv2.VideoCapture(str(videos[m]))
            cap.set(1, start)
            detections = []
            for frame in range(start, start + 100):
                ok, bgr = cap.read()
                assert ok and round(cap.get(1)) == frame + 1
                img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                h, w = img.shape[:2]
                bounds = [
                    (0, 0, w, h),
                    *_tile_bounds(
                        frame_width=w, frame_height=h, rows=2, columns=3, overlap_ratio=0.15
                    ),
                ]
                images = [img[y:b, x:r] for x, y, r, b in bounds]
                with torch.inference_mode():
                    results = detector.predict(images, threshold=0.1)
                assert len(results) == len(images) == 7
                for tile, (res, (x, y, r, b)) in enumerate(zip(results, bounds)):
                    for box, score, cls in zip(res.xyxy, res.confidence, res.class_id):
                        if int(cls) != 1:
                            continue
                        l, t, u, v = map(float, box)
                        l, t, u, v = max(l, 0) + x, max(t, 0) + y, min(u + x, r), min(v + y, b)
                        if u > l and v > t:
                            detections.append([frame, l, t, u, v, float(score), tile])
                if frame == start or (frame + 1) % 25 == 0:
                    print(m, frame, len(detections), round(time.monotonic() - begin, 1), flush=True)
            cap.release()
            np.savez(
                path,
                rows=np.asarray(detections),
                frames=np.arange(start, start + 100),
                weight=sha(WEIGHT),
                seconds=time.monotonic() - begin,
            )


if __name__ == "__main__":
    main()
