"""Independent full clip using full frames and six tiles, independent of labels."""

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
D = Path("outputs/research/holdout-v29")
M = "132877"
N = 5958
CLIPS = (M,)
STARTS = tuple(range(0, N, 100))
VIDEO = D / f"{M}.mp4"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    import sys
    from rfdetr import RFDETR, RFDETRLarge, RFDETRSmall

    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    name = sys.argv[1]
    OUT = D / name
    OUT.mkdir(exist_ok=True)
    videos = {M: VIDEO}
    assert sha(VIDEO) == "2a9e204cec07e0198960d47be7b2d8afaa6e59ff14cbfbcb9973a9375d19711d"
    if name == "small":
        receipt = json.loads((BASE / "candidate.json").read_text())
        digest = sha(Path(receipt["checkpoint"]))
        assert digest == receipt["sha256"]
        detector = RFDETR.from_checkpoint(receipt["checkpoint"], resolution=896)
        assert list(detector.class_names) == ["football_player"]
    elif name == "coco":
        detector = RFDETRSmall(resolution=896)
        digest = "coco-small"
    else:
        folder, record, file = {
            "v19": ("football-large-v19", "epoch-4.json", "epoch-4.pth"),
            "v21": ("hard-large-v21", "best.json", "best.pth"),
        }[name]
        weight = ROOT / folder / "training" / file
        digest = sha(weight)
        assert digest == json.loads((ROOT / folder / record).read_text())["sha256"]
        detector = RFDETRLarge(
            resolution=896, num_classes=1, pretrain_weights=str(weight.resolve())
        )
    detector.inference(dtype=torch.float16, batch_size=7)
    for m in CLIPS:
        for start in STARTS:
            path = OUT / f"{m}-{start}.npz"
            if path.exists():
                with np.load(path) as old:
                    assert old["weight"].item() == digest and np.array_equal(
                        old["frames"], np.arange(start, min(start + 100, N))
                    )
                continue
            begin = time.monotonic()
            cap = cv2.VideoCapture(str(videos[m]))
            cap.set(1, start)
            detections = []
            for frame in range(start, min(start + 100, N)):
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
                        if int(cls) != int(name == "coco"):
                            continue
                        l, t, u, v = map(float, box)
                        l, t, u, v = max(l, 0) + x, max(t, 0) + y, min(u + x, r), min(v + y, b)
                        if u > l and v > t:
                            detections.append([frame, l, t, u, v, float(score), tile])
                if frame == start or (frame + 1) % 25 == 0:
                    print(m, frame, len(detections), round(time.monotonic() - begin, 1), flush=True)
            cap.release()
            assert len(detections) > 0
            temp = path.with_suffix(".partial.npz")
            np.savez(
                temp,
                rows=np.asarray(detections),
                frames=np.arange(start, min(start + 100, N)),
                weight=digest,
                seconds=time.monotonic() - begin,
            )
            temp.replace(path)


if __name__ == "__main__":
    main()
