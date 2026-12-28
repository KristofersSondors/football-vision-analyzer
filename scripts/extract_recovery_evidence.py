"""Fixed-camera offline development clips only. No annotations used."""

import json
from pathlib import Path

import cv2
import numpy as np

from football_vision.tracking.observed_gap_trial import group

root = Path("outputs/player-tracking")
base = root / "observed-gap-20261216"
dest = root / "recovery-evidence-v1"


def extract(m):
    dest.mkdir(exist_ok=True)
    plan = json.loads(
        (root / "camera-scale-player-training-20261113-v1/locked-plan.json").read_text()
    )
    path = plan["sources"][m]["video"]
    rows = np.load(base / f"{m}-combined-pred.npy")
    frames = group(rows, 0)
    cap = cv2.VideoCapture(path)
    samples = []
    for f in range(0, 3000, 100):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            raise ValueError(f)
        samples.append(cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    cap.release()
    background = np.median(np.array(samples), axis=0).astype(np.uint8)
    del samples
    print(m, "background ready", flush=True)
    cap = cv2.VideoCapture(path)
    evidence = np.zeros((len(rows), 10))
    for f in range(3000):
        ok, img = cap.read()
        if not ok:
            raise ValueError(f)
        for i in frames[f]:
            x, y, r, b = np.rint(rows[i, 1:5] * 0.5).astype(int)
            x = max(0, x)
            y = max(0, y)
            patch = img[2 * y : 2 * b, 2 * x : 2 * r]
            bg = background[y:b, x:r]
            if not bg.size or not patch.size:
                continue
            patch = cv2.resize(patch, (bg.shape[1], bg.shape[0]), interpolation=cv2.INTER_AREA)
            delta = cv2.absdiff(patch, bg).max(axis=2)
            h, w = delta.shape
            sel = np.s_[int(0.14 * h) : int(0.81 * h), int(0.24 * w) : max(1, int(0.76 * w))]
            if not delta[sel].size:
                continue
            evidence[i, 0] = np.mean(delta[sel] > 25)
            for j, (top, bottom) in enumerate(((0.18, 0.45), (0.45, 0.65), (0.65, 0.88))):
                region = np.s_[
                    int(top * h) : max(int(top * h) + 1, int(bottom * h)),
                    int(0.25 * w) : max(1, int(0.75 * w)),
                ]
                pixels = patch[region].reshape(-1, 3)
                mask = delta[region].ravel() > 20
                if mask.sum() >= 3:
                    pixels = pixels[mask]
                if len(pixels):
                    evidence[i, 1 + 3 * j : 4 + 3 * j] = np.median(pixels, axis=0)
        if f % 500 == 0:
            print(m, f, flush=True)
    cap.release()
    np.save(dest / f"{m}-features.npy", evidence)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    for m in ["118575", "132831"]:
        extract(m)
