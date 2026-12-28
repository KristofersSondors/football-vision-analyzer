"""Sample native video pixels around each end of every Small track."""

import json
from pathlib import Path

import cv2
import numpy as np
from audit_switches_v14 import CLIPS, ROOT, group
from infer_large_v19 import BASE, sha

REF = ROOT / "crossing-repair-v16"
OUT = ROOT / "jersey-v22"
CACHE = Path("outputs/research/jersey-v22")


def reference(m):
    path = REF / f"{m}-direction-pred.npy"
    assert (
        sha(path) == json.loads((REF / "selected-baseline.json").read_text())["clips"][m]["sha256"]
    )
    return np.load(path)


def extract(m):
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    x = reference(m)
    info = json.loads((BASE / "locked-plan.json").read_text())["sources"][m]
    assert sha(Path(info["video"])) == info["video_sha256"]
    cap = cv2.VideoCapture(info["video"])
    ids = set()
    for ix in group(x, 6).values():
        for side in (ix, ix[::-1]):
            for j in range(0, min(60, len(ix)), 5):
                ids.add(max(side[j : j + 5], key=lambda i: x[i, 5]))
    ids = np.array(sorted(ids))
    frames = group(x[ids], 0)
    imgs = np.zeros((len(ids), 256, 128, 3), np.uint8)
    for t in range(3000):
        assert cap.grab()
        if t not in frames:
            continue
        ok, img = cap.retrieve()
        assert ok
        for j in frames[t]:
            l, a, r, b = x[ids[j], 1:5]
            patch = img[max(0, int(a)) : int(np.ceil(b)), max(0, int(l)) : int(np.ceil(r))]
            imgs[j] = cv2.resize(patch, (128, 256), interpolation=cv2.INTER_LANCZOS4)
    cap.release()
    np.savez(CACHE / f"{m}.npz", idx=ids, images=imgs)
    print(m, len(ids), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    for m in CLIPS:
        extract(m)
