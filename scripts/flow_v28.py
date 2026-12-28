"""Trace image points from both sides of gaps in fixed Small predictions."""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from audit_switches_v23 import CLIPS, ROOT, group
from infer_large_v19 import BASE, sha

REF = ROOT / "crossings-v27/guarded"
OUT = ROOT / "flow-v28"


def candidates(x):
    t = x[:, 0].astype(int)
    xy = (x[:, 1:3] + x[:, 3:5]) / 2
    h = x[:, 4] - x[:, 2]
    tracks = group(x, 6)
    pos = {r: j for ix in tracks.values() for j, r in enumerate(ix)}
    for ix in tracks.values():
        for j in np.flatnonzero((np.diff(t[ix]) >= 2) & (np.diff(t[ix]) <= 26)):
            if j < 3 or len(ix) - j < 5:
                continue
            a, b = ix[j : j + 2]
            dt = t[b] - t[a]
            scale = (h[a] + h[b]) * 0.5
            if np.linalg.norm(xy[a] - xy[b]) > scale * (0.3 + 0.12 * dt):
                continue
            lo, hi = np.searchsorted(t, [t[a] + 1, t[b]])
            guess = xy[a] + (t[lo:hi, None] - t[a]) * (xy[b] - xy[a]) / dt
            err = np.linalg.norm(xy[lo:hi] - guess, axis=1) / scale
            for i in lo + np.flatnonzero((err < 0.3) & (abs(h[lo:hi] / scale - 1) < 0.32)):
                donor = tracks[x[i, 6]]
                n = pos[i]
                prev = donor[n - 1] if n and t[i] - t[donor[n - 1]] <= 12 else -1
                nxt = donor[n + 1] if n + 1 < len(donor) and t[donor[n + 1]] - t[i] <= 12 else -1
                yield [int(i), int(a), int(b), int(prev), int(nxt), float(err[i - lo])]


def trace(src, dst, a, b):
    # Local pyramidal Lucas-Kanade, with a round trip check.
    l, t, r, d = a
    cx, cy = np.rint((a[:2] + a[2:]) / 2).astype(int)
    left = max(0, cx - 96)
    top = max(0, cy - 96)
    images = [im[top : cy + 96, left : cx + 96] for im in (src, dst)]
    pts = np.array(
        [
            [l + u * (r - l) - left, t + v * (d - t) - top]
            for u in (0.28, 0.43, 0.57, 0.72)
            for v in (0.18, 0.29, 0.4, 0.5, 0.61)
        ],
        np.float32,
    )
    opts = {"winSize": (11, 11), "maxLevel": 2}
    q, valid, e = cv2.calcOpticalFlowPyrLK(*images, pts, None, **opts)
    back, ok, _ = cv2.calcOpticalFlowPyrLK(*images[::-1], q, None, **opts)
    good = (
        (valid.ravel() > 0)
        & (ok.ravel() > 0)
        & (e.ravel() < 24)
        & (np.linalg.norm(back - pts, axis=1) < 1.5)
    )
    if good.sum() < 6:
        return [1.0, 0.0]
    shift = (b[:2] + b[2:] - a[:2] - a[2:]) / 2
    diff = np.linalg.norm((q - pts)[good] - shift, axis=1) / max(1, d - t)
    return [float(np.median(diff)), float(good.mean())]


def extract(m):
    path = REF / f"{m}-guarded-pred.npy"
    x = np.load(path)
    c = list(candidates(x))
    jobs = defaultdict(set)
    for i, a, b, p, q, _ in c:
        for j in [a, b, p, q]:
            if j >= 0:
                jobs[int(max(x[i, 0], x[j, 0]))].add((j, i))
    print(m, len(c), len(jobs), flush=True)
    source = json.loads((BASE / "locked-plan.json").read_text())["sources"][m]
    assert sha(Path(source["video"])) == source["video_sha256"]
    cap = cv2.VideoCapture(source["video"])
    buf = {}
    scores = {}
    need = {int(x[j, 0]) for pairs in jobs.values() for pair in pairs for j in pair}
    for t in range(3000):
        assert cap.grab()
        if t in need:
            ok, img = cap.retrieve()
            assert ok
            buf[t] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for j, i in jobs.get(t, []):
            scores[j, i] = trace(buf[int(x[j, 0])], buf[int(x[i, 0])], x[j, 1:5], x[i, 1:5])
        buf.pop(t - 26, None)
    cap.release()
    data = [r + [scores.get((j, r[0]), [1.0, 0.0]) for j in r[1:5]] for r in c]
    (OUT / f"{m}-flow.json").write_text(json.dumps({"sha256": sha(path), "candidates": data}))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    for m in CLIPS[::-1]:
        extract(m)
