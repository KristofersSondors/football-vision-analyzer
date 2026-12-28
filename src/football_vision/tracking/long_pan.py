"""Recover camera-driven returns with agreement from both sides of the gap."""

import cv2
import numpy as np

from football_vision.tracking.group_paths import rewire
from football_vision.tracking.observed_gap_trial import group
from football_vision.tracking.pan_repair import transport


def kits(x, read_frame):
    # Median shirt and shorts palettes across high-confidence endpoint crops.
    tracks = group(x, 6)
    ends = {}
    for ix in tracks.values():
        if len(ix) < 5:
            continue
        for seq in (ix, ix[::-1]):
            ends[seq[0]] = sorted(seq[:18], key=lambda i: -x[i, 5])[:8]
    wanted = {i for ix in ends.values() for i in ix}
    feats = {}
    for t, ix in group(x, 0).items():
        use = wanted.intersection(ix)
        if not use:
            continue
        img = read_frame(int(t))
        for i in use:
            l, a, r, b = x[i, 1:5]
            patch = img[max(0, int(a)) : int(np.ceil(b)), max(0, int(l)) : int(np.ceil(r))]
            if not patch.size:
                continue
            pixels = cv2.resize(patch, (24, 48), interpolation=cv2.INTER_AREA)
            feats[i] = np.concatenate(
                [
                    np.percentile(part, [25, 50, 75], axis=(0, 1)).ravel()
                    for part in (pixels[10:22, 6:18], pixels[23:31, 6:18])
                ]
            )
    return {
        i: np.median([feats[j] for j in v if j in feats], axis=0)
        for i, v in ends.items()
        if sum(j in feats for j in v) >= 4
    }


def proposals(x, cam, colors, width=1280):
    t = x[:, 0].astype(int)
    h = x[:, 4] - x[:, 2]
    xy = (x[:, 1:3] + x[:, 3:5]) / 2
    tracks = group(x, 6)
    starts = [ix[0] for ix in tracks.values() if len(ix) >= 5 and ix[0] in colors]

    def side(i):
        if x[i, 1] < 0.35 * h[i]:
            return -1
        if width - x[i, 3] < 0.35 * h[i]:
            return 1
        return 0

    jobs = []
    for ix in tracks.values():
        i = ix[-1]
        if len(ix) < 5 or i not in colors:
            continue
        for j in starts:
            dt = t[j] - t[i]
            if not 4 <= dt <= 300 or side(i) != side(j):
                continue
            if min(h[i], h[j]) < 30 or min(x[i, 5], x[j, 5]) < 0.35:
                continue
            if not side(i) and dt > 50:
                continue
            A = transport(cam, t[i], t[j])
            if A is None:
                continue
            scale = np.linalg.norm(A[0, :2])
            height = (h[i] * scale + h[j]) / 2
            ratio = abs(np.log(h[i] * scale / h[j]))
            pred = A[:2] @ np.r_[xy[i], 1.0]
            dx, dy = abs(pred - xy[j]) / height
            color = np.mean(abs(colors[i] - colors[j])) / 255
            if ratio > 0.45 or color > 0.28 or dy > 1.6 or dx > 0.12 * dt + 0.45:
                continue
            # A plausible offscreen return should leave the view under the estimated pan.
            trace = np.r_[xy[i] / 2, 1.0]
            outside = 0
            travel = 0
            for f in range(t[i] + 1, t[j] + 1):
                q = np.array(cam[f]["transform"]) @ trace
                travel += np.linalg.norm(q - trace[:2]) * 2
                trace[:2] = q
                outside += int((q[0] * 2 - (width if side(i) > 0 else 0)) * side(i) > 0)
            if travel < 0.5 * height:
                continue
            if side(i) and outside < 0.25 * dt:
                continue
            score = dx / (0.08 * dt + 0.4) + dy + ratio * 1.5 + color * 3
            jobs.append(
                (
                    float(score),
                    int(i),
                    int(j),
                    int(dt),
                    int(side(i)),
                    float(dx),
                    float(dy),
                    float(ratio),
                    float(color),
                    outside / dt,
                )
            )
    return sorted(jobs)


def resolve(x, jobs, limit, margin, scope="both"):
    links = {}
    for score, i, j, dt, side, *_ in jobs:
        if score > limit:
            break
        if (scope == "edge" and not side) or (scope == "inside" and side):
            continue
        if any(
            (u == i or v == j) and (u, v) != (i, j) and cost < score + margin
            for cost, u, v, *rest in jobs
        ):
            continue
        links[i] = j
    return rewire(x, links)[0]


def guarded(x, jobs, reject_tiles=True, width=1280, height=720):
    """Only reconnect sustained tracks with a consistent projected depth and kit."""
    tracks = group(x, 6)
    from football_vision.detection.rfdetr import _tile_bounds

    tiles = list(
        _tile_bounds(frame_width=width, frame_height=height, rows=2, columns=3, overlap_ratio=0.15)
    )
    clipped = np.zeros(len(x), bool)
    for k in range(4):
        for v in {t[k] for t in tiles} - {0, width if k % 2 == 0 else height}:
            clipped |= abs(x[:, k + 1] - v) < 1.5
    accepted = []
    for job in jobs:
        _, i, j, dt, side, _dx, dy, ratio, color, outside = job
        if reject_tiles and (clipped[i] or clipped[j]):
            continue
        if dt < 12 or min(x[i, 5], x[j, 5]) < 0.60:
            continue
        if min(len(tracks[x[k, 6]]) for k in (i, j)) < 10:
            continue
        if dy > 0.5 or ratio > 0.25 or color > 0.15:
            continue
        if side and outside < 0.5:
            continue
        accepted.append(job)
    return resolve(x, accepted, 1.5, 0.25)
