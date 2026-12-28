"""Link short, unambiguous track breaks in camera-compensated coordinates."""

import numpy as np

from football_vision.tracking.group_paths import rewire
from football_vision.tracking.observed_gap_trial import group


def transport(cam, a, b):
    # Camera transforms are estimated at half resolution.
    A = np.eye(3)
    for t in range(a + 1, b + 1):
        m = cam[t]["transform"]
        if m is None:
            return None
        H = np.eye(3)
        H[:2] = m
        H[:2, 2] *= 2
        A = H @ A
    return A


def repair(rows, cam, mode="guarded", compensate=True):
    gap, limit, floor, minimum = {
        "strict": (2, 0.19, 0.65, 3),
        "guarded": (3, 0.30, 0.6, 3),
        "balanced": (3, 0.30, 0.6, 3),
        "wide": (5, 0.4, 0.5, 2),
    }[mode]
    tracks = group(rows, 6)
    frames = group(rows, 0)
    t = rows[:, 0].astype(int)
    starts = {ix[0] for ix in tracks.values() if len(ix) >= minimum}
    h = rows[:, 4] - rows[:, 2]
    xy = (rows[:, 1:3] + rows[:, 3:5]) / 2
    jobs = []
    for ix in tracks.values():
        if len(ix) < minimum:
            continue
        i = ix[-1]
        if rows[i, 5] < floor or h[i] < 32:
            continue
        for b in range(t[i] + 1, min(len(cam), t[i] + gap + 1)):
            a = t[i]
            dt = b - a
            A = transport(cam, a, b)
            if A is None:
                break
            scale = np.linalg.norm(A[0, :2])
            expected = A[:2, :2] @ xy[i] + A[:2, 2]
            if np.linalg.norm(expected - xy[i]) < 4 * dt and abs(scale - 1) < 0.002 * dt:
                continue
            if not compensate:
                A = np.eye(3)
                scale = 1
                expected = xy[i]
            for j in frames.get(b, []):
                if j not in starts or rows[j, 5] < floor or h[j] < 32:
                    continue
                # Abrupt width changes often indicate a partially clipped body.
                widths = ((rows[i, 3] - rows[i, 1]) * scale, rows[j, 3] - rows[j, 1])
                if mode == "guarded" and min(widths) < 0.6 * max(widths):
                    continue
                size = max(h[j], h[i] * scale)
                ratio = min(h[j], h[i] * scale) / size
                error = np.linalg.norm(expected - xy[j]) / size
                if ratio < 0.72 or error > limit + 0.055 * (dt - 1):
                    continue
                # Both projected endpoints must be isolated from competing detections.
                other = [
                    np.linalg.norm(expected - xy[k]) / size
                    for k in frames[b]
                    if k != j and h[k] > 0.60 * size
                ]
                other.extend(
                    np.linalg.norm(A[:2, :2] @ xy[k] + A[:2, 2] - xy[j]) / size
                    for k in frames[a]
                    if k != i and h[k] * scale > 0.60 * size
                )
                if min(other, default=10) < error + 0.17:
                    continue
                jobs.append((error + 0.1 * (dt - 1) + 0.3 * (1 - ratio), i, j))
    links = {}
    for cost, i, j in sorted(jobs):
        if any((u == i or v == j) and (u, v) != (i, j) and c < cost + 0.10 for c, u, v in jobs):
            continue
        links[i] = j
    return rewire(rows, links)[0]
