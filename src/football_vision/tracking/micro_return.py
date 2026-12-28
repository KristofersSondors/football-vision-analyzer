"""Recover interrupted identities from short runs inside existing track gaps."""

import itertools

import numpy as np

from football_vision.tracking.observed_gap_trial import group
from football_vision.tracking.pan_repair import transport


def candidates(x, cam):
    tracks = group(x, 6)
    t = x[:, 0].astype(int)
    h = x[:, 4] - x[:, 2]
    w = x[:, 3] - x[:, 1]
    xy = (x[:, 1:3] + x[:, 3:5]) / 2
    tiny = [v for v in tracks.values() if len(v) <= 5 and min(x[v, 5]) >= 0.55 and min(h[v]) >= 30]
    jobs = []
    for key, ix in tracks.items():
        if len(ix) < 8:
            continue
        for a, b in itertools.pairwise(ix):
            dt = t[b] - t[a]
            if not 2 <= dt <= 15:
                continue
            for v in tiny:
                if not t[a] < t[v[0]] <= t[v[-1]] < t[b]:
                    continue
                errors = []
                for i in v:
                    A = transport(cam, t[a], t[i])
                    B = transport(cam, t[i], t[b])
                    if A is None or B is None:
                        break
                    frac = (t[i] - t[a]) / dt
                    u = A[:2] @ np.r_[xy[a], 1]
                    z = np.linalg.solve(B[:2, :2], xy[b] - B[:2, 2])
                    ha = h[a] * np.linalg.norm(A[0, :2])
                    hb = h[b] / np.linalg.norm(B[0, :2])
                    size = (1 - frac) * ha + frac * hb
                    delta = (1 - frac) * u + frac * z - xy[i]
                    feet = delta.copy()
                    feet[1] += (size - h[i]) / 2
                    err = min(np.linalg.norm(delta), np.linalg.norm(feet)) / max(size, h[i])
                    if min(size, h[i]) < 0.52 * max(size, h[i]) or w[i] < 0.17 * h[i]:
                        break
                    errors.append(err)
                if len(errors) == len(v):
                    jobs.append(
                        (
                            float(max(errors)),
                            float(min(x[v, 5])),
                            int(key),
                            list(map(int, v)),
                            int(a),
                            int(b),
                        )
                    )
    return sorted(jobs)


def restore(x, jobs, limit=0.24, floor=0.7, margin=0.12):
    y = x.copy()
    for cost, confidence, key, v, a, b in jobs:
        if cost > limit or confidence < floor:
            continue
        if any(other < cost + margin and k != key and j == v for other, _, k, j, *_ in jobs):
            continue
        if np.isin(x[v, 0], y[y[:, 6] == key, 0]).any():
            continue
        y[v, 6] = key
    return y


def redirect(x, cam):
    """Split an impossible jump only if both ends have distinct replacement paths."""
    tracks = group(x, 6)
    y = x.copy()
    t = x[:, 0].astype(int)
    h = x[:, 4] - x[:, 2]
    xy = (x[:, 1:3] + x[:, 3:5]) / 2

    def error(i, j):
        A = transport(cam, t[i], t[j])
        if A is None:
            return np.inf
        scale = np.linalg.norm(A[0, :2])
        size = max(scale * h[i], h[j])
        if min(scale * h[i], h[j]) < 0.6 * size:
            return np.inf
        return np.linalg.norm(A[:2] @ np.r_[xy[i], 1] - xy[j]) / size

    used = set()
    for key, v in tracks.items():
        if key in used:
            continue
        for n in range(5, len(v) - 4):
            i, j = v[n - 1 : n + 1]
            dt = t[j] - t[i]
            if not 2 <= dt <= 8 or min(h[i], h[j]) < 30:
                continue
            jump = error(i, j)
            if not np.isfinite(jump) or jump < 1 + 0.25 * dt:
                continue
            options = [
                (k, w) for k, w in tracks.items() if k != key and k not in used and len(w) >= 6
            ]
            starts = [(k, w) for k, w in options if t[w[0]] == t[j] and error(i, w[0]) < 0.55]
            ends = [
                (k, w) for k, w in options if 0 < t[j] - t[w[-1]] <= 2 and error(w[-1], j) < 0.42
            ]
            if len(starts) != 1 or len(ends) != 1:
                continue
            a, _left = ends[0]
            b, right = starts[0]
            y[right, 6] = key
            y[v[n:], 6] = a
            used.update([key, a, b])
            break
    return y
