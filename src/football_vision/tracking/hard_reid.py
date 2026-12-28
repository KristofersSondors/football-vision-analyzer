"""Experimental offline crossing repair using two-sided appearance evidence."""

from collections import defaultdict

import numpy as np

from football_vision.tracking.football_reid import group, profile


def repair(rows, features, margin=0.10):
    tracks = group(rows, 6)
    near = defaultdict(list)
    for frame, ix in group(rows, 0).items():
        r = rows[ix]
        xy = (r[:, 1:3] + r[:, 3:5]) / 2
        h = r[:, 4] - r[:, 2]
        dist = np.linalg.norm(xy[:, None] - xy, axis=2) / np.maximum(h[:, None], h)
        for a, b in zip(*np.where(np.triu(dist < 0.62, 1))):
            near[tuple(sorted((r[a, 6], r[b, 6])))].append((frame, dist[a, b]))

    def side(k, t, sign):
        ix = np.array(tracks[k])
        dt = sign * (rows[ix, 0] - t)
        ids = ix[(dt >= 5) & (dt <= 40)]
        return profile(ids[::sign], rows, features)

    events = []
    for (i, j), hits in near.items():
        for segment in np.split(
            np.array(hits), np.where(np.diff(np.array(hits)[:, 0]) > 14)[0] + 1
        ):
            t = int(segment[segment[:, 1].argmin(), 0])
            ends = [side(k, t, s) for s in (-1, 1) for k in (i, j)]
            if any(e is None or e[1] < 3 for e in ends):
                continue
            a, b, c, d = [e[0] for e in ends]
            gain = min(a @ d, b @ c) - max(a @ c, b @ d)
            if gain > margin and min(a @ d, b @ c) > 0.58:
                events.append((float(gain), t, i, j))
    chosen = []
    for _, t, i, j in sorted(events, reverse=True):
        if not any(abs(t - u) <= 40 and {i, j} & {k, l} for u, k, l in chosen):
            chosen.append((t, i, j))
    result = rows.copy()
    # Work backwards so later exchanges follow the original incoming tracks.
    for t, i, j in sorted(chosen, reverse=True):
        tail = rows[:, 0] > t
        ids = result[:, 6].copy()
        result[tail & (ids == i), 6] = j
        result[tail & (ids == j), 6] = i
    return result, {"exchanges": len(chosen)}
