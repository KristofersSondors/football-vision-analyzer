"""Offline fragment linking at 25 fps. Only the identity column can change."""

from collections import defaultdict

import numpy as np

from football_vision.tracking.observed_gap_trial import group


def endpoint(rows, features, indices):
    if len(indices) < 5:
        return None
    ids = np.asarray(indices[:12])
    t = rows[ids[0], 0]
    ids = ids[np.abs(rows[ids, 0] - t) <= 18]
    if len(ids) < 5:
        return None
    r = rows[ids]
    h = np.median(r[:, 4] - r[:, 2])
    if h <= 0:
        return None
    feet = np.column_stack(((r[:, 1] + r[:, 3]) / 2, r[:, 4]))
    # Robust slope over pairs separated by at least three frames.
    dt = r[:, None, 0] - r[None, :, 0]
    a, b = np.where(dt >= 3)
    v = np.median((feet[a] - feet[b]) / dt[a, b, None], axis=0)
    pos = np.median(feet - (r[:, 0] - t)[:, None] * v, axis=0)
    if features is None:
        return t, pos, v, h, None
    z = np.stack([features[i] for i in ids])
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
    agreement = np.median(z @ z.T, axis=1)
    weights = np.clip(agreement, 0.05, 1) ** 2 * r[:, 5]
    pooled = weights @ z
    norm = np.linalg.norm(pooled)
    if norm < 1e-6:
        return None
    return t, pos, v, h, pooled / norm


def link(rows, features=None):
    """Match only reciprocal, unambiguous endpoints across nonoverlapping tracks."""
    tracks = group(rows, 6)
    starts = {j: endpoint(rows, features, ix) for j, ix in tracks.items()}
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    norm = np.linalg.norm
    for i, ix in tracks.items():
        end = endpoint(rows, features, ix[::-1])
        if end is None:
            continue
        t, x, v, h, vec = end
        for j, start in starts.items():
            if start is None:
                continue
            u, y, w, k, other = start
            dt = u - t
            if not 1 <= dt <= 75 or abs(np.log(k / h)) > 0.24:
                continue
            scale = (h + k) / 2
            d = (y - x) / scale
            if norm(d) > 0.36 + 0.115 * dt:
                continue
            # Dampen long extrapolations and check both directions.
            span = min(dt, 30 + 0.4 * dt)
            errors = [norm(d - speed * span / scale) for speed in [v, w]]
            motion = (0.65 * min(errors) + 0.35 * max(errors)) / (0.38 + 0.04 * dt)
            cost = motion + 0.22 * dt / 75
            if cost > 1.12:
                continue
            if features is not None:
                sim = float(vec @ other)
                if sim < 0.55 + 0.18 * dt / 75:
                    continue
                cost = 0.65 * cost + 1.3 * (1 - sim)
                if cost > 1:
                    continue
            outgoing[i].append((cost, j))

    # Do not let a longer skip compete with a supported intermediate segment.
    edges = {(i, j): cost for i, pairs in outgoing.items() for cost, j in pairs}
    redundant = set()
    for (i, j), cost in edges.items():
        for left, k in outgoing[i]:
            right = edges.get((k, j))
            if right is not None and max(left, right) <= cost:
                redundant.add((i, j))
                break
    outgoing.clear()
    incoming.clear()
    for (i, j), cost in edges.items():
        if (i, j) not in redundant:
            outgoing[i].append((cost, j))
            incoming[j].append((cost, i))

    def unique(pairs):
        ordered = sorted(pairs)
        if len(ordered) == 1 or ordered[1][0] - ordered[0][0] > 0.16:
            return ordered[0][1]

    parent = {}
    for i, pairs in outgoing.items():
        j = unique(pairs)
        if j is not None and unique(incoming[j]) == i:
            parent[j] = i
    result = rows.copy()
    for j, ix in tracks.items():
        while j in parent:
            j = parent[j]
        result[ix, 6] = j
    return result, {"links": len(parent), "pairs": [[i, j] for j, i in parent.items()]}
