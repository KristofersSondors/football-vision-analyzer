"""Offline maximum-weight path cover of observed track segments at 25 fps."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from football_vision.tracking.observed_gap_trial import group


def solve(n, edges):
    """Match successor slots to predecessor slots. Private dummies terminate paths."""
    if not n:
        return {}
    left = list(range(n))
    right = list(range(n, 2 * n))
    weight = [1.0] * n
    for i, j, gain in edges:
        if gain > 0:
            left.append(i)
            right.append(j)
            weight.append(1 + gain)
    matrix = coo_matrix((weight, (left, right)), shape=(n, 2 * n)).tocsr()
    a, b = min_weight_full_bipartite_matching(matrix, maximize=True)
    return {int(j): int(i) for i, j in zip(a, b) if j < n}


def segments(rows, mode):
    if mode not in ("whole", "gaps", "crowd"):
        raise ValueError(mode)
    close = np.zeros(len(rows), bool)
    if mode == "crowd":
        for ix in group(rows, 0).values():
            r = rows[ix]
            mid = (r[:, 1:3] + r[:, 3:5]) / 2
            d = np.linalg.norm(mid[:, None] - mid, axis=2)
            np.fill_diagonal(d, np.inf)
            close[ix] = d.min(1) < 0.7 * (r[:, 4] - r[:, 2])
    pieces = []
    for ix in group(rows, 6).values():
        ix = np.asarray(ix)
        if mode == "whole":
            pieces.append(ix)
            continue
        cut = np.diff(rows[ix, 0]) > 1
        if mode == "crowd":
            cut |= (close[ix[:-1]] | close[ix[1:]]) & (rows[ix[1:], 0] % 4 == 0)
        pieces.extend(np.split(ix, np.flatnonzero(cut) + 1))
    return sorted(pieces, key=lambda ix: rows[ix[0], 0])


def descriptor(rows, colors, ix):
    ix = ix[:10]
    ix = ix[np.abs(rows[ix, 0] - rows[ix[0], 0]) <= 14]
    r = rows[ix]
    t = r[:, 0] - r[0, 0]
    mid = (r[:, 1:3] + r[:, 3:5]) / 2
    h = np.median(r[:, 4] - r[:, 2])
    velocity = (t - t.mean()) @ mid / max(0.01, (t - t.mean()) @ t)
    pos = np.median(mid - t[:, None] * velocity, axis=0)
    return np.r_[
        r[0, 0],
        pos,
        velocity,
        h,
        np.median(r[:, 5]),
        min(1, abs(t[-1]) / 5),
        np.median(colors[ix, 1:], axis=0),
    ]


def optimize(rows, colors, mode="gaps", loyalty=0.48, *, guard="none"):
    if (
        rows.shape != (len(rows), 7)
        or colors.shape != (len(rows), 10)
        or not np.isfinite(rows).all()
        or not np.isfinite(colors).all()
    ):
        raise ValueError("invalid observations")
    if not len(rows):
        return rows.copy(), {}
    if np.any(np.diff(rows[:, 0]) < 0) or np.any(rows[:, 4] <= rows[:, 2]):
        raise ValueError("invalid order or scale")
    blocks = segments(rows, mode)
    start = np.array([descriptor(rows, colors, ix) for ix in blocks])
    end = np.array([descriptor(rows, colors, ix[::-1]) for ix in blocks])
    original = {}
    last = {}
    for j, ix in enumerate(blocks):
        tid = int(rows[ix[0], 6])
        if tid in last:
            original[j] = last[tid]
        last[tid] = j
    successor = {i: j for j, i in original.items()}
    edges = []
    for i, a in enumerate(end):
        lo, hi = np.searchsorted(start[:, 0], [a[0] + 1, a[0] + 51])
        indices = np.arange(lo, hi)
        if not len(indices):
            continue
        b = start[indices]
        dt = b[:, 0] - a[0]
        scale = (a[5] + b[:, 5]) / 2
        delta = b[:, 1:3] - a[1:3]
        dist = np.linalg.norm(delta, axis=1) / scale
        shape = np.abs(np.log(b[:, 5] / a[5]))
        same = indices == successor.get(i, -1)
        valid = same | ((dist < 0.34 + 0.1 * dt) & (shape < 0.26))
        if not valid.any():
            continue
        b = b[valid]
        dt, scale, dist, shape, same, indices, delta = [
            v[valid] for v in (dt, scale, dist, shape, same, indices, delta)
        ]
        color = np.linalg.norm((b[:, 8:] - a[8:]).reshape(-1, 3, 3), axis=2) @ np.array(
            [0.5, 0.32, 0.18]
        )
        span = np.minimum(dt, 30)[:, None]
        fwd = np.linalg.norm(delta - span * a[3:5], axis=1) / scale
        rev = np.linalg.norm(delta - span * b[:, 3:5], axis=1) / scale
        motion = (a[7] * fwd + b[:, 7] * rev + (0.3 + 2 - a[7] - b[:, 7]) * dist) / 2.3
        cost = (
            0.50 * motion / (0.26 + 0.047 * dt)
            + 0.25 * color / 48
            + 0.14 * shape / 0.23
            + 0.005 * dt
            + 0.15 * (1 - np.minimum(a[6], b[:, 6]))
        )
        gain = np.where(same, np.maximum(0.05, 0.93 + loyalty - np.minimum(cost, 1.3)), 0.78 - cost)
        for j, value in zip(indices, gain):
            if value > 0:
                edges.append((i, int(j), float(value)))
    for j, i in original.items():
        if start[j, 0] - end[i, 0] > 50:
            edges.append((i, j, 0.15))
    # Protect independent tracks from low-evidence mergers. Interior
    # alternatives still compete against both existing continuations.
    if guard not in ("none", "internal", "strict", "balanced"):
        raise ValueError(guard)
    if guard != "none":

        def allowed(i, j, value):
            if i in successor or j in original:
                return True
            if guard in ("internal", "balanced"):
                return False
            dt = start[j, 0] - end[i, 0]
            return dt <= 10 and value > 0.33 and min(end[i, 6], start[j, 6]) >= 0.55

        edges = [e for e in edges if allowed(*e)]
    if guard == "balanced":
        # Penalize dropping either half of an existing continuation.
        # This allows a replacement while discouraging extra track breaks.
        edges = [(i, j, w + 0.4 * ((i in successor) + (j in original))) for i, j, w in edges]
    parent = solve(len(blocks), edges)
    output = rows.copy()
    labels = {}
    next_id = int(rows[:, 6].max()) + 1
    used = set()
    joins = []
    for j, ix in enumerate(blocks):
        if j in parent:
            i = parent[j]
            labels[j] = labels[i]
            if original.get(j) != i:
                joins.append([int(blocks[i][-1]), int(ix[0])])
        else:
            label = int(rows[ix[0], 6])
            if label in used:
                label = next_id
                next_id += 1
            labels[j] = label
            used.add(label)
        output[ix, 6] = labels[j]
    return output, {
        "blocks": len(blocks),
        "edges": len(edges),
        "joins": joins,
        "broken": sum(parent.get(j) != i for j, i in original.items()),
        "paths": len(used),
    }
