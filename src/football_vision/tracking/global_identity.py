"""Offline minimum cost path cover over a sparse graph of plausible successors."""

import itertools

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from football_vision.tracking.observed_gap_trial import group
from football_vision.tracking.pan_repair import transport


def assign(n, weights):
    # Each observation receives at most one incoming and one outgoing link.
    # A private dummy column lets any trajectory terminate.
    if not weights:
        return set()
    a, b, w = zip(*((i, j, s) for (i, j), s in weights.items()))
    if any(i >= j for i, j in zip(a, b)):
        raise ValueError("non-forward edge")
    shift = max(0, max(w)) + 1
    r = np.arange(n)
    costs = coo_matrix(
        (np.r_[shift - np.array(w), np.full(n, shift)], (np.r_[a, r], np.r_[b, r + n])),
        shape=(n, 2 * n),
    )
    row, col = min_weight_full_bipartite_matching(costs.tocsr())
    return {(int(i), int(j)) for i, j in zip(row, col) if j < n}


def paths(x, links):
    succ = dict(links)
    pred = {j for _, j in links}
    if len(pred) != len(links) or len(succ) != len(links):
        raise ValueError("non-unique assignment")
    y = x.copy()
    new = int(x[:, 6].max()) + 1
    used = set()
    for i in range(len(x)):
        if i in pred:
            continue
        k = x[i, 6]
        if k in used:
            k = new
            new += 1
        used.add(k)
        while True:
            y[i, 6] = k
            if i not in succ:
                break
            j = succ[i]
            if x[j, 0] <= x[i, 0]:
                raise ValueError("invalid timeline")
            i = j
    return y


def graph(x, cam):
    tracks = group(x, 6)
    frames = group(x, 0)
    old = {i: j for ix in tracks.values() for i, j in itertools.pairwise(ix)}
    {j: i for i, j in old.items()}
    xy = (x[:, 1:3] + x[:, 3:5]) / 2
    h = x[:, 4] - x[:, 2]
    w = x[:, 3] - x[:, 1]
    quality = x[:, 5]
    distance = {}
    motion = {}
    for f, ix in frames.items():
        for dt in (1, 2, 3):
            if f + dt not in frames:
                continue
            A = transport(cam, f, f + dt)
            if A is None:
                break
            scale = np.linalg.norm(A[0, :2])
            jx = frames[f + dt]
            pred = xy[ix] @ A[:2, :2].T + A[:2, 2]
            size = np.maximum(h[ix, None] * scale, h[jx])
            delta = pred[:, None, :] - xy[jx]
            feet = delta.copy()
            feet[:, :, 1] += (h[ix, None] * scale - h[jx]) / 2
            err = (
                np.minimum(np.linalg.norm(delta, axis=2), np.linalg.norm(feet, axis=2) + 0.04)
                / size
            )
            cost = (
                err
                + 0.22 * abs(np.log(h[ix, None] * scale / h[jx]))
                + 0.05 * abs(np.log(w[ix, None] * scale / w[jx]))
                + 0.085 * (dt - 1)
            )
            for u, v in zip(*np.where(cost < 1.6)):
                i, j = ix[u], jx[v]
                distance[i, j] = float(cost[u, v])
                motion[i, j] = float(np.linalg.norm(pred[u] - xy[i]) / dt)
    base = {}
    options = []
    for i, j in old.items():
        c = distance.get((i, j), 0.0)
        base[i, j] = max(0.04, 0.55 - c) if motion.get((i, j), 0) >= 10 else 0.55
    for (i, j), cost in distance.items():
        if old.get(i) == j or x[i, 6] == x[j, 6] or cost > 0.48:
            continue
        if min(h[i], h[j]) < 30 or min(quality[i], quality[j]) < 0.42:
            continue
        options.append((i, j, cost, motion[i, j], min(quality[i], quality[j])))
    return base, options


def optimize(
    x, g, limit=0.37, speed=15, floor=0.55, tiles=False, guard=False, bridge=False, support=1
):
    base, options = g
    weights = dict(base)
    succ = dict(base.keys())
    pred = {j: i for i, j in base}
    width = x[:, 3] - x[:, 1]
    h = x[:, 4] - x[:, 2]
    t = x[:, 0]
    seam = np.zeros(len(x), bool)
    if tiles:
        from football_vision.detection.rfdetr import _tile_bounds

        bounds = _tile_bounds(
            frame_width=1280, frame_height=720, rows=2, columns=3, overlap_ratio=0.15
        )
        for rect in bounds:
            for k, v in enumerate(rect):
                if v not in (0, 720, 1280):
                    seam |= abs(x[:, k + 1] - v) < 1.5

    def partial(i, j):
        return seam[i] and (width[i] < 0.8 * width[j] or h[i] < 0.78 * h[j])

    for i, j, cost, m, q in options:
        edges = []
        if i in succ:
            edges.append((i, succ[i], succ[i], j))
        if j in pred:
            edges.append((pred[j], j, pred[j], i))
        if guard and (seam[i] or seam[j]) and min(h[i], h[j]) < 0.60 * max(h[i], h[j]):
            continue
        if bridge and len(edges) == 1 and cost < 0.26 and q >= 0.75 and not seam[i] and not seam[j]:
            a, b, u, v = edges[0]
            if partial(u, v) and t[i] < t[u] < t[j] and h[u] < 0.64 * max(h[i], h[j]):
                weights[a, b] = min(weights[a, b], 0.09)
                weights[i, j] = 0.42 - cost
                continue
        if tiles:
            # Prefer a complete player over a clipped tile when one trajectory ends.
            if len(edges) == 1 and cost < 0.30 and q >= 0.70:
                a, b, u, v = edges[0]
                if partial(u, v) and not seam[v] and (t[b] - t[a] > 3 or t[u] == t[v]):
                    weights[a, b] = min(weights[a, b], 0.09)
                    weights[i, j] = 0.48 - cost
                    continue
            # A long gap to an unmatched low-confidence fragment should not
            # displace a strong continuation immediately after a pan.
            if len(edges) == 1 and q >= 0.84 and cost < 0.32:
                a, b, u, v = edges[0]
                if t[b] - t[a] > 8 and x[u, 5] < 0.6:
                    weights[a, b] = 0.10
                    weights[i, j] = 0.46 - cost
                    continue
        if any(base[a, b] > 0.35 for a, b, _, _ in edges):
            continue
        if m >= speed and cost < limit and q >= floor:
            weights[i, j] = limit - cost
    chosen = assign(len(x), weights)
    # Re-solve when a proposed link lacks enough context on either side.
    while support > 1:
        succ = dict(chosen)
        prev = {j: i for i, j in chosen}

        def sustained(i, lookup):
            for _ in range(support - 1):
                if i not in lookup:
                    return False
                i = lookup[i]
            return True

        reject = [
            (i, j)
            for i, j in chosen
            if (i, j) not in base and not (sustained(i, prev) and sustained(j, succ))
        ]
        if not reject:
            break
        for edge in reject:
            del weights[edge]
        chosen = assign(len(x), weights)
    return paths(x, chosen)
