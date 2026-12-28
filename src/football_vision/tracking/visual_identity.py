"""Global path cover with visual evidence from both sides of each decision."""

import itertools
from functools import lru_cache

import numpy as np

from football_vision.tracking.global_identity import assign, paths
from football_vision.tracking.observed_gap_trial import group
from football_vision.tracking.pan_repair import transport


def build(x, cam, z):
    tracks = group(x, 6)
    old = dict(pair for ix in tracks.values() for pair in itertools.pairwise(ix))
    pred = {j: i for i, j in old.items()}
    t = x[:, 0].astype(int)
    xy = (x[:, 1:3] + x[:, 3:5]) / 2
    h = x[:, 4] - x[:, 2]
    w = x[:, 3] - x[:, 1]
    quality = x[:, 5] * np.clip(w / h / 0.32, 0.3, 1)

    @lru_cache(None)
    def context(i, forward):
        lookup = old if forward else pred
        ids = [i]
        while len(ids) < 18 and ids[-1] in lookup:
            j = lookup[ids[-1]]
            if abs(t[j] - t[ids[-1]]) > 15:
                break
            ids.append(j)
        ix = sorted(ids, key=lambda k: -quality[k])[:10]
        vec = quality[ix] @ z[ix]
        return vec / max(np.linalg.norm(vec), 1e-8), len(ids)

    @lru_cache(None)
    def camera(a, b):
        return transport(cam, a, b)

    def geometry(i, j):
        dt = t[j] - t[i]
        A = camera(t[i], t[j])
        if A is None:
            return 10.0
        ha = h[i] * np.linalg.norm(A[0, :2])
        size = (ha + h[j]) / 2
        dx, dy = abs(A[:2] @ np.r_[xy[i], 1.0] - xy[j]) / size
        ratio = abs(np.log(ha / h[j]))
        return float(
            np.hypot(dx / (0.32 + 0.09 * dt), dy / min(0.9, 0.26 + 0.036 * dt)) + ratio * 1.5
        )

    def side(i):
        return -1 if x[i, 1] < 0.5 * h[i] else 1 if x[i, 3] > 1280 - 0.5 * h[i] else 0

    def visual(i, j):
        a, n = context(i, False)
        b, m = context(j, True)
        return float(a @ b), min(n, m)

    # Incumbent continuations remain in the assignment. Allow challenges at
    # close crossings or gaps only when both sides have independent context.
    options = []
    starts = [v[0] for v in tracks.values() if len(v) >= 3]
    frames = group(x, 0)
    for i in range(len(x)):
        if x[i, 5] < 0.48 or h[i] < 26:
            continue
        targets = set(starts if i not in old else ())
        for dt in (1, 2, 3):
            targets.update(frames.get(t[i] + dt, ()))
        for j in sorted(targets):
            dt = int(t[j] - t[i])
            if (
                not 1 <= dt <= 360
                or x[i, 6] == x[j, 6]
                or min(x[j, 5], x[i, 5]) < 0.48
                or h[j] < 26
            ):
                continue
            if dt > 60 and not (side(i) and side(i) == side(j)):
                continue
            occupied = i in old or j in pred
            if occupied and (dt > 3 or np.linalg.norm(xy[i] - xy[j]) > 2 * max(h[i], h[j])):
                continue
            g = geometry(i, j)
            if g > 1.45:
                continue
            sim, n = visual(i, j)
            if n < 3 or sim < 0.48:
                continue
            options.append((int(i), int(j), dt, g, sim, n))
    base = {}
    for i, j in old.items():
        sim, n = visual(i, j)
        g = geometry(i, j) if t[j] - t[i] <= 10 else 0.4
        base[i, j] = (sim, n, g)
    return base, options


def solve(x, graph, mode):
    base, options = graph
    succ = dict(base.keys())
    pred = {j: i for i, j in base}
    weights = {edge: 1.0 for edge in base}
    proposals = {}
    for i, j, dt, g, sim, n in options:
        rivals = []
        if i in succ:
            rivals.append((i, succ[i]))
        if j in pred:
            rivals.append((pred[j], j))
        if rivals:
            if mode in ("ends", "edge", "handoff") or len(rivals) != 2 or n < 6 or g > 1.0:
                continue
            if min(base[k][1] for k in rivals) < 6:
                continue
            # Two simultaneous swaps must pay for both displaced continuations.
            if any(x[a, 0] != x[i, 0] or x[b, 0] != x[j, 0] for a, b in rivals):
                continue
            for edge in rivals:
                s, _, cost = base[edge]
                weights[edge] = 1 + 0.5 * (s - 0.75) - 0.10 * min(cost, 1.3)
            proposals[i, j] = (
                1 + 0.5 * (sim - 0.75) - 0.10 * g - (0.03 if mode == "wide" else 0.065)
            )
        else:
            if mode in ("stable", "edge", "handoff"):
                # Across missing frames require a sustained exit and return at the same border.
                border = max(x[i, 1], x[j, 1]) < 40 or min(x[i, 3], x[j, 3]) > 1240
                if dt > 1 or mode == "edge":
                    if not border or dt < 12 or n < 10 or min(x[i, 5], x[j, 5]) < 0.7:
                        continue
                elif n < 5 or min(x[i, 5], x[j, 5]) < 0.55:
                    continue
            if mode not in ("wide", "stable", "edge", "handoff") and (
                n < 4 or min(x[i, 5], x[j, 5]) < 0.58
            ):
                continue
            # A long disappearance needs stronger appearance than adjacent frames.
            gate = 0.56 + 0.12 * min(dt / 10, 1) + 0.09 * min(dt / 100, 1)
            score = (
                sim
                - 0.16 * g
                - gate
                + (0.065 if mode in ("wide", "stable", "edge", "handoff") else 0.0)
            )
            if score > 0:
                proposals[i, j] = float(score)
    if mode == "stable":
        # Permit one reciprocal exchange per crossing. Require both visual
        # comparisons to improve individually over the original assignment.
        swaps = []
        for (i, j), score in list(proposals.items()):
            if i not in succ:
                continue
            u, v = pred[j], succ[i]
            if i >= u or (u, v) not in proposals:
                continue
            gain = score + proposals[u, v] - weights[i, v] - weights[u, j]
            if gain < 0.12:
                continue
            if min(score - weights[i, v], proposals[u, v] - weights[u, j]) < 0.04:
                continue
            swaps.append((gain, i, j, u, v))
        keep = set()
        taken = []
        for _, i, j, u, v in sorted(swaps, reverse=True):
            ids = {x[i, 6], x[u, 6]}
            if any(ids & other and abs(x[i, 0] - time) < 18 for time, other in taken):
                continue
            taken.append((x[i, 0], ids))
            keep.update([(i, j), (u, v)])
        proposals = {k: v for k, v in proposals.items() if k[0] not in succ or k in keep}
    weights.update(proposals)
    # Require a positive margin over the next best path cover with each new
    # edge excluded. Re-solve globally after removing ambiguous alternatives.
    while True:
        links = assign(len(x), weights)
        rejected = set()
        for edge in sorted(links - base.keys()):
            alt = assign(len(x), {k: v for k, v in weights.items() if k != edge})
            margin = sum(weights[k] for k in links - alt) - sum(weights[k] for k in alt - links)
            if margin < 0.035:
                rejected.add(edge)
                rejected.update((alt - links) - base.keys())
        if not rejected:
            break
        for k in rejected:
            weights.pop(k, None)
    return paths(x, links), sorted(links - base.keys()), sorted(base.keys() - links)
