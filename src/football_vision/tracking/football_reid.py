"""Offline learned ReID links. Input detections and per-frame slots are immutable."""

from collections import defaultdict

import numpy as np

from football_vision.tracking.global_paths import descriptor, solve
from football_vision.tracking.line_refinement import tint
from football_vision.tracking.observed_gap_trial import group


def project(values, weight):
    if weight.shape != (512, 512) or values.ndim != 2 or values.shape[1] != 512:
        raise ValueError("incompatible encoder")
    z = values @ weight.T
    scale = np.linalg.norm(z, axis=1, keepdims=True)
    if not np.isfinite(z).all() or np.any(scale < 1e-8):
        raise ValueError("invalid embedding")
    return z / scale


def profile(ids, rows, features):
    valid = [i for i in ids[:48] if i in features and abs(rows[i, 0] - rows[ids[0], 0]) <= 60]
    if not valid:
        return None
    z = np.stack([features[i] for i in valid])
    weight = rows[valid, 5] * np.maximum(0.1, np.median(z @ z.T, axis=1))
    v = weight @ z
    return v / max(np.linalg.norm(v), 1e-8), len(z)


def connect(rows, colors, features, mode):
    if mode not in ("strict", "standard", "broad", "distinct", "supported", "active", "short"):
        raise ValueError(mode)
    g = list(group(rows, 6).values())
    starts = [descriptor(rows, colors, np.array(ix)) for ix in g]
    right = [profile(ix, rows, features) for ix in g]

    def rivals(ids):
        # Other players visible at the same time provide hard negatives.
        t = rows[ids[0], 0]
        anchor = (rows[ids[0], 1:3] + rows[ids[0], 3:5]) / 2
        scale = rows[ids[0], 4] - rows[ids[0], 2]
        lo, hi = np.searchsorted(rows[:, 0], [t - 12, t + 13])
        pool = defaultdict(list)
        for k in range(lo, hi):
            if k not in features or rows[k, 6] == rows[ids[0], 6]:
                continue
            if np.linalg.norm((rows[k, 1:3] + rows[k, 3:5]) / 2 - anchor) > 8 * scale:
                continue
            pool[rows[k, 6]].append(k)
        visible = set(rows[rows[:, 0] == t, 6])
        return [
            profile(v, rows, features)[0]
            for tid, v in pool.items()
            if tid in visible and len(v) >= 2
        ]

    choices = []
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    norm = np.linalg.norm
    for i, ix in enumerate(g):
        left = profile(ix[::-1], rows, features)
        if left is None:
            continue
        a = descriptor(rows, colors, np.array(ix[::-1]))
        for j, b in enumerate(starts):
            dt = b[0] - a[0]
            if not 1 <= dt <= 125 or right[j] is None:
                continue
            s = (a[5] + b[5]) / 2
            diff = b[1:3] - a[1:3]
            distance = norm(diff) / s
            shape = abs(np.log(a[5] / b[5]))
            if distance > 0.4 + 0.105 * dt or shape > 0.27:
                continue
            kit = tint(a[8:], b[8:])
            if kit > 65:
                continue
            support = min(left[1], right[j][1])
            sim = float(left[0] @ right[j][0])
            if mode in ("distinct", "supported", "active", "short"):
                if support < 3 or sim < 0.60 or min(a[6], b[6]) < 0.45 or kit > 48:
                    continue
                if (
                    max(np.linalg.norm(diff - v * min(dt, 35)) / s for v in (a[3:5], b[3:5]))
                    > 0.65 + 0.07 * dt
                ):
                    continue
                if mode in ("active", "short"):
                    if dt > 50 and mode == "short":
                        continue
                    if min(a[6], b[6]) < 0.55 or kit > 38:
                        continue

                    def active(ids):
                        segment = rows[ids[:60]]
                        centers = (segment[:, 1:3] + segment[:, 3:5]) / 2
                        return len(ids) >= 8 and norm(np.ptp(centers, axis=0)) > 0.6 * np.median(
                            segment[:, 4] - segment[:, 2]
                        )

                    if not active(ix[::-1]) or not active(g[j]):
                        continue
                if mode in ("distinct", "active", "short"):
                    alternatives = [z @ right[j][0] for z in rivals(ix[::-1])] + [
                        z @ left[0] for z in rivals(g[j])
                    ]
                    if sim < max(alternatives, default=0) + 0.035:
                        continue
            elif mode == "strict":
                if support < 5 or sim < 0.76 or min(a[6], b[6]) < 0.52 or kit > 42:
                    continue
            elif mode == "standard":
                if support < 3 or sim < 0.65:
                    continue
            elif sim < 0.52 or (support < 2 and dt > 16):
                continue
            span = min(dt, 35)
            velocity = (a[7] * a[3:5] + b[7] * b[3:5]) / max(a[7] + b[7], 0.5)
            miss = norm(diff - span * velocity) / s
            cost = (
                0.30 * miss / (0.46 + 0.055 * dt)
                + 1.15 * (1 - sim)
                + 0.12 * kit / 55
                + 0.09 * shape / 0.23
                + 0.0018 * dt
            )
            if cost >= 0.98:
                continue
            choices.append((i, j, cost))
            outgoing[i].append(cost)
            incoming[j].append(cost)

    def clear(cost, opts):
        v = sorted(opts)
        return len(v) == 1 or (cost == v[0] and v[1] - cost > 0.09)

    edges = [
        (i, j, 1 - score)
        for i, j, score in choices
        if mode == "broad" or (clear(score, outgoing[i]) and clear(score, incoming[j]))
    ]
    parent = solve(len(g), edges)
    result = rows.copy()
    for j, ix in enumerate(g):
        while j in parent:
            j = parent[j]
        result[ix, 6] = rows[g[j][0], 6]
    return result, {"links": len(parent)}


def recover(rows, features):
    """Match an entire short fragment only with independent appearance on both sides."""
    g = group(rows, 6)
    starts = defaultdict(list)
    for j, ix in g.items():
        if 2 <= len(ix) <= 30:
            starts[int(rows[ix[0], 0])].append(j)
    proposals = defaultdict(list)
    xy = (rows[:, 1:3] + rows[:, 3:5]) / 2
    for i, ix in g.items():
        if len(ix) <= 30:
            continue
        for n in np.flatnonzero(np.diff(rows[ix, 0]) > 2):
            a, b = ix[n : n + 2]
            dt = int(rows[b, 0] - rows[a, 0])
            if dt > 80:
                continue
            h = (rows[a, 4] - rows[a, 2] + rows[b, 4] - rows[b, 2]) / 2
            if np.linalg.norm(xy[b] - xy[a]) / h > 0.55 + 0.12 * dt:
                continue
            for f in range(int(rows[a, 0]) + 1, int(rows[b, 0])):
                for j in starts.get(f, []):
                    ids = g[j]
                    if rows[ids[-1], 0] >= rows[b, 0]:
                        continue
                    w = (rows[ids, 0:1] - rows[a, 0]) / dt
                    error = np.linalg.norm(xy[ids] - xy[a] - w * (xy[b] - xy[a]), axis=1) / h
                    if error.max() > 0.87 or error.mean() > 0.5:
                        continue
                    l = profile(ix[: n + 1][::-1], rows, features)
                    r = profile(ix[n + 1 :], rows, features)
                    z = profile(ids, rows, features)
                    if any(q is None or q[1] < 2 for q in (l, r, z)):
                        continue
                    sim = min(l[0] @ z[0], r[0] @ z[0])
                    if sim > 0.65:
                        proposals[j].append((float(error.mean() + 1 - sim), i))
    result = rows.copy()
    occupied = set()
    count = 0
    for j, opts in sorted(proposals.items(), key=lambda kv: min(kv[1])):
        p = sorted(opts)
        if len(p) > 1 and p[1][0] - p[0][0] < 0.15:
            continue
        i = p[0][1]
        slots = {(i, f) for f in rows[g[j], 0]}
        if slots & occupied:
            continue
        occupied.update(slots)
        result[g[j], 6] = i
        count += 1
    return result, {"bridges": count}


def incremental(ref, learned, base):
    """Apply learned-only trajectory joins. Inputs must use identical boxes."""
    import itertools

    def links(x):
        if not np.array_equal(x[:, :6], ref[:, :6]):
            raise ValueError("misaligned rows")
        return {edge for ix in group(x, 6).values() for edge in itertools.pairwise(ix)}

    added = links(learned) - links(base) - links(ref)
    g = group(ref, 6)
    parent = {}
    for i, j in added:
        a, b = int(ref[i, 6]), int(ref[j, 6])
        if g[a][-1] != i or g[b][0] != j or ref[i, 0] >= ref[j, 0]:
            raise ValueError("not a forward endpoint join")
        parent[b] = a
    out = ref.copy()
    for j, ix in g.items():
        while j in parent:
            j = parent[j]
        out[ix, 6] = j
    return out, {"links": len(parent)}
