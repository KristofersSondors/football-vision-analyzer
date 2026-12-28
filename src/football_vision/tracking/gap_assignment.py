"""Offline two-sided assignment of existing observations to vacant track slots."""

from collections import defaultdict

import numpy as np

from football_vision.tracking.line_refinement import tint
from football_vision.tracking.observed_gap_trial import group


def proposals(rows, colors):
    tracks = group(rows, 6)
    frames = group(rows, 0)
    xy = (rows[:, 1:3] + rows[:, 3:5]) / 2
    height = rows[:, 4] - rows[:, 2]
    norm = np.linalg.norm

    def support(left, right, i):
        a, b = left[-1], right[0]
        dt = rows[b, 0] - rows[a, 0]
        h = (height[a] + height[b]) / 2
        w = (rows[i, 0] - rows[a, 0]) / dt
        delta = norm(xy[i] - ((1 - w) * xy[a] + w * xy[b])) / h
        size = abs(np.log(height[i] / h))
        refs = [np.median(colors[s, 1:], axis=0) for s in (left, right)]
        kit = np.mean([tint(colors[i, 1:], ref) for ref in refs])
        return delta, size, kit, tint(*refs)

    def score(distance, shape, color, spread):
        return distance + shape * 0.45 + min(color, 120) / 300 + min(spread, 100) / 1000

    options = defaultdict(list)
    for tid, ix in tracks.items():
        if len(ix) < 8:
            continue
        for n in np.flatnonzero(np.diff(rows[ix, 0]) > 1):
            a, b = ix[n : n + 2]
            dt = int(rows[b, 0] - rows[a, 0])
            if dt > 26 or n < 2 or n + 3 >= len(ix):
                continue
            if rows[a, 0] - rows[ix[n - 2], 0] > 6 or rows[ix[n + 3], 0] - rows[b, 0] > 6:
                continue
            h = (height[a] + height[b]) / 2
            if norm(xy[b] - xy[a]) / h > 0.35 + 0.1 * dt:
                continue
            left = ix[max(0, n - 4) : n + 1]
            right = ix[n + 1 : n + 6]
            for f in range(int(rows[a, 0]) + 1, int(rows[b, 0])):
                cand = np.array(frames.get(f, []), int)
                w = (f - rows[a, 0]) / dt
                expected = (1 - w) * xy[a] + w * xy[b]
                for i in cand[norm(xy[cand] - expected, axis=1) < h * (0.27 + 0.005 * dt)]:
                    dst = support(left, right, i)
                    if dst[1] > 0.28 or dst[2] > 75 or dst[3] > 80:
                        continue
                    donor = tracks[int(rows[i, 6])]
                    k = np.searchsorted(donor, i)
                    before = donor[max(0, k - 5) : k]
                    after = donor[k + 1 : k + 6]
                    if not before or not after:
                        continue
                    if rows[after[0], 0] - rows[before[-1], 0] > 28:
                        continue
                    src = support(before, after, i)
                    gain = score(*src) - score(*dst)
                    if gain <= 0:
                        continue
                    options[int(i)].append(
                        (
                            float(gain),
                            tid,
                            float(src[0] - dst[0]),
                            float(src[2] - dst[2]),
                            float(dst[0]),
                            float(dst[2]),
                        )
                    )
    return options


def apply(rows, options, mode):
    if mode not in ("consensus", "motion", "joint"):
        raise ValueError(mode)
    out = rows.copy()
    occupied = set()
    changes = []
    for i, opts in sorted(options.items(), key=lambda item: -max(item[1])[0]):
        ranked = sorted(opts, reverse=True)
        gain, tid, move, kit, dist, tint_error = ranked[0]
        slot = (rows[i, 0], tid)
        if slot in occupied or (len(opts) > 1 and gain - ranked[1][0] < 0.10):
            continue
        if mode == "consensus" and not (gain > 0.17 and move > 0.09 and kit > 5):
            continue
        if mode == "motion" and not (gain > 0.19 and move > 0.18 and kit >= -15):
            continue
        if mode == "joint" and not (
            gain > 0.13 and move > 0.04 and kit >= -15 and dist < 0.26 and tint_error < 60
        ):
            continue
        out[i, 6] = tid
        occupied.add(slot)
        changes.append([i, int(rows[i, 6]), tid])
    return out, {"changes": changes}


def continuous(rows, colors, features=None, *, bidirectional=False, moving=False):
    """Match intact paths using two independent velocity estimates and kit continuity."""
    from football_vision.tracking.global_paths import descriptor, solve

    g = list(group(rows, 6).values())
    starts = [descriptor(rows, colors, np.array(ix)) for ix in g]
    edges = []
    for i, ix in enumerate(g):
        a = descriptor(rows, colors, np.array(ix[::-1]))
        for j, b in enumerate(starts):
            dt = b[0] - a[0]
            if not 1 <= dt <= 80:
                continue
            scale = (a[5] + b[5]) / 2
            diff = b[1:3] - a[1:3]
            if np.linalg.norm(diff) / scale > 0.35 + 0.085 * dt:
                continue
            shape = abs(np.log(a[5] / b[5]))
            if shape > 0.25:
                continue
            kit = tint(a[8:], b[8:])
            if kit > 55:
                continue
            # Interpolate velocity only from ends having enough temporal support.
            support = a[7] + b[7]
            v = (a[7] * a[3:5] + b[7] * b[3:5]) / max(support, 0.5)
            error = np.linalg.norm(diff - v * min(dt, 35)) / scale
            if support < 0.8 and dt > 10:
                continue
            gain = 1 - error / (0.45 + 0.055 * dt) - kit / 145 - shape - 0.003 * dt
            if moving:
                # Reject static clutter and require stable, independently observed kit colors.
                def reliable(ids):
                    part = rows[ids]
                    h = np.median(part[:, 4] - part[:, 2])
                    center = (part[:, 1:3] + part[:, 3:5]) / 2
                    return (
                        len(ids) >= 6
                        and np.median(part[:, 5]) >= 0.55
                        and np.linalg.norm(np.ptp(center, axis=0)) > 0.6 * h
                    )

                if not reliable(ix) or not reliable(g[j]):
                    continue
                if kit > 36 or shape > 0.19:
                    continue
            if features is not None:

                def pool(indices):
                    vectors = [features[k] for k in indices if k in features]
                    if len(vectors) < 3:
                        return None
                    vec = np.mean(vectors, axis=0)
                    return vec / max(np.linalg.norm(vec), 1e-8)

                l, r = pool(ix[-16:]), pool(g[j][:16])
                if l is None or r is None or l @ r < 0.65:
                    continue
                if bidirectional:
                    residual = max(
                        np.linalg.norm(diff - u * min(dt, 35)) / scale for u in (a[3:5], b[3:5])
                    )
                    if residual > 0.55 + 0.06 * dt or min(a[7], b[7]) < 0.6:
                        continue
                gain -= 0.4 * (1 - l @ r)
            if gain > 0.06:
                edges.append((i, j, float(gain)))
    parent = solve(len(g), edges)
    result = rows.copy()
    for j, ix in enumerate(g):
        while j in parent:
            j = parent[j]
        result[ix, 6] = rows[g[j][0], 6]
    return result, {}


def interpolate(rows, colors):
    """Place full orphan tracks inside gaps by agreement with both flanks."""
    g = group(rows, 6)
    xy = (rows[:, 1:3] + rows[:, 3:5]) / 2
    height = rows[:, 4] - rows[:, 2]
    choices = defaultdict(list)
    starts = defaultdict(list)
    for j, ix in g.items():
        if rows[ix[-1], 0] - rows[ix[0], 0] <= 30:
            starts[int(rows[ix[0], 0])].append(j)
    for i, ix in g.items():
        if rows[ix[-1], 0] - rows[ix[0], 0] <= 30:
            continue
        for n in np.flatnonzero(np.diff(rows[ix, 0]) > 1):
            a, b = ix[n : n + 2]
            dt = int(rows[b, 0] - rows[a, 0])
            if dt > 80:
                continue
            h = (height[a] + height[b]) / 2
            if np.linalg.norm(xy[b] - xy[a]) / h > 0.5 + 0.12 * dt:
                continue
            for f in range(int(rows[a, 0]) + 1, int(rows[b, 0])):
                for j in starts.get(f, []):
                    ids = g[j]
                    if rows[ids[-1], 0] >= rows[b, 0]:
                        continue
                    w = (rows[ids, 0:1] - rows[a, 0]) / dt
                    error = np.linalg.norm(xy[ids] - xy[a] - w * (xy[b] - xy[a]), axis=1) / h
                    if error.max() > 0.72 or np.median(error) > 0.38 + 0.002 * dt:
                        continue
                    if abs(np.log(np.median(height[ids]) / h)) > 0.28:
                        continue
                    refs = [
                        np.median(colors[s, 1:], axis=0)
                        for s in (ix[max(0, n - 5) : n + 1], ix[n + 1 : n + 7])
                    ]
                    c = np.median(colors[ids, 1:], axis=0)
                    distance = np.mean([tint(c, r) for r in refs])
                    if distance < 68:
                        choices[j].append((float(error.mean() + distance / 250), i))
    result = rows.copy()
    occupied = set()
    for j, opts in sorted(choices.items(), key=lambda item: min(item[1])):
        p = sorted(opts)
        if len(p) > 1 and p[1][0] - p[0][0] < 0.16:
            continue
        i = p[0][1]
        slots = {(i, f) for f in rows[g[j], 0]}
        if slots & occupied:
            continue
        occupied.update(slots)
        result[g[j], 6] = i
    return result, {}
