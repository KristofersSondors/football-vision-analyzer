"""Use line constraints on fixed panoramas and require support on both sides of crossings."""

from collections import defaultdict

import numpy as np
from scipy.optimize import least_squares

from football_vision.tracking.observed_gap_trial import group
from football_vision.tracking.panorama_link import BOX, EXTRA
from football_vision.tracking.pitch_memory import LANDMARKS, WORLD

# Independent samples along lines in 1400-wide views. Coordinates on the
# other axis are unknown. No projected player locations are used to fit.
LINES = {
    "118575": [
        (0, 0, [(63, 190), (120, 164), (212, 122), (290, 98), (345, 84)]),
        (0, 105, [(1040, 80), (1092, 96), (1170, 122), (1240, 148), (1300, 170)]),
        (1, 68, [(460, 64), (540, 58), (620, 54), (780, 53), (860, 56), (930, 61)]),
        (0, 52.5, [(696, 65), (706, 122), (714, 167), (722, 212)]),
        (0, 16.5, [(280, 140), (330, 120), (375, 102), (410, 88)]),
        (0, 88.5, [(1100, 127), (1050, 110), (995, 91)]),
        (1, 13.84, [(164, 161), (208, 158), (1180, 145), (1220, 147)]),
    ],
    "132831": [
        (0, 0, [(155, 248), (203, 221), (250, 196), (348, 147), (405, 122)]),
        (0, 105, [(960, 130), (1000, 151), (1050, 178), (1180, 252), (1250, 302)]),
        (1, 68, [(555, 84), (615, 81), (672, 80), (780, 86), (830, 94), (880, 104)]),
        (0, 52.5, [(728, 100), (729, 178), (730, 234), (731, 322)]),
        (0, 16.5, [(300, 200), (350, 168), (400, 140), (435, 120)]),
        (0, 88.5, [(1000, 163), (1040, 190), (1090, 226), (1120, 250)]),
        (1, 13.84, [(218, 224), (247, 222), (1170, 277), (1195, 281)]),
    ],
}


def project(uv, p):
    cx, f, k, shift, cy, slope, bend, scale, d, x0, q, h, s, t = p
    u, v = np.asarray(uv).T
    a = (u - cx - shift * (v - 120)) / f
    theta = a + k * a**3 + q * a * (v - 120) / 150
    r = (
        scale
        * np.exp(s * a * a + t * a)
        / np.maximum(v - cy - slope * a - bend * a * a - h * a**4, 5)
    )
    return np.column_stack([x0 + r * np.sin(theta), r * np.cos(theta) - d])


def fit(uv, world, m):
    initial = np.array([710, 500, 0, 0, 20, 0, 0, 4200, 12, 52.5, 0, 0, 0, 0])
    prior = np.array([55, 100, 0.10, 0.12, 35, 25, 85, 2000, 7, 5, 0.12, 25, 0.35, 0.15])
    lines = LINES[m] + [(1, 0, EXTRA[m][1])]
    coords = np.vstack([markers for _, _, markers in lines])
    axis = np.repeat([a for a, _, _ in lines], [len(markers) for _, _, markers in lines])
    targets = np.repeat([v for _, v, _ in lines], [len(markers) for _, _, markers in lines])

    def residual(p):
        error = project(coords, p)[np.arange(len(coords)), axis] - targets
        return np.r_[(project(uv, p) - world).flatten(), error, (p - initial) / prior]

    return least_squares(
        residual,
        initial,
        loss="soft_l1",
        f_scale=2,
        bounds=(
            [560, 300, -0.2, -0.4, -100, -80, -80, 500, 1, 35, -0.3, -70, -0.8, -0.4],
            [850, 800, 0.3, 0.4, 70, 80, 200, 12000, 35, 70, 0.3, 70, 0.8, 0.4],
        ),
    ).x


def calibrate(m, rows):
    width, pts = LANDMARKS[m]
    extra, _ = EXTRA[m]
    uv = np.vstack([pts, extra])
    world = np.vstack([WORLD, BOX])
    xy = np.column_stack([(rows[:, 1] + rows[:, 3]) / 2, rows[:, 4]]) * 1400 / width
    params = fit(uv, world, m)
    errors = []
    estimates = []
    for i, point in enumerate(uv):
        p = fit(np.delete(uv, i, 0), np.delete(world, i, 0), m)
        errors.append(float(np.linalg.norm(project(point[None], p)[0] - world[i])))
        estimates.append(project(xy, p))
    return (
        project(xy, params),
        np.stack(estimates, axis=1),
        {
            "parameters": params.tolist(),
            "errors": errors,
            "median_original_12": float(np.median(errors[:12])),
        },
    )


def signature(rows, colors, idx):
    r = rows[idx]
    t = r[:, 0]
    h = np.median(r[:, 4] - r[:, 2])
    xy = np.column_stack(((r[:, 1] + r[:, 3]) / 2, r[:, 4]))
    slope = (t - t.mean()) @ xy / np.sum((t - t.mean()) ** 2)
    point = np.median(xy - (t - t[0])[:, None] * slope, axis=0)
    return t[0], point, slope, h, np.median(colors[idx, 1:], axis=0), np.median(r[:, 5])


def tint(a, b):
    return np.linalg.norm((a - b).reshape(3, 3), axis=1) @ np.array([0.55, 0.3, 0.15])


def adjacent(rows, colors, pos, views):
    """Use reciprocal short-gap motion and kit matches even for 3-4 frame tracks."""
    g = group(rows, 6)

    def end(ix):
        ids = [i for i in ix[:8] if abs(rows[i, 0] - rows[ix[0], 0]) <= 10]
        if len(ids) >= 3:
            return signature(rows, colors, ids)

    starts = {j: end(ix) for j, ix in g.items()}
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    norm = np.linalg.norm
    for i, ix in g.items():
        sig = end(ix[::-1])
        if sig is None:
            continue
        t, x, v, h, c, conf = sig
        for j, right in starts.items():
            if right is None:
                continue
            u, y, w, k, d, other = right
            dt = u - t
            if not 1 <= dt <= 18 or abs(np.log(k / h)) > 0.23:
                continue
            if min(conf, other) < 0.4 or max(conf, other) < 0.6:
                continue
            scale = (h + k) / 2
            distance = norm(y - x) / scale
            if distance > 0.28 + 0.095 * dt:
                continue
            mismatch = tint(c, d)
            if mismatch > 48:
                continue
            a, b = ix[-1], g[j][0]
            if stable(pos, views, a, b) and norm(pos[a] - pos[b]) > 2.5 + 0.48 * dt:
                continue
            errors = [norm(y - x - s * dt) / scale for s in (v, w)]
            motion = (0.7 * min(errors) + 0.3 * max(errors)) / (0.23 + 0.044 * dt)
            score = motion + mismatch / 100 + 0.012 * dt
            if score < 1.17:
                incoming[j].append((score, i))
                outgoing[i].append((score, j))

    def unique(opts):
        ranked = sorted(opts)
        if len(ranked) == 1 or ranked[1][0] - ranked[0][0] > 0.24:
            return ranked[0][1]

    parent = {}
    for i, opts in outgoing.items():
        j = unique(opts)
        if j is not None and unique(incoming[j]) == i:
            parent[j] = i
    result = rows.copy()
    for j, ix in g.items():
        while j in parent:
            j = parent[j]
        result[ix, 6] = j
    return result, [[i, j] for j, i in parent.items()]


def stable(pos, views, a, b):
    for i in (a, b):
        x, y = pos[i]
        if not (12 < x < 93 and 5 < y < 60):
            return False
        if np.max(np.linalg.norm(views[i] - pos[i], axis=1)) > 2:
            return False
    return True


def crossings(rows, colors):
    """Consider label exchanges only at close encounters with two-sided support."""
    g = group(rows, 6)
    near = defaultdict(list)
    for f, ix in group(rows, 0).items():
        r = rows[ix]
        xy = (r[:, 1:3] + r[:, 3:5]) / 2
        height = r[:, 4] - r[:, 2]
        dist = np.linalg.norm(xy[:, None] - xy, axis=2) / np.maximum(height[:, None], height)
        for a, b in zip(*np.where(np.triu(dist < 0.64, 1))):
            i, j = sorted([int(r[a, 6]), int(r[b, 6])])
            near[i, j].append((f, dist[a, b]))
    events = []
    for (i, j), hits in near.items():
        for segment in np.split(
            np.array(hits), np.where(np.diff(np.array(hits)[:, 0]) > 14)[0] + 1
        ):
            t = int(segment[segment[:, 1].argmin(), 0])

            def side(tid, sign, t=t):
                ix = np.array(g[tid])
                offset = sign * (rows[ix, 0] - t)
                sel = ix[(offset >= 4) & (offset <= 17)]
                if len(sel) < 6:
                    return None
                return signature(rows, colors, sel if sign == 1 else sel[::-1])

            ends = [side(k, s) for s in (-1, 1) for k in (i, j)]
            if any(e is None for e in ends):
                continue
            a, b, c, d = ends

            def cost(l, r, t=t):
                p = l[1] + (t - l[0]) * l[2]
                q = r[1] + (t - r[0]) * r[2]
                h = (l[3] + r[3]) / 2
                return (np.linalg.norm(p - q) + 5 * np.linalg.norm(l[2] - r[2])) / h

            straight = cost(a, c) + cost(b, d)
            swap = cost(a, d) + cost(b, c)
            old = tint(a[4], c[4]) + tint(b[4], d[4])
            new = tint(a[4], d[4]) + tint(b[4], c[4])
            if old - new > 48 and new < 88 and swap < 1.65 and swap < straight + 0.1:
                events.append((t, i, j))
    result = rows.copy()
    mapping = {i: i for i in g}
    for t, i, j in sorted(events):
        mapping[i], mapping[j] = mapping[j], mapping[i]
        for k in (i, j):
            idx = np.array(g[k])
            result[idx[rows[idx, 0] >= t], 6] = mapping[k]
    return result, sorted(events)


def contained(rows, colors, pos, views):
    """Match brief whole fragments against two-sided trajectory and kit context."""
    tracks = group(rows, 6)
    starts = defaultdict(list)
    for j, ix in tracks.items():
        if len(ix) <= 16 and rows[ix[-1], 0] - rows[ix[0], 0] <= 22:
            starts[int(rows[ix[0], 0])].append(j)
    proposals = defaultdict(list)
    for i, ix in tracks.items():
        if len(ix) < 17:
            continue
        for n in np.flatnonzero(np.diff(rows[ix, 0]) > 1):
            a, b = ix[n : n + 2]
            dt = rows[b, 0] - rows[a, 0]
            if dt > 60 or n < 1 or n + 2 >= len(ix):
                continue
            before = ix[max(0, n - 5) : n + 1]
            after = ix[n + 1 : n + 7]
            h = np.mean(rows[[a, b], 4] - rows[[a, b], 2])
            if np.linalg.norm(rows[b, 1:3] - rows[a, 1:3]) > h * (0.45 + 0.12 * dt):
                continue
            refs = [np.median(colors[s, 1:], axis=0) for s in (before, after)]
            for f in range(int(rows[a, 0]) + 1, int(rows[b, 0])):
                for j in starts.get(f, []):
                    ids = tracks[j]
                    if rows[ids[-1], 0] >= rows[b, 0]:
                        continue
                    mid = rows[ids]
                    weight = (mid[:, 0:1] - rows[a, 0]) / dt
                    pred = (1 - weight) * rows[a, 1:5] + weight * rows[b, 1:5]
                    delta = mid[:, 1:5] - pred
                    diff = np.linalg.norm((delta[:, :2] + delta[:, 2:]) / 2, axis=1) / h
                    if np.median(diff) > 0.29 + 0.003 * dt or diff.max() > 0.58:
                        continue
                    if abs(np.log(np.median(mid[:, 4] - mid[:, 2]) / h)) > 0.25:
                        continue
                    kit = np.median(colors[ids, 1:], axis=0)
                    dist = [tint(kit, r) for r in refs]
                    if min(dist) > 55 or np.mean(dist) > 74:
                        continue
                    if stable(pos, views, a, b):
                        world = (1 - weight) * pos[a] + weight * pos[b]
                        if np.median(np.linalg.norm(pos[ids] - world, axis=1)) > 2 + 0.07 * dt:
                            continue
                    cost = np.mean(diff) + np.mean(dist) / 320 + 0.002 * dt
                    proposals[j].append((cost, i))
    result = rows.copy()
    occupied = set()
    joins = []
    for j, opts in sorted(proposals.items(), key=lambda item: min(item[1])):
        best = sorted(opts)
        if len(best) > 1 and best[1][0] - best[0][0] < 0.13:
            continue
        _, i = best[0]
        slots = {(i, f) for f in rows[tracks[j], 0]}
        if slots & occupied:
            continue
        occupied.update(slots)
        result[tracks[j], 6] = i
        joins.append([i, j])
    return result, joins
