"""Angular panorama model and conservative offline track joins, 25 fps."""

import numpy as np
from scipy.optimize import least_squares

from football_vision.tracking.observed_gap_trial import group
from football_vision.tracking.pitch_memory import LANDMARKS, WORLD
from football_vision.tracking.sports_link import endpoint


def project(uv, p):
    cx, f, k, shift, cy, slope, bend, scale, d, x0 = p
    u, v = np.asarray(uv).T
    a = (u - cx - shift * (v - 120)) / f
    theta = a + k * a**3
    r = scale / np.maximum(v - cy - slope * a - bend * a * a, 5)
    return np.column_stack([x0 + r * np.sin(theta), r * np.cos(theta) - d])


def fit(uv, world, near):
    initial = np.array([710, 500, 0, 0, 20, 0, 0, 4200, 12, 52.5])
    prior = np.array([55, 100, 0.10, 0.12, 35, 25, 85, 2000, 7, 5])

    def residual(p):
        return np.r_[
            (project(uv, p) - world).flatten(), project(near, p)[:, 1], (p - initial) / prior
        ]

    return least_squares(
        residual,
        initial,
        bounds=(
            [560, 300, -0.2, -0.4, -100, -80, -80, 500, 1, 35],
            [850, 800, 0.3, 0.4, 70, 80, 200, 12000, 35, 70],
        ),
    ).x


EXTRA = {
    "118575": (
        [(243, 155), (1149, 144), (443, 77), (931, 75)],
        [(175, 220), (350, 234), (550, 244), (900, 238), (1100, 223), (1250, 204)],
    ),
    "132831": (
        [(270, 220), (1152, 275), (475, 107), (961, 139)],
        [(200, 308), (400, 365), (600, 402), (900, 416), (1050, 402), (1200, 369)],
    ),
}
BOX = np.array([(16.5, 13.84), (88.5, 13.84), (16.5, 54.16), (88.5, 54.16)])


def calibrate(m, rows):
    width, pts = LANDMARKS[m]
    extra, near = EXTRA[m]
    uv = np.vstack([pts, extra])
    world = np.vstack([WORLD, BOX])
    xy = np.column_stack([(rows[:, 1] + rows[:, 3]) / 2, rows[:, 4]]) * 1400 / width
    params = fit(uv, world, near)
    errors = []
    estimates = []
    for i, point in enumerate(uv):
        p = fit(np.delete(uv, i, 0), np.delete(world, i, 0), near)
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


def speed_reject(pos, views, a, b, dt):
    # Reject only when the full fit and every leave-one-out fit agree locally.
    for i in [a, b]:
        if (pos[i] < 0).any() or (pos[i] > [105, 68]).any():
            return False
        if np.percentile(np.linalg.norm(views[i] - pos[i], axis=1), 90) > 2:
            return False
    limit = 3 + 12 * dt / 25
    return bool(
        np.linalg.norm(pos[a] - pos[b]) > limit
        and np.all(np.linalg.norm(views[a] - views[b], axis=1) > limit)
    )


def reconcile(rows, features, memory, original, candidates, pos=None, views=None, identity=True):
    """Prioritize v5. Extend only mutually supported paths, never displace a link."""
    groups = group(rows, 6)
    parent = {}
    following = set()
    blocked = added = 0
    for extra, pairs in [(False, original), (True, candidates if identity else [])]:
        for i, j in pairs:
            if i in following or j in parent:
                continue
            left, right = groups[i], groups[j]
            a, b = left[-1], right[0]
            dt = rows[b, 0] - rows[a, 0]
            if dt <= 0 or dt > 125:
                continue
            if pos is not None and speed_reject(pos, views, a, b, dt):
                blocked += 1
                continue
            if extra:
                if i not in memory or j not in memory or min(len(left), len(right)) < 12:
                    continue
                l = endpoint(rows, features, left[::-1])
                r = endpoint(rows, features, right)
                if l is None or r is None:
                    continue
                _, x, v, h, z = l
                _, y, w, k, u = r
                if abs(np.log(k / h)) > 0.18:
                    continue
                # Require both a history match and local evidence at the break.
                if memory[i] @ memory[j] < 0.78 or z @ u < 0.6:
                    continue
                scale = (h + k) / 2
                diff = y - x
                if np.linalg.norm(diff) / scale > 0.35 + 0.085 * dt:
                    continue
                miss = [np.linalg.norm(diff - s * min(dt, 40)) / scale for s in (v, w)]
                if min(miss) > 0.35 + 0.032 * dt or max(miss) > 0.75 + 0.065 * dt:
                    continue
                if min(np.median(rows[left[-8:], 5]), np.median(rows[right[:8], 5])) < 0.55:
                    continue
                added += 1
            parent[j] = i
            following.add(i)
    output = rows.copy()
    for j, ix in groups.items():
        while j in parent:
            j = parent[j]
        output[ix, 6] = j
    return output, {
        "pairs": [[i, j] for j, i in parent.items()],
        "links": len(parent),
        "added": added,
        "speed_veto": blocked,
    }


def mutual_history(rows, memory, pairs):
    """Match remaining endpoints by trajectory proximity and pooled appearance."""
    occupied = {i for i, j in pairs}
    claimed = {j for i, j in pairs}
    g = group(rows, 6)
    outgoing = {}
    incoming = {}
    for i, z in memory.items():
        if i in occupied:
            continue
        a = rows[g[i][-1]]
        for j, u in memory.items():
            if j in claimed:
                continue
            b = rows[g[j][0]]
            dt = b[0] - a[0]
            if not 1 <= dt <= 125:
                continue
            d = np.linalg.norm(b[1:3] - a[1:3]) / (a[4] - a[2])
            if d > 0.5 + 0.1 * dt:
                continue
            cost = 1 - z @ u + 0.15 * d / (0.5 + 0.1 * dt) + dt / 1250
            outgoing.setdefault(i, []).append((cost, j))
            incoming.setdefault(j, []).append((cost, i))

    def unique(options):
        best = sorted(options)
        if len(best) == 1 or best[1][0] - best[0][0] > 0.05:
            return best[0][1]

    result = []
    for i, opts in outgoing.items():
        j = unique(opts)
        if j is not None and unique(incoming[j]) == i:
            result.append((i, j))
    return result


def bridge(rows, colors):
    """Absorb whole short fragments only inside a single bounded gap."""
    groups = group(rows, 6)
    starts = {}
    for j, ix in groups.items():
        if len(ix) <= 8 and rows[ix[-1], 0] - rows[ix[0], 0] <= 10:
            starts.setdefault(int(rows[ix[0], 0]), []).append(j)
    proposals = {}
    for i, ix in groups.items():
        if len(ix) < 12:
            continue
        for n in np.flatnonzero(np.diff(rows[ix, 0]) > 1):
            if n < 2 or n + 3 >= len(ix):
                continue
            a, b = rows[ix[n : n + 2]]
            dt = b[0] - a[0]
            if dt > 25:
                continue
            h = (a[4] - a[2] + b[4] - b[2]) / 2
            if np.linalg.norm(a[1:3] - b[1:3]) / h > 0.25 + 0.09 * dt:
                continue
            refs = [
                np.median(colors[s, 1:], axis=0) for s in (ix[n - 2 : n + 1], ix[n + 1 : n + 4])
            ]
            for f in range(int(a[0]) + 1, int(b[0])):
                for j in starts.get(f, []):
                    ids = groups[j]
                    if rows[ids[-1], 0] >= b[0]:
                        continue
                    mid = rows[ids]
                    expected = a[1:5] + (b[1:5] - a[1:5]) * (mid[:, 0:1] - a[0]) / dt
                    error = np.linalg.norm(mid[:, 1:5] - expected, axis=1) / (h * np.sqrt(2))
                    if error.max() > 0.36 or np.median(error) > 0.21:
                        continue
                    color = np.median(colors[ids, 1:], axis=0)
                    distance = np.linalg.norm((refs - color).reshape(2, 3, 3), axis=2) @ np.array(
                        [0.5, 0.3, 0.2]
                    )
                    if distance.mean() > 50 or distance.min() > 36:
                        continue
                    cost = np.mean(error) + distance.mean() / 400
                    proposals.setdefault(j, []).append((float(cost), i))
    result = rows.copy()
    occupied = set()
    joins = []
    for j, opts in sorted(proposals.items(), key=lambda item: min(item[1])):
        best = sorted(opts)
        if len(best) > 1 and best[1][0] - best[0][0] < 0.1:
            continue
        _, i = best[0]
        slots = {(i, f) for f in rows[groups[j], 0]}
        if slots & occupied:
            continue
        occupied.update(slots)
        result[groups[j], 6] = i
        joins.append([i, j])
    return result, joins
