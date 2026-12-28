"""Re-check panoramic edges without changing v8's landmark file."""

from collections import defaultdict

import numpy as np
from scipy.optimize import least_squares

from football_vision.tracking import line_refinement as old
from football_vision.tracking.line_refinement import BOX, EXTRA, LANDMARKS, WORLD, project
from football_vision.tracking.observed_gap_trial import group

# 1400-wide panorama. Locations re-read from temporal medians with a 10 px grid.
REVISION = {
    "118575": {6: (268, 118), 15: (946, 71)},
    "132831": {3: (433, 107), 5: (1005, 143), 6: (312, 164), 7: (1118, 214)},
}
EDGE = [0, 2, 3, 5, 6, 7]
# Trace goal lines between anchors plus long edges of penalty areas.
TRACES = {
    "118575": [
        (0, 0, [(83, 184), (130, 166), (190, 144), (228, 130), (310, 101), (355, 86)]),
        (0, 105, [(1020, 75), (1060, 88), (1150, 117), (1190, 131), (1230, 146), (1290, 167)]),
        (1, 54.16, [(365, 89), (397, 84), (425, 80), (975, 74), (1005, 78), (1030, 81)]),
        (1, 68, [(428, 69), (490, 61), (590, 55), (815, 54), (902, 59), (958, 64)]),
    ],
    "132831": [
        (
            0,
            0,
            [(138, 259), (190, 230), (238, 203), (277, 182), (345, 145), (378, 130), (406, 117)],
        ),
        (0, 105, [(1040, 162), (1070, 180), (1090, 192), (1150, 232), (1190, 260), (1250, 302)]),
        (1, 54.16, [(405, 126), (438, 118), (461, 113), (980, 145), (1000, 151), (1020, 158)]),
        (1, 68, [(472, 99), (525, 91), (590, 84), (795, 88), (850, 98), (930, 116), (981, 134)]),
    ],
}


def fit(uv, world, m):
    initial = np.array([710, 500, 0, 0, 20, 0, 0, 4200, 12, 52.5, 0, 0, 0, 0])
    prior = np.array([55, 100, 0.10, 0.12, 35, 25, 85, 2000, 7, 5, 0.12, 25, 0.35, 0.15])
    lines = TRACES[m] + old.LINES[m][3:] + [(1, 0, EXTRA[m][1])]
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


def blend(uv, base, edge):
    # Retain central fit and transition smoothly to the boundary model.
    center = project(uv, base)
    side = project(uv, edge)
    a = np.clip((np.abs(center[:, 0] - 52.5) - 18) / 21, 0, 1)[:, None]
    return center + (2 / 3) * (side - center) * a * a * (3 - 2 * a)


def calibrate(m, rows):
    width, pts = LANDMARKS[m]
    uv = np.vstack([pts, EXTRA[m][0]]).astype(float)
    world = np.vstack([WORLD, BOX])
    for i, point in REVISION[m].items():
        uv[i] = point
    feet = np.column_stack([(rows[:, 1] + rows[:, 3]) / 2, rows[:, 4]]) * 1400 / width
    params = [old.fit(uv, world, m), fit(uv, world, m)]
    errors = {"refit_v8": [], "edge": []}
    estimates = []
    for i in range(len(uv)):
        train = (np.delete(uv, i, 0), np.delete(world, i, 0), m)
        a, b = old.fit(*train), fit(*train)
        estimates.append(blend(feet, a, b))
        pt = uv[i : i + 1]
        for k, pos in [("refit_v8", project(pt, a)), ("edge", blend(pt, a, b))]:
            errors[k].append(float(np.linalg.norm(pos[0] - world[i])))
    return (
        blend(feet, *params),
        np.stack(estimates, axis=1),
        {"points": uv.tolist(), "params": [p.tolist() for p in params], "errors": errors},
    )


def extend(rows, colors, xy, views):
    """Reciprocal gap matches with endpoint quality and predicted velocities."""
    g = group(rows, 6)
    outgoing = defaultdict(list)
    incoming = defaultdict(list)

    def end(ids):
        ix = [i for i in ids[:10] if abs(rows[i, 0] - rows[ids[0], 0]) <= 16]
        if len(ix) < 2:
            return None
        return old.signature(rows, colors, ix)

    starts = {j: end(ix) for j, ix in g.items()}
    norm = np.linalg.norm
    for i, ix in g.items():
        sig = end(ix[::-1])
        if sig is None:
            continue
        t, x, v, h, c, conf = sig
        for j, s in starts.items():
            if s is None:
                continue
            u, y, w, k, d, other = s
            dt = u - t
            if not 1 <= dt <= 55 or abs(np.log(k / h)) > 0.24:
                continue
            if min(conf, other) < 0.35 or max(conf, other) < 0.55:
                continue
            scale = (h + k) / 2
            distance = norm(y - x) / scale
            if distance > 0.4 + 0.105 * dt:
                continue
            mismatch = old.tint(c, d)
            if mismatch > 55:
                continue
            a, b = ix[-1], g[j][0]
            if old.stable(xy, views, a, b) and norm(xy[a] - xy[b]) > 2.6 + 0.48 * dt:
                continue
            travel = 0.5 * (v + w) * dt
            miss = norm(y - x - travel) / scale
            # Relax unreliable velocity only on very short fragments.
            if min(len(ix), len(g[j])) < 5 and dt <= 6:
                miss = min(miss, distance)
            cost = miss / (0.34 + 0.055 * dt) + mismatch / 100 + 0.006 * dt
            if cost < 1.17:
                incoming[j].append((cost, i))
                outgoing[i].append((cost, j))

    def unique(opts):
        ranked = sorted(opts)
        if len(ranked) == 1 or ranked[1][0] - ranked[0][0] > 0.25:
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


def short_returns(rows, colors, xy, views):
    """Resolve isolated fragments using two-sided Hermite trajectories."""
    tracks = group(rows, 6)
    starts = defaultdict(list)
    for j, ix in tracks.items():
        if len(ix) <= 25 and rows[ix[-1], 0] - rows[ix[0], 0] <= 32:
            starts[int(rows[ix[0], 0])].append(j)
    proposals = defaultdict(list)
    for i, ix in tracks.items():
        if len(ix) <= 25:
            continue
        for n in np.flatnonzero(np.diff(rows[ix, 0]) > 1):
            a, b = ix[n : n + 2]
            dt = rows[b, 0] - rows[a, 0]
            if dt > 90 or n < 2 or n + 3 >= len(ix):
                continue
            left = ix[max(0, n - 7) : n + 1][::-1]
            right = ix[n + 1 : n + 9]
            _, x, v, h, c, _ = old.signature(rows, colors, left)
            _, y, w, k, d, _ = old.signature(rows, colors, right)
            scale = (h + k) / 2
            if np.linalg.norm(y - x) / scale > 0.44 + 0.115 * dt:
                continue
            if abs(np.log(h / k)) > 0.25:
                continue
            for f in range(int(rows[a, 0]) + 1, int(rows[b, 0])):
                for j in starts.get(f, []):
                    ids = tracks[j]
                    if rows[ids[-1], 0] >= rows[b, 0]:
                        continue
                    mid = rows[ids]
                    weight = (mid[:, 0:1] - rows[a, 0]) / dt
                    feet = np.column_stack([(mid[:, 1] + mid[:, 3]) / 2, mid[:, 4]])
                    expected = (
                        x
                        + (y - x) * weight**2 * (3 - 2 * weight)
                        + dt * weight * (1 - weight) * ((1 - weight) * v - weight * w)
                    )
                    diff = np.linalg.norm(feet - expected, axis=1) / scale
                    if np.median(diff) > 0.37 + 0.004 * dt or diff.max() > 0.72:
                        continue
                    if abs(np.log(np.median(mid[:, 4] - mid[:, 2]) / scale)) > 0.29:
                        continue
                    z = np.median(colors[ids, 1:], axis=0)
                    kit = min(old.tint(c, z), old.tint(d, z))
                    if kit > 65:
                        continue
                    if old.stable(xy, views, a, b):
                        world = (1 - weight) * xy[a] + weight * xy[b]
                        if np.median(np.linalg.norm(xy[ids] - world, axis=1)) > 2 + 0.08 * dt:
                            continue
                    proposals[j].append((np.mean(diff) + kit / 200 + 0.002 * dt, i))
    result = rows.copy()
    occupied = set()
    joins = []
    for j, opts in sorted(proposals.items(), key=lambda item: min(item[1])):
        best = sorted(opts)
        if len(best) > 1 and best[1][0] - best[0][0] < 0.16:
            continue
        _, i = best[0]
        slots = {(i, f) for f in rows[tracks[j], 0]}
        if slots & occupied:
            continue
        occupied.update(slots)
        result[tracks[j], 6] = i
        joins.append([i, j])
    return result, joins


def local(rows, colors):
    """Match individual observations to trajectories fitted without the target frame."""
    proposals = defaultdict(list)
    center = (rows[:, 1:3] + rows[:, 3:5]) / 2
    height = rows[:, 4] - rows[:, 2]
    frame = group(rows, 0)
    for ix in group(rows, 6).values():
        if len(ix) < 8:
            continue
        ix = np.array(ix)
        time = rows[ix, 0]
        for offset in (2, 4):
            k = np.arange(offset + 1, len(ix) - offset - 1)
            if not len(k):
                continue
            left = ix[k - offset]
            right = ix[k + offset]
            keep = (time[k + offset] - time[k - offset]) <= 2 * offset + 8
            for ids in [ix[k[keep]]]:
                if not len(ids):
                    continue
                l, r = left[keep], right[keep]
                frac = (rows[ids, 0] - rows[l, 0]) / (rows[r, 0] - rows[l, 0])
                ref = center[l] + (center[r] - center[l]) * frac[:, None]
                error = np.linalg.norm(center[ids] - ref, axis=1) / height[ids]
                for n in np.flatnonzero(error > 0.16):
                    proposals[int(rows[ids[n], 0])].append(int(ids[n]))
    result = rows.copy()
    changes = []
    g = group(rows, 6)
    for f, ids in proposals.items():
        seen = frame[f]

        def prediction(i, f=f):
            ix = g[int(rows[i, 6])]
            k = np.searchsorted(ix, i)
            if k < 3 or k + 3 >= len(ix):
                return None
            a, b = ix[max(0, k - 5) : k], ix[k + 1 : k + 6]
            if f - rows[a[-3], 0] > 7 or rows[b[2], 0] - f > 7:
                return None
            ref = []
            for side in [a, b]:
                ref.append(
                    (
                        np.median(rows[side, 0]),
                        np.median(center[side], axis=0),
                        np.median(colors[side, 1:], axis=0),
                    )
                )
            (t, x, c), (u, y, d) = ref
            if old.tint(c, d) > 65:
                return None
            return x + (y - x) * (f - t) / (u - t), (c + d) / 2

        taken = set()
        candidates = []
        for i in sorted(set(ids)):
            p = prediction(i)
            if p is None:
                continue
            for j in seen:
                if i == j or np.linalg.norm(center[i] - center[j]) > 0.95 * height[i]:
                    continue
                q = prediction(j)
                if q is None:
                    continue
                h = (height[i] + height[j]) / 2
                direct = (np.linalg.norm(p[0] - center[i]) + np.linalg.norm(q[0] - center[j])) / h
                swap = (np.linalg.norm(p[0] - center[j]) + np.linalg.norm(q[0] - center[i])) / h
                color_gain = (
                    old.tint(p[1], colors[i, 1:])
                    + old.tint(q[1], colors[j, 1:])
                    - old.tint(p[1], colors[j, 1:])
                    - old.tint(q[1], colors[i, 1:])
                )
                gain = direct - swap + color_gain / 280
                if swap < 0.38 and direct - swap > 0.18 and gain > 0.32 and color_gain >= -12:
                    candidates.append((gain, i, j))
        for _, i, j in sorted(candidates, reverse=True):
            if i in taken or j in taken:
                continue
            taken.update([i, j])
            result[[i, j], 6] = rows[[j, i], 6]
            changes.append([f, i, j])
    return result, changes


def vacancy(rows, colors):
    """Repair a local outlier only when the receiving ID is absent in that frame."""
    g = group(rows, 6)
    frames = group(rows, 0)
    center = (rows[:, 1:3] + rows[:, 3:5]) / 2
    height = rows[:, 4] - rows[:, 2]
    choices = defaultdict(list)
    norm = np.linalg.norm
    for tid, ix in g.items():
        if len(ix) < 12:
            continue
        for n in np.flatnonzero(np.diff(rows[ix, 0]) > 1):
            a, b = ix[n : n + 2]
            dt = int(rows[b, 0] - rows[a, 0])
            if dt > 15 or n < 2 or n + 3 >= len(ix):
                continue
            h = (height[a] + height[b]) / 2
            if norm(center[b] - center[a]) > h * (0.35 + 0.11 * dt):
                continue
            refs = [
                np.median(colors[s, 1:], axis=0) for s in (ix[n - 2 : n + 1], ix[n + 1 : n + 4])
            ]
            if old.tint(*refs) > 70:
                continue
            for f in range(int(rows[a, 0]) + 1, int(rows[b, 0])):
                target = center[a] + (center[b] - center[a]) * ((f - rows[a, 0]) / dt)
                candidates = np.array(frames.get(f, []), int)
                distances = norm(center[candidates] - target, axis=1) / h
                for loc in np.flatnonzero(distances < 0.26):
                    i = candidates[loc]
                    if abs(np.log(height[i] / h)) > 0.25:
                        continue
                    donor = g[int(rows[i, 6])]
                    k = np.searchsorted(donor, i)
                    if len(donor) < 6 or k < 2 or k + 2 >= len(donor):
                        continue
                    l, r = donor[k - 1], donor[k + 1]
                    if rows[r, 0] - rows[l, 0] > 10:
                        continue
                    position = center[l] + (center[r] - center[l]) * (f - rows[l, 0]) / (
                        rows[r, 0] - rows[l, 0]
                    )
                    departure = norm(center[i] - position) / h
                    if departure < 0.23 or departure - distances[loc] < 0.16:
                        continue
                    source = np.median(colors[donor[k - 2 : k] + donor[k + 1 : k + 3], 1:], axis=0)
                    dest_score = np.mean([old.tint(colors[i, 1:], z) for z in refs])
                    gain = old.tint(colors[i, 1:], source) - dest_score
                    if dest_score > 52 or gain < 8:
                        continue
                    choices[i].append((departure - distances[loc] + gain / 250, tid))
    result = rows.copy()
    occupied = set()
    changed = []
    for i, opts in sorted(choices.items(), key=lambda item: -max(item[1])[0]):
        opts.sort(reverse=True)
        if len(opts) > 1 and opts[0][0] - opts[1][0] < 0.14:
            continue
        tid = opts[0][1]
        slot = (rows[i, 0], tid)
        if slot in occupied:
            continue
        occupied.add(slot)
        result[i, 6] = tid
        changed.append((int(i), int(rows[i, 6]), tid))
    return result, changed
