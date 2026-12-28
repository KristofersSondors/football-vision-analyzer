"""Offline two-player identity exchange at a short disappearance."""

from collections import defaultdict

import numpy as np

from football_vision.tracking.observed_gap_trial import group


def candidates(rows, colors, features):
    t = rows[:, 0].astype(int)
    if np.any(np.diff(t) < 0) or len(set(zip(t, rows[:, 6]))) != len(t):
        raise ValueError("unsorted rows or duplicate slot")
    tracks = {k: np.asarray(v) for k, v in group(rows, 6).items()}
    xy = (rows[:, 1:3] + rows[:, 3:5]) / 2
    h = rows[:, 4] - rows[:, 2]
    near = defaultdict(set)
    for f, ix in group(rows, 0).items():
        dist = np.linalg.norm(xy[ix, None] - xy[ix], axis=2) / np.maximum(h[ix, None], h[ix])
        for a, b in zip(*np.where(np.triu(dist < 0.9, 1))):
            i, j = sorted([int(rows[ix[a], 6]), int(rows[ix[b], 6])])
            near[i, j].add(f)
            near[j, i].add(f)

    def summary(k, at, sign):
        ix = tracks[k]
        d = sign * (t[ix] - at)
        ids = ix[(d >= 0) & (d <= 32)][::sign]
        if len(ids) < 12 or abs(t[ids[0]] - at) > 8:
            return None
        fit = ids[:12]
        times = t[fit]
        if abs(times[-1] - times[0]) > 19:
            return None
        # Least-squares velocity fitted separately before and after the gap.
        u = times - times.mean()
        vel = u @ xy[fit] / (u @ u)
        center = xy[fit].mean(0) + (at - times.mean()) * vel
        emb = [features[p] for p in ids if p in features and abs(t[p] - at) >= 4]
        if len(emb) < 2:
            return None
        z = np.mean(emb, axis=0)
        kit = np.median(colors[ids[3:], 1:7], axis=0)
        return center, vel, z / max(np.linalg.norm(z), 1e-8), kit

    def cost(a, b, dt, scale):
        p, v, z, c = a
        q, w, y, d = b
        spatial = np.linalg.norm(q - p - (v + w) * dt / 2) / scale
        turn = np.linalg.norm(w - v) * 6 / scale
        return np.array([spatial + turn, 1 - z @ y, np.sqrt(np.mean((c - d) ** 2)) / 100])

    proposals = []
    for (i, j), hits in near.items():
        ix = tracks[i]
        other = tracks[j]
        for n in np.flatnonzero((np.diff(t[ix]) >= 2) & (np.diff(t[ix]) <= 26)):
            a, b = ix[n : n + 2]
            lo, hi = t[a], t[b]
            if not any(f in hits for f in range(lo - 6, lo + 1)) or not any(
                f in hits for f in range(hi, hi + 7)
            ):
                continue
            if min(rows[a, 5], rows[b, 5]) < 0.4:
                continue
            ends = [summary(k, at, s) for at, s in [(lo, -1), (hi, 1)] for k in (i, j)]
            if any(e is None for e in ends):
                continue
            l, r, u, v = ends
            scale = (h[a] + h[b]) / 2
            stay = cost(l, u, hi - lo, scale) + cost(r, v, hi - lo, scale)
            change = cost(l, v, hi - lo, scale) + cost(r, u, hi - lo, scale)
            gain = stay - change
            if gain[0] < -0.35 or gain[1] < -0.2:
                continue
            if gain[0] < 0.15 and gain[1] < 0.08 and gain[2] < 0.3:
                continue
            # Find the point where the continuing track changes ownership.
            cuts = []
            p0, p1 = np.searchsorted(t[other], [lo + 1, hi + 1])
            for s in range(p0, p1 + 1):
                if s < 4 or s + 4 > len(other):
                    continue
                c, d = other[s - 1], other[s]
                if t[c] >= hi or t[d] <= lo or min(rows[c, 5], rows[d, 5]) < 0.4:
                    continue

                def boundary(x, y, vx, vy, scale=scale):
                    dt = t[y] - t[x]
                    delta = xy[y] - xy[x] - (vx + vy) * dt / 2
                    return np.linalg.norm(delta) / scale / (1 + 0.08 * dt) + 0.25 * abs(
                        np.log(h[x] / h[y])
                    )

                swapped = boundary(a, d, l[1], v[1]) + boundary(c, b, r[1], u[1])
                old = boundary(a, b, l[1], u[1]) + boundary(c, d, r[1], v[1])
                value = swapped - 0.6 * old
                for index in other[p0:p1]:
                    proto = r if index < c + 1 else v
                    at = lo if index < c + 1 else hi
                    deviation = xy[index] - proto[0] - (t[index] - at) * proto[1]
                    value += 0.55 * np.linalg.norm(deviation) / scale + 0.002 * np.mean(
                        abs(colors[index, 1:7] - proto[3])
                    )
                cuts.append(
                    (
                        float(value),
                        int(max(lo, t[c])),
                        float(old - swapped),
                        float(min(rows[[a, b, c, d], 5])),
                    )
                )
            if not cuts:
                continue
            cuts.sort()
            val, cut, jump, conf = cuts[0]
            margin = cuts[1][0] - val if len(cuts) > 1 else 1.0
            proposals.append([cut, i, j, *map(float, gain), jump, margin, conf])
    return proposals


def exchange(rows, proposals, kind):
    opts = []
    slots = set(zip(rows[:, 0], rows[:, 6]))
    for cut, i, j, motion, reid, kit, jump, margin, conf in proposals:
        score = motion + 1.6 * reid + 0.55 * kit + jump

        if kind in ("single", "direction", "solo", "duration"):
            # Cut strictly inside an occlusion. Require an unbroken second track.
            solo = all((f, i) not in slots and (f, j) in slots for f in (cut, cut + 1))
            accept = (
                solo
                and motion > 0.25
                and reid > 0.1
                and conf > 0.6
                and margin > 0.10
                and jump > 0.1
            )
            if kind == "direction":
                accept = accept and motion > 0.5
            if kind == "duration":
                # During longer gaps motion extrapolation is less reliable.
                extended = any(
                    all((f, i) not in slots for f in range(start, start + 6))
                    for start in range(cut - 4, cut + 1)
                )
                accept = accept and (motion > 0.5 or (extended and reid > 0.5 and kit > 0.5))
            if kind == "single":
                accept = accept and (cut - 1, i) in slots and (cut + 2, i) in slots
        elif kind == "motion":
            accept = motion > 0.6 and jump > 0.02
        elif kind == "visual":
            accept = reid > 0.28 and kit > 0.05 and jump > -0.05
        elif kind == "both":
            accept = motion > 0.25 and reid > 0.1 and jump > 0 and conf > 0.55
        elif kind == "clear":
            accept = score > 1 and margin > 0.08 and conf > 0.6 and jump > 0.05
        elif kind == "strong":
            accept = score > 1.5 and margin > 0.1 and conf > 0.65 and jump > 0.1
        elif kind == "wide":
            accept = score > 0.6 and jump > -0.1
        else:
            raise ValueError(kind)
        if accept:
            opts.append((score, cut, i, j))
    chosen = []
    for score, cut, i, j in sorted(opts, reverse=True):
        if not any(abs(cut - f) < 42 and {i, j} & {k, l} for f, k, l in chosen):
            chosen.append((cut, i, j))
    result = rows.copy()
    for cut, i, j in sorted(chosen, reverse=True):
        tail = rows[:, 0] > cut
        ids = result[:, 6].copy()
        result[tail & (ids == i), 6] = j
        result[tail & (ids == j), 6] = i
    return result, {"moves": chosen}
