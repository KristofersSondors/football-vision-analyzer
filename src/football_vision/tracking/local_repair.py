"""Offline local ID repair. All proposals use unmodified detections and tracks."""

from collections import defaultdict

import numpy as np

from football_vision.tracking.observed_gap_trial import group


def propose(rows):
    t = rows[:, 0].astype(int)
    if np.any(np.diff(t) < 0) or len(set(zip(t, rows[:, 6]))) != len(t):
        raise ValueError("expected ordered unique track slots")
    tracks = group(rows, 6)
    xy = (rows[:, 1:3] + rows[:, 3:5]) / 2
    h = rows[:, 4] - rows[:, 2]
    if np.any(h <= 0):
        raise ValueError("invalid box")
    positions = {i: n for ix in tracks.values() for n, i in enumerate(ix)}
    proposals = []

    def estimate(ix, n, sign, times):
        ids = np.asarray(ix[max(0, n - 6) : n + 1] if sign < 0 else ix[n : n + 7])
        dt = t[ids] - t[ix[n]]
        keep = (abs(dt) >= 2) & (abs(dt) <= 10)
        if keep.sum() < 2:
            return None
        vel = np.median((xy[ids[keep]] - xy[ix[n]]) / dt[keep, None], axis=0)
        return xy[ix[n]] + (times - t[ix[n]])[:, None] * vel

    for k, ix in tracks.items():
        for n in np.flatnonzero((np.diff(t[ix]) >= 2) & (np.diff(t[ix]) <= 26)):
            a, b = ix[n : n + 2]
            if n < 3 or len(ix) - n < 5:
                continue
            dt = t[b] - t[a]
            scale = (h[a] + h[b]) / 2
            if np.linalg.norm(xy[a] - xy[b]) / scale > 0.22 + 0.11 * dt:
                continue
            lo, hi = np.searchsorted(t, [t[a] + 1, t[b]])
            candidates = np.arange(lo, hi)
            v = (t[candidates] - t[a]) / dt
            line = xy[a] + v[:, None] * (xy[b] - xy[a])
            err = np.linalg.norm(xy[candidates] - line, axis=1) / scale
            pool = defaultdict(list)
            for i, e in zip(candidates, err):
                if e < 0.32 and abs(h[i] / scale - 1) < 0.25:
                    pool[int(rows[i, 6])].append((int(i), float(e)))
            if len(pool) != 1:
                continue
            owner, values = next(iter(pool.items()))
            if len(values) > 5:
                continue
            take = [i for i, _ in values]
            other = tracks[owner]
            start, end = positions[take[0]], positions[take[-1]]
            if end - start + 1 != len(take):
                continue
            cuts = []
            if start:
                cuts.append((other[start - 1], take[0]))
            if end + 1 < len(other):
                cuts.append((other[end + 1], take[-1]))
            peak = max(e for _, e in values)
            supported = t[a] - t[ix[n - 3]] <= 6 and t[ix[n + 4]] - t[b] <= 6
            deflection = [
                np.linalg.norm(xy[j] - xy[i]) / scale - 0.09 * (t[j] - t[i]) for i, j in cuts
            ]
            if dt <= 20 and supported and len(cuts) <= 1 and min(deflection, default=1) >= 0.28:
                proposals.append(("tip", 1 - peak, take, k, [], owner))
                continue
            if not cuts or not supported:
                continue
            times = t[take]
            fwd = estimate(ix, n, -1, times)
            rev = estimate(ix, n + 1, 1, times)
            if fwd is None or rev is None:
                continue
            target = (
                np.mean(
                    np.linalg.norm(
                        xy[take]
                        - ((t[b] - times)[:, None] * fwd + (times - t[a])[:, None] * rev) / dt,
                        axis=1,
                    )
                )
                / scale
            )
            if target > 0.24:
                continue
            source = []
            if start:
                source.append(estimate(other, start - 1, -1, times))
            if end + 1 < len(other):
                source.append(estimate(other, end + 1, 1, times))
            if any(z is None for z in source):
                continue
            if len(cuts) == 2:
                p, q = other[start - 1], other[end + 1]
                if t[q] - t[p] > 24 or np.linalg.norm(xy[p] - xy[q]) / scale > 0.19 + 0.1 * (
                    t[q] - t[p]
                ):
                    continue
                if np.mean(np.linalg.norm(source[0] - source[1], axis=1)) / scale > 0.4:
                    continue
            if any(t[j] - t[i] > 9 for i, j in cuts):
                continue
            cost = min(np.mean(np.linalg.norm(xy[take] - z, axis=1)) / scale for z in source)
            gain = cost - max(target, peak)
            if gain > 0.06:
                proposals.append(("gap", float(gain), take, k, [], owner))

    # When both slots are occupied, require two trajectories to improve together.
    close = defaultdict(list)
    for frame, ix in group(rows, 0).items():
        dist = np.linalg.norm(xy[ix, None] - xy[ix], axis=2) / np.maximum(h[ix, None], h[ix])
        for a, b in zip(*np.where(np.triu(dist < 0.9, 1))):
            i, j = sorted((ix[a], ix[b]), key=lambda r: rows[r, 6])
            close[int(rows[i, 6]), int(rows[j, 6])].append((frame, i, j))
    for (k, l), hits in close.items():
        for n, (frame, i, j) in enumerate(hits):
            u, v = positions[i], positions[j]
            if min(u, v) < 3:
                continue
            left, right = tracks[k], tracks[l]
            a, b = left[u - 1], right[v - 1]
            if min(t[a], t[b]) < frame - 5:
                continue
            scale = (h[a] + h[b]) / 2
            if max(np.linalg.norm(xy[i] - xy[a]), np.linalg.norm(xy[j] - xy[b])) < 0.18 * scale:
                continue
            for length in range(1, 6):
                if n + length > len(hits) or hits[n + length - 1][0] != frame + length - 1:
                    break
                if u + length + 2 >= len(left) or v + length + 2 >= len(right):
                    break
                c, d = left[u + length], right[v + length]
                if max(t[c], t[d]) > frame + length + 4:
                    continue
                x, y = left[u : u + length], right[v : v + length]
                times = t[x]
                gains = []
                for p, q, own, alt in [(a, c, x, y), (b, d, y, x)]:
                    fit = xy[p] + (times - t[p])[:, None] * (xy[q] - xy[p]) / (t[q] - t[p])
                    old = np.linalg.norm(fit - xy[own], axis=1) / scale
                    new = np.linalg.norm(fit - xy[alt], axis=1) / scale
                    gains.append(float(np.mean(old - new)) if new.max() < 0.24 else -1.0)
                if min(gains) > 0.06:
                    proposals.append(("swap", min(gains), x, l, y, k))
    return proposals


def apply_repairs(rows, proposals, margin=0.2, kinds=("tip", "gap", "swap")):
    out = rows.copy()
    changes = []
    locked = set()
    for kind, gain, x, k, y, l in sorted(proposals, key=lambda p: -p[1]):
        if kind not in kinds or gain < margin:
            continue
        lo, hi = int(rows[x[0], 0]), int(rows[x[-1], 0])
        slots = {(tid, f) for tid in (k, l) for f in range(lo - 13, hi + 14)}
        if slots & locked:
            continue
        locked.update(slots)
        out[x, 6] = k
        if y:
            out[y, 6] = l
        changes.append([kind, round(gain, 4), int(k), int(l), lo, hi])
    if len(set(zip(out[:, 0], out[:, 6]))) != len(out):
        raise ValueError("duplicate ID")
    return out, {"moves": changes}


def kit_proposals(rows, colors):
    """Compare a short run with both surrounding kit profiles across a gap."""
    t = rows[:, 0].astype(int)
    tracks = group(rows, 6)
    xy = (rows[:, 1:3] + rows[:, 3:5]) / 2
    h = rows[:, 4] - rows[:, 2]
    pos = {i: n for ix in tracks.values() for n, i in enumerate(ix)}
    appearance = colors[:, 1:7]

    def distance(x, y):
        return np.linalg.norm(x - y, axis=-1) / np.sqrt(6)

    def template(ix, at):
        sel = [i for i in ix if abs(t[i] - at) <= 32 and rows[i, 5] > 0.45 and colors[i, 0] > 0.25]
        if len(sel) < 4:
            return None
        return np.median(appearance[sel], axis=0)

    result = []
    for k, ix in tracks.items():
        for n in np.flatnonzero((np.diff(t[ix]) >= 2) & (np.diff(t[ix]) <= 30)):
            a, b = ix[n : n + 2]
            dt = t[b] - t[a]
            scale = (h[a] + h[b]) / 2
            if np.linalg.norm(xy[b] - xy[a]) / scale > 0.3 + 0.115 * dt:
                continue
            lo, hi = np.searchsorted(t, [t[a] + 1, t[b]])
            sel = np.arange(lo, hi)
            forecast = xy[a] + (t[sel] - t[a])[:, None] * (xy[b] - xy[a]) / dt
            error = np.linalg.norm(xy[sel] - forecast, axis=1) / scale
            pool = sel[(error < 0.36) & (abs(h[sel] / scale - 1) < 0.25)]
            if not len(pool):
                continue
            left = template(ix[max(0, n - 14) : n + 1], t[a])
            right = template(ix[n + 1 : n + 16], t[b])
            if left is None or right is None or distance(left, right) > 30:
                continue
            target = (left + right) / 2
            candidates = []
            for donor in np.unique(rows[pool, 6]):
                other = tracks[donor]
                ids = pool[rows[pool, 6] == donor]
                runs = np.split(ids, np.flatnonzero(np.diff([pos[i] for i in ids]) > 1) + 1)
                for run in runs:
                    if len(run) > 6 or np.mean(colors[run, 0]) < 0.25:
                        continue
                    p, q = pos[run[0]], pos[run[-1]]
                    before = template(other[max(0, p - 16) : p], t[run[0]])
                    after = template(other[q + 1 : q + 17], t[run[-1]])
                    if p and before is None or q + 1 < len(other) and after is None:
                        continue
                    sources = [v for v in (before, after) if v is not None]
                    if not sources:
                        continue
                    if len(sources) == 2:
                        if distance(before, after) > 32:
                            continue
                        u, v = other[p - 1], other[q + 1]
                        if t[v] - t[u] > 30 or np.linalg.norm(
                            xy[v] - xy[u]
                        ) / scale > 0.25 + 0.12 * (t[v] - t[u]):
                            continue
                    z = appearance[run]
                    good = distance(z, target)
                    bad = np.minimum.reduce([distance(z, s) for s in sources])
                    if np.mean(good) > 32 or np.min(bad - good) < 5:
                        continue
                    gain = float(np.mean(bad - good) - 40 * np.mean(error[run - lo]))
                    if gain >= 10:
                        candidates.append(("kit", gain / 100, run.tolist(), int(k), [], int(donor)))
            if len(candidates) == 1:
                result.extend(candidates)
    return result


def occlusion_proposals(rows):
    """Compare two predicted paths through a crowd, allowing unrelated nearby players."""
    tracks = group(rows, 6)
    t = rows[:, 0].astype(int)
    xy = (rows[:, 1:3] + rows[:, 3:5]) / 2
    h = rows[:, 4] - rows[:, 2]
    pos = {r: i for ix in tracks.values() for i, r in enumerate(ix)}
    moves = []

    def interpolate(a, b, sel):
        return xy[a] + (t[sel] - t[a])[:, None] * (xy[b] - xy[a]) / (t[b] - t[a])

    for k, ix in tracks.items():
        for n in np.flatnonzero((np.diff(t[ix]) >= 2) & (np.diff(t[ix]) <= 24)):
            if n < 4 or n + 5 >= len(ix):
                continue
            a, b = ix[n : n + 2]
            scale = (h[a] + h[b]) / 2
            if min(rows[a, 5], rows[b, 5]) < 0.45:
                continue
            if np.linalg.norm(xy[a] - xy[b]) / scale > 0.16 + 0.115 * (t[b] - t[a]):
                continue
            span = np.arange(*np.searchsorted(t, [t[a] + 1, t[b]]))
            err = np.linalg.norm(interpolate(a, b, span) - xy[span], axis=1) / scale
            near = span[(err < 0.24) & (np.abs(h[span] / scale - 1) < 0.23)]
            if not len(near):
                continue
            opts = []
            for donor in np.unique(rows[near, 6]):
                other = tracks[donor]
                ids = near[rows[near, 6] == donor]
                for seg in np.split(ids, np.flatnonzero(np.diff([pos[i] for i in ids]) > 1) + 1):
                    p, q = pos[seg[0]], pos[seg[-1]]
                    if p < 4 or q + 4 >= len(other) or len(seg) > 5:
                        continue
                    l, r = other[p - 1], other[q + 1]
                    if t[r] - t[l] > 18 or np.linalg.norm(xy[l] - xy[r]) / scale > 0.15 + 0.105 * (
                        t[r] - t[l]
                    ):
                        continue
                    if min(rows[l, 5], rows[r, 5]) < 0.45:
                        continue
                    # Anchor stability: reject when either track jumps into the encounter.
                    anchors = [(ix[n - 3], a), (b, ix[n + 4]), (other[p - 4], l), (r, other[q + 4])]
                    if any(
                        t[v] - t[u] > 9
                        or np.linalg.norm(xy[u] - xy[v]) / scale > 0.15 + 0.12 * (t[v] - t[u])
                        for u, v in anchors
                    ):
                        continue
                    current = np.linalg.norm(interpolate(l, r, seg) - xy[seg], axis=1) / scale
                    alternative = np.linalg.norm(interpolate(a, b, seg) - xy[seg], axis=1) / scale
                    advantage = current - alternative
                    if advantage.min() < 0.05:
                        continue
                    opts.append(
                        ("crowd", float(advantage.mean()), seg.tolist(), int(k), [], int(donor))
                    )
            opts.sort(key=lambda z: -z[1])
            if opts and (len(opts) == 1 or opts[0][1] - opts[1][1] > 0.12):
                moves.append(opts[0])
    return moves
