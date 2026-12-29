"""Offline two-player crossing repair and short fragment reconnection (v56)."""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from football_vision.tracking.detector_first import group, pairing


def proposals(x, c, z, anchors):
    t = x[:, 0].astype(int)
    xy, h = stabilized(x, c)
    tr = {int(k): np.asarray(v) for k, v in group(x, 6).items()}
    encounters = defaultdict(list)
    for f, ix in group(x, 0).items():
        a = xy[ix]
        s = h[ix]
        d = np.linalg.norm(a[:, None] - a, axis=2) / np.maximum(s[:, None], s)
        for i, j in zip(*np.where(np.triu(d < 0.85, 1))):
            pair = tuple(sorted([int(x[ix[i], 6]), int(x[ix[j], 6])]))
            encounters[pair].append((int(f), d[i, j]))

    @lru_cache(None)
    def end(k, cut, left):
        v = tr[k]
        pos = np.searchsorted(t[v], cut)
        a = v[:pos][::-1] if left else v[pos:]
        a = a[:24]
        a = a[np.abs(t[a] - cut) <= 28]
        if len(a) < 5 or abs(t[a[0]] - cut) > 12:
            return
        i = a[0]
        u = a[:10]
        dt = t[u] - cut + 0.5
        A = np.c_[np.ones(len(u)), dt]
        center, v = np.linalg.lstsq(A, xy[u], rcond=None)[0]
        noise = np.linalg.norm(A @ np.vstack([center, v]) - xy[u], axis=1).mean() / h[i]
        far = a[3:]
        vec = np.average(z[far], axis=0, weights=x[far, 5])
        votes = Counter(anchors[far])
        votes.pop(-1, None)
        anchor, cnt = votes.most_common(1)[0] if votes else (-1, 0)
        return (
            i,
            center,
            v,
            np.median(h[a]),
            vec / max(1e-8, np.linalg.norm(vec)),
            int(anchor) if cnt >= 4 else -1,
            noise,
        )

    def cost(a, b):
        i, p, v, H, e, u, n = a
        j, r, w, S, g, l, m = b
        height = (H + S) / 2
        span = t[j] - t[i]
        dist = np.linalg.norm(xy[j] - xy[i] - (v + w) * 0.5 * span) / height
        motion = (np.linalg.norm(r - p) + 4 * np.linalg.norm(v - w)) / height
        return np.array(
            [
                dist,
                motion,
                1 - e @ g,
                (1 if u != l else -1) if min(u, l) >= 0 else 0,
                abs(np.log(H / S)),
                n + m,
            ]
        )

    for (i, j), events in encounters.items():
        for block in np.split(
            np.array(events), np.where(np.diff([r[0] for r in events]) > 9)[0] + 1
        ):
            center, sep = block[block[:, 1].argmin()]
            if sep > 0.60:
                continue
            for cut in range(int(center) - 9, int(center) + 11):
                a, b = end(i, cut, True), end(j, cut, True)
                r, s = end(i, cut, False), end(j, cut, False)
                if any(v is None for v in (a, b, r, s)):
                    continue
                if max(t[s[0]] - t[a[0]], t[r[0]] - t[b[0]]) > 13:
                    continue
                direct = cost(a, r) + cost(b, s)
                swapped = cost(a, s) + cost(b, r)
                if swapped[0] > 0.95 or swapped[1] > 2.0:
                    continue
                yield [i, j, center, cut, sep, *direct, *swapped]


def stabilized(x, c):
    mats = []
    A = np.eye(3)
    for r in c:
        if r["transform"] is not None:
            H = np.eye(3)
            H[:2] = r["transform"]
            H[:2, 2] *= 2
            A = A @ np.linalg.inv(H)
        mats.append(A.copy())
    B = np.array(mats)[x[:, 0].astype(int)]
    h = (x[:, 4] - x[:, 2]) * np.linalg.norm(B[:, :2, 0], axis=1)
    xy = np.c_[(x[:, 1:3] + x[:, 3:5]) / 2, np.ones(len(x))]
    return np.einsum("ijk,ik->ij", B, xy)[:, :2], h


def sequence(x, old, c, z, anchors, jobs):
    times = x[:, 0].astype(int)
    tracks = {int(k): np.asarray(v) for k, v in group(x, 6).items()}
    xy, h = stabilized(x, c)
    groups = defaultdict(list)
    for row in jobs:
        groups[tuple(map(int, row[:3]))].append(row)
    result = []
    for (i, j, mid), rows in groups.items():
        t, u = tracks[i], tracks[j]

        def wing(index, left, mid=mid):
            diff = (times[index] - mid) * (-1 if left else 1)
            ids = index[(diff >= 5) & (diff <= 28)]
            if len(ids) < 4:
                return
            vec = z[ids].mean(0)
            vec /= np.linalg.norm(vec) + 1e-8
            vote = Counter(anchors[ids])
            vote.pop(-1, None)
            owner, count = vote.most_common(1)[0] if vote else (-1, 0)
            a = ids[-12:] if left else ids[:12]
            line = np.linalg.lstsq(np.c_[np.ones(len(a)), times[a] - mid], xy[a], rcond=None)[0]
            return vec, owner if count >= 3 else -1, line

        wings = [wing(q, l) for l in [True, False] for q in [t, u]]
        if any(v is None for v in wings):
            continue
        L, R, S, T = wings
        appearance = (L[0] - R[0]) @ (T[0] - S[0])

        def agrees(l, r):
            return int(l[1] == r[1] and l[1] >= 0)

        votes = agrees(L, T) + agrees(R, S) - agrees(L, S) - agrees(R, T)
        scale = np.mean([np.median(h[t]), np.median(h[u])])

        def loss(a, b, scale=scale):
            return (
                np.linalg.norm(a[2][0] - b[2][0]) + 4 * np.linalg.norm(a[2][1] - b[2][1])
            ) / scale

        gain = loss(L, S) + loss(R, T) - loss(L, T) - loss(R, S)
        # Compare both identity paths through the encounter.
        terms = []
        for track, pre, post, sgn in [(t, L, S, 1), (u, R, T, -1)]:
            v = track[abs(times[track] - mid) <= 10]
            dt = times[v] - mid
            kit = z[v] @ (L[0] + T[0] - R[0] - S[0]) * sgn
            ref = (
                sgn
                * (
                    (anchors[v] == L[1]).astype(int)
                    + (anchors[v] == T[1])
                    - (anchors[v] == R[1])
                    - (anchors[v] == S[1])
                )
                * (anchors[v] >= 0)
            )

            def pred(a, b, dt=dt):
                w = np.clip((dt + 6) / 12, 0, 1)[:, None]
                return (1 - w) * (a[2][0] + dt[:, None] * a[2][1]) + w * (
                    b[2][0] + dt[:, None] * b[2][1]
                )

            motion = (
                (
                    np.linalg.norm(xy[v] - pred(R, S), axis=1)
                    - np.linalg.norm(xy[v] - pred(L, T), axis=1)
                )
                * sgn
                / scale
            )
            terms.append((times[v], np.c_[kit, ref, motion]))
        table = []
        for row in rows:
            cut = int(row[3])
            costs = sum(
                (value[time >= cut].sum(0) - value[time < cut].sum(0)) for time, value in terms
            )
            table.append([cut, *costs, row[11], row[12], abs(cut - mid - 0.5)])
        result.append(
            {
                "i": i,
                "j": j,
                "mid": mid,
                "appearance": float(appearance),
                "votes": int(votes),
                "gain": float(gain),
                "sep": float(rows[0][4]),
                "table": np.array(table).tolist(),
            }
        )
    return result


def candidates(x, old):
    pairs, rev, hits, _crowd = pairing(x, old)
    track = group(x, 6)
    jobs = []
    edge = {}
    for i, idx in track.items():
        t = np.array(idx)
        if len(t) < 5:
            continue
        for start in [True, False]:
            a = t[:14] if start else t[::-1][:14]
            a = a[abs(x[a, 0] - x[a[0], 0]) <= 20]
            aligned = pairs[a][(pairs[a] >= 0) & (hits[a] > 0.58)]
            if len(aligned) < 4:
                continue
            k, n = Counter(old[aligned, 6]).most_common(1)[0]
            if n < 0.8 * len(aligned):
                continue
            edge[int(i), start] = (
                k,
                n,
                abs(old[aligned[old[aligned, 6] == k], 0] - x[a[0], 0]).min(),
                x[a[0], 0],
            )
    for (i, s), (k, n, l, t) in edge.items():
        if s:
            continue
        for (j, b), (q, m, r, u) in edge.items():
            if not b or k != q or not 1 <= u - t <= 50:
                continue
            middle = np.where((old[:, 0] > t) & (old[:, 0] < u) & (old[:, 6] == k))[0]
            if len(middle) and (rev[middle] >= 0).sum() > 2:
                continue
            jobs.append([i, j, int(u - t), n, m, int(l), int(r), len(middle)])
    return jobs


def repair(x, events, links, mode):
    y = x.copy()
    actions = []
    for r in sorted(events, key=lambda e: -e["reid"]):
        if r["reid"] < 0.8 or r["learned"] < 0.45:
            continue
        if mode == "safe" and r["votes"] < 1:
            continue
        i, j = r["i"], r["j"]
        if any(abs(f - r["mid"]) < 20 and {a, b} & {i, j} for f, a, b in actions):
            continue
        tab = np.array(r["table"])
        cut = int(tab[np.argmin(tab[:, 1] + np.array(r["reidcost"])), 0])
        tr = [x[x[:, 6] == k] for k in (i, j)]
        q = [{int(row[0]): row[5] for row in a} for a in tr]

        def quality(t, q=q):
            return min(v.get(t, 0) for v in q)

        # When one observation disappears, prefer the return of both reliable tracks.
        if not quality(cut):
            future = [t for t in range(cut + 1, cut + 7) if quality(t) > 0.55]
            if not future:
                continue
            if future[0] - cut >= 4 and r["votes"] == 2:
                cut = future[0] - 1
            else:
                continue
        elif not quality(cut - 1):
            if max(v.get(cut - 1, 0) for v in q) < 0.5 or quality(cut + 1) < 0.45:
                continue
        elif r["votes"] < 1:
            continue
        elif r["sep"] < 0.08:
            future = [t for t in range(cut, cut + 6) if quality(t) > 0.65 and quality(t + 1) > 0.55]
            if not future:
                continue
            cut = future[0]
        elif r["appearance"] < 0.07:
            continue
        actions.append((cut, i, j))
    for f, i, j in sorted(actions, reverse=True):
        a, b = y[:, 6] == i, y[:, 6] == j
        y[a & (x[:, 0] >= f), 6] = j
        y[b & (x[:, 0] >= f), 6] = i
    cross = y.copy()
    blocked = {k for _, i, j in actions for k in [i, j]}
    joins = []
    for i, j, dt, l, r, a, b, m in sorted(links, key=lambda q: q[2]):
        if {i, j} & blocked or dt > 30 or max(a, b) > 1 or min(l, r) < 5:
            continue
        if dt > 5 and m < 0.6 * (dt - 1):
            continue
        y[y[:, 6] == j, 6] = i
        joins.append((i, j))
        blocked.update([i, j])
    return y, cross, actions, joins


def refine(tracks, reference, camera, visual, reid, projected):
    """Return repaired tracks, pre-join tracks, crossing cuts and fragment joins.

    All embeddings are row-aligned with tracks. The reference is the previous
    tracker's output. This function never consumes annotations.
    """
    x = tracks
    if any(v.ndim != 2 or len(v) != len(x) for v in (visual, reid, projected)):
        raise ValueError("Appearance arrays must align with the new tracks")
    if len(set(zip(x[:, 0], x[:, 6]))) != len(x):
        raise ValueError("Duplicate track ID within a frame")
    if not len(x) or not len(reference):
        return x.copy(), x.copy(), [], []
    pairs, _, hits, _ = pairing(x, reference)
    anchors = np.where((pairs >= 0) & (hits > 0.60), reference[pairs, 6], -1)
    jobs = np.asarray(list(proposals(x, camera, visual, anchors))).reshape(-1, 17)
    events = sequence(x, reference, camera, visual, anchors, jobs)
    for name, v in [("reid", reid), ("learned", projected)]:
        for r, q in zip(events, sequence(x, reference, camera, v, anchors, jobs), strict=True):
            r[name] = q["appearance"]
            r[name + "cost"] = np.array(q["table"])[:, 1].tolist()
    events = [r for r in events if r["votes"] > 0 or r["appearance"] >= 0.03]
    return repair(x, events, candidates(x, reference), "all")
