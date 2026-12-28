"""Diagnostic bounds only. Oracle runs explicitly use development annotations."""

import numpy as np
from audit_switches_v14 import OUT

from football_vision.tracking.football_reid import profile
from football_vision.tracking.global_paths import solve
from football_vision.tracking.observed_gap_trial import group


def stitch(rows, edges):
    g = list(group(rows, 6).values())
    parent = solve(len(g), edges)
    result = rows.copy()
    for i, ix in enumerate(g):
        while i in parent:
            i = parent[i]
        result[ix, 6] = rows[g[i][0], 6]
    return result, {"links": len(parent)}


def blind(rows, features):
    tracks = list(group(rows, 6).values())
    xy = (rows[:, 1:3] + rows[:, 3:5]) / 2
    h = rows[:, 4] - rows[:, 2]

    def side(ix):
        ids = np.array(ix[:14])
        dt = rows[ids, 0] - rows[ids[0], 0]
        keep = (abs(dt) >= 3) & (abs(dt) <= 18)
        if keep.sum() < 3:
            return None
        z = profile(ix, rows, features)
        if z is None or z[1] < 3:
            return None
        return np.median((xy[ids[keep]] - xy[ids[0]]) / dt[keep, None], axis=0), z[0]

    starts = [side(ix) for ix in tracks]
    ends = [side(ix[::-1]) for ix in tracks]
    candidates = []
    for i, left in enumerate(ends):
        if left is None:
            continue
        a = tracks[i][-1]
        for j, right in enumerate(starts):
            if right is None:
                continue
            b = tracks[j][0]
            dt = rows[b, 0] - rows[a, 0]
            if not 1 <= dt <= 125:
                continue
            scale = (h[a] + h[b]) / 2
            dist = np.linalg.norm(xy[b] - xy[a]) / scale
            if dist > 0.6 + 0.14 * dt:
                continue
            miss = np.linalg.norm(xy[b] - xy[a] - (left[0] + right[0]) * dt / 2) / scale
            cost = (
                1
                - left[1] @ right[1]
                + 0.23 * miss / (0.35 + 0.055 * dt)
                + 0.5 * abs(np.log(h[b] / h[a]))
                + 0.001 * dt
            )
            candidates.append((i, j, float(cost)))

    def accept(th):
        return stitch(
            rows,
            [
                (i, j, th - c)
                for i, j, c in candidates
                if c < th
                and all(
                    r > c + 0.12
                    for u, v, r in candidates
                    if (i == u or j == v) and (i, j) != (u, v)
                )
            ],
        )

    return {f"blind_{t}": accept(t) for t in (0.35, 0.5, 0.65)}


def oracle(m, rows, majority):
    d = np.genfromtxt(OUT / "events.csv", delimiter=",", names=True, dtype=None, encoding="utf8")
    g = group(rows, 6)
    idx = {k: i for i, k in enumerate(g)}
    supported = []
    clean = []
    all_links = []
    for e in d[d["clip"] == int(m)]:
        if e["structure"] != "disjoint":
            continue
        a, b = e["old"], e["new"]
        link = (idx[a], idx[b], 1.0)
        all_links.append(link)
        if majority(g[a][-1], True) == majority(g[b][0], False) == e["player"]:
            supported.append(link)
            if e["pure"]:
                clean.append(link)
    return {
        name: stitch(rows, x)
        for name, x in [
            ("oracle_pure", clean),
            ("oracle_supported", supported),
            ("oracle_disjoint", all_links),
        ]
    }


def detours(rows, labels=None, endpoint=False):
    """Move a short stretch only into vacant slots between two sightings."""
    xy = (rows[:, 1:3] + rows[:, 3:5]) / 2
    height = rows[:, 4] - rows[:, 2]
    frames = rows[:, 0].astype(int)
    tracks = group(rows, 6)
    proposals = []
    if labels is not None:
        ids, idx = labels
        for j in range(ids.shape[1]):
            times = np.flatnonzero(ids[:, j] >= 0)
            runs = np.split(times, np.flatnonzero(np.diff(ids[times, j])) + 1)
            for left, mid, right in zip(runs, runs[1:], runs[2:]):
                k = ids[left[-1], j]
                if k != ids[right[0], j] or len(mid) > 5 or set(mid) & set(frames[tracks[k]]):
                    continue
                proposals.append((0, k, idx[mid, j].tolist()))
    else:
        for k, ix in tracks.items():
            for n in np.flatnonzero((np.diff(frames[ix]) >= 2) & (np.diff(frames[ix]) <= 20)):
                a, b = ix[n : n + 2]
                if n < 3 or len(ix) - n < 5:
                    continue
                if frames[a] - frames[ix[n - 3]] > 6 or frames[ix[n + 4]] - frames[b] > 6:
                    continue
                h = (height[a] + height[b]) / 2
                dt = frames[b] - frames[a]
                if np.linalg.norm(xy[a] - xy[b]) / h > 0.22 + 0.11 * dt:
                    continue
                lo, hi = np.searchsorted(frames, [frames[a] + 1, frames[b]])
                pool = {}
                for i in range(lo, hi):
                    v = (frames[i] - frames[a]) / dt
                    error = np.linalg.norm(xy[i] - xy[a] - v * (xy[b] - xy[a])) / h
                    if error < 0.32 and abs(height[i] / h - 1) < 0.25:
                        pool.setdefault(int(rows[i, 6]), []).append((i, error))
                if len(pool) != 1:
                    continue
                owner, values = next(iter(pool.items()))
                if len(values) > 5:
                    continue
                take = [i for i, _ in values]
                other = tracks[owner]
                start = other.index(take[0])
                end = other.index(take[-1])
                if endpoint and start and end + 1 < len(other):
                    continue
                if end - start + 1 != len(take):
                    continue
                edges = []
                if start:
                    edges.append((other[start - 1], take[0]))
                if end + 1 < len(other):
                    edges.append((take[-1], other[end + 1]))
                if any(
                    np.linalg.norm(xy[j] - xy[i]) / h < 0.28 + 0.09 * (frames[j] - frames[i])
                    for i, j in edges
                ):
                    continue
                proposals.append((max(v for _, v in values), k, take))
    out = rows.copy()
    occupied = set()
    used = set()
    count = 0
    for _, k, take in sorted(proposals):
        slots = {(k, frames[i]) for i in take}
        if occupied & slots or used.intersection(take):
            continue
        used.update(take)
        occupied.update(slots)
        out[take, 6] = k
        count += 1
    return out, {"detours": count}
