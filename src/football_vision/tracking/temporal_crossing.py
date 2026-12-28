"""Resolve a close encounter with one permutation of outgoing trajectories."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment

from football_vision.tracking.group_paths import rewire
from football_vision.tracking.observed_gap_trial import group
from football_vision.tracking.pan_repair import transport


def encounters(x):
    xy = (x[:, 1:3] + x[:, 3:5]) / 2
    h = x[:, 4] - x[:, 2]
    contact = defaultdict(list)
    for f, ix in group(x, 0).items():
        dist = np.linalg.norm(xy[ix, None] - xy[ix], axis=2) / np.maximum(h[ix, None], h[ix])
        for a, b in zip(*np.where(np.triu(dist < 0.72, 1))):
            pair = tuple(sorted((int(x[ix[a], 6]), int(x[ix[b], 6]))))
            contact[pair].append((int(f), float(dist[a, b])))
    # Include everyone interacting locally in the same assignment.
    seen = set()
    for pair, events in contact.items():
        for block in np.split(
            np.arange(len(events)), np.flatnonzero(np.diff([t for t, _ in events]) > 7) + 1
        ):
            t, dist = min((events[i] for i in block), key=lambda p: p[1])
            if dist > 0.58:
                continue
            players = set(pair)
            for other, seq in contact.items():
                if players.intersection(other) and any(abs(f - t) <= 5 for f, _ in seq):
                    players.update(other)
            key = t, tuple(sorted(players))
            if key not in seen:
                seen.add(key)
                yield key


def proposals(x, cam, z):
    tracks = {k: np.asarray(v) for k, v in group(x, 6).items()}
    t = x[:, 0].astype(int)
    xy = (x[:, 1:3] + x[:, 3:5]) / 2
    h = x[:, 4] - x[:, 2]
    q = x[:, 5] * np.clip((x[:, 3] - x[:, 1]) / h / 0.36, 0.25, 1)

    def template(ix):
        a = q[ix] @ z[ix]
        return a / max(np.linalg.norm(a), 1e-8)

    @lru_cache(None)
    def motion(i, j):
        dt = int(t[j] - t[i])
        if not 1 <= dt <= 14:
            return 10.0
        A = transport(cam, t[i], t[j])
        if A is None:
            return 10.0
        height = h[i] * np.linalg.norm(A[0, :2])
        delta = A[:2] @ np.r_[xy[i], 1] - xy[j]
        return float(
            (np.linalg.norm(delta) / max(height, h[j]) + 0.18 * abs(np.log(height / h[j])))
            / np.sqrt(dt)
        )

    for center, players in encounters(x):
        seq = []
        profiles = []
        for k in players:
            ix = tracks[k]
            r = t[ix] - center
            windows = [
                ix[(r * s >= a) & (r * s <= b)] for s in (-1, 1) for a, b in ((9, 30), (31, 75))
            ]
            if min(map(len, windows)) < 8:
                continue
            seq.append(ix)
            profiles.append([template(ids) for ids in windows])
        if len(seq) < 2:
            continue
        left, early, right, late = np.array(profiles).transpose(1, 0, 2)
        near = left @ right.T
        far = early @ late.T
        sim = 0.55 * near + 0.45 * far
        _, perm = linear_sum_assignment(-sim)
        moved = np.flatnonzero(perm != np.arange(len(seq)))
        if not len(moved):
            continue
        target = perm[moved]
        gain = min(float(np.min(m[moved, target] - m[moved, moved])) for m in (near, far))
        floor = float(min(sim[moved, target]))
        if gain < 0.04 or floor < 0.57:
            continue
        ids = [int(x[seq[k][0], 6]) for k in moved]
        candidates = []
        for cut in range(center - 9, center + 10):
            pairs = []
            for k in moved:
                ix = seq[k]
                pos = np.searchsorted(t[ix], cut)
                if pos == 0 or pos == len(ix):
                    break
                pairs.append((int(ix[pos - 1]), int(ix[pos])))
            if len(pairs) != len(moved):
                continue
            ends, starts = zip(*pairs)
            mapping = dict(zip(moved, starts))
            links = [(i, mapping[j]) for i, j in zip(ends, target)]
            costs = [motion(i, j) for i, j in links]
            if max(costs) > 0.65:
                continue
            # Compare the motion break and the local identity evidence around this cut.
            delta = sum(costs) - sum(motion(i, j) for i, j in pairs)
            visual = 0.0
            for k, j in zip(moved, target):
                ix = seq[j]
                local = ix[(t[ix] >= center - 10) & (t[ix] <= center + 10)]
                visual += float(
                    np.sum((z[local] @ (left[k] - left[j])) * np.where(t[local] >= cut, 1.0, -1.0))
                )
            score = delta - 0.15 * visual
            candidates.append(
                {
                    "cut": cut,
                    "links": links,
                    "cost": max(costs),
                    "delta": delta,
                    "score": score,
                    "confidence": float(min(x[i, 5] for i in ends + starts)),
                }
            )
        if candidates:
            yield {
                "center": center,
                "group": len(seq),
                "ids": ids,
                "gain": gain,
                "floor": floor,
                "choices": candidates,
            }


def resolve(x, jobs, mode):
    used = []
    links = {}
    log = []
    for job in sorted(jobs, key=lambda r: -r["gain"]):
        if job["gain"] < (0.30 if mode == "strict" else 0.14) or job["floor"] < 0.68:
            continue
        if any(
            abs(job["center"] - t) < 55 and set(job["ids"]).intersection(ids) for t, ids in used
        ):
            continue
        best = min(
            job["choices"],
            key=lambda r: r["delta"] if mode in ("motion", "guarded", "agreement") else r["score"],
        )
        if best["cost"] > 0.48 or best["confidence"] < 0.4:
            continue
        # Only strong appearance separation may offset a small increase in motion error.
        if (
            mode == "guarded"
            and best["delta"] > 0
            and (job["gain"] < 0.5 or best["delta"] > 0.05 * len(job["ids"]))
        ):
            continue
        if mode == "agreement" and best["delta"] >= 0:
            continue
        used.append((job["center"], job["ids"]))
        links.update(best["links"])
        log.append({**{k: v for k, v in job.items() if k != "choices"}, **best})
    return rewire(x, links)[0], log
