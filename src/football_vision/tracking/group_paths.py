"""Offline group assignments and global forward-only path cover on fixed observations."""

import itertools
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment

from football_vision.tracking.global_paths import solve
from football_vision.tracking.observed_gap_trial import group


def rewire(rows, links):
    """Replace successor slots and propagate each head ID forward."""
    tracks = group(rows, 6)
    succ = {a: b for ix in tracks.values() for a, b in itertools.pairwise(ix)}
    pred = {b: a for a, b in succ.items()}
    for a, b in links.items():
        if rows[a, 0] >= rows[b, 0]:
            raise ValueError("non-forward edge")
        if b in pred and pred[b] not in links:
            raise ValueError("occupied start")
    if len(set(links.values())) != len(links):
        raise ValueError("duplicate successor")
    if any(succ[a] not in set(links.values()) for a in links if a in succ):
        raise ValueError("broken path")
    succ.update(links)
    targets = set(succ.values())
    out = rows.copy()
    for ix in tracks.values():
        u = ix[0]
        if u in targets:
            continue
        label = rows[u, 6]
        while u in succ:
            u = succ[u]
            out[u, 6] = label
    return out, {"moves": [[int(a), int(b)] for a, b in sorted(links.items())]}


class Graph:
    def __init__(self, rows, colors, features):
        self.rows = rows
        self.t = rows[:, 0].astype(int)
        if np.any(np.diff(self.t) < 0) or len(set(zip(self.t, rows[:, 6]))) != len(rows):
            raise ValueError("invalid input slots")
        self.xy = (rows[:, 1:3] + rows[:, 3:5]) / 2
        self.h = rows[:, 4] - rows[:, 2]
        self.colors = colors
        self.features = features
        self.tracks = group(rows, 6)
        self.pos = {i: n for ix in self.tracks.values() for n, i in enumerate(ix)}
        self.succ = {a: b for ix in self.tracks.values() for a, b in itertools.pairwise(ix)}
        self.prev = {b: a for a, b in self.succ.items()}
        self.profile = lru_cache(None)(self._profile)
        self.cost = lru_cache(None)(self._cost)
        self.groups = self._groups()

    def _profile(self, i, s):
        ix = self.tracks[self.rows[i, 6]]
        p = self.pos[i]
        ids = np.asarray(ix[max(0, p - 36) : p + 1][::-1] if s < 0 else ix[p : p + 37])
        ids = ids[abs(self.t[ids] - self.t[i]) <= 45]
        fit = ids[:10]
        if len(fit) < 6 or abs(self.t[fit[-1]] - self.t[i]) > 16:
            return None
        dt = self.t[fit] - self.t[i]
        u = dt - dt.mean()
        v = u @ self.xy[fit] / (u @ u)
        center = self.xy[fit].mean(0) - v * dt.mean()
        stable = ids[2:]
        emb = [self.features[z] for z in stable if z in self.features]
        if len(emb) < 2:
            return None
        z = np.mean(emb, axis=0)
        return (
            center,
            v,
            z / max(np.linalg.norm(z), 1e-8),
            np.median(self.colors[stable, 1:7], axis=0),
            np.median(self.h[fit]),
        )

    def _cost(self, a, b):
        dt = self.t[b] - self.t[a]
        if dt <= 0 or dt > 125:
            return 100.0
        scale = (self.h[a] + self.h[b]) / 2
        if np.linalg.norm(self.xy[a] - self.xy[b]) > scale * (0.65 + 0.14 * dt):
            return 100.0
        l = self.profile(a, -1)
        r = self.profile(b, 1)
        if l is None or r is None:
            return 100.0
        p, v, z, c, h = l
        q, w, y, d, k = r
        shift = (v + w) * dt / 2
        residual = np.linalg.norm(q - p - shift) / scale
        jump = np.linalg.norm(self.xy[b] - self.xy[a] - shift) / scale
        turn = np.linalg.norm(v - w) * 5 / scale
        visual = 1 - z @ y
        kit = np.linalg.norm(c - d) / 245
        return float(
            (0.55 * residual + 0.45 * jump) / (0.6 + 0.055 * dt)
            + turn / (1 + 0.03 * dt)
            + 1.2 * visual
            + 0.55 * kit
            + 0.5 * abs(np.log(h / k))
            + 0.002 * dt
        )

    def _groups(self):
        # Connect every player entering the same neighborhood near a disappearance.
        t = self.t
        groups = set()
        for a, b in self.succ.items():
            dt = t[b] - t[a]
            if not 2 <= dt <= 24:
                continue
            if min(self.rows[a, 5], self.rows[b, 5]) < 0.4:
                continue
            lo, hi = np.searchsorted(t, [t[a] - 2, t[b] + 3])
            ids = np.arange(lo, hi)
            center = self.xy[a] + (t[ids] - t[a])[:, None] * (self.xy[b] - self.xy[a]) / dt
            nearby = ids[np.linalg.norm(self.xy[ids] - center, axis=1) < 1.65 * self.h[a]]
            players = np.unique(self.rows[nearby, 6])
            if len(players) < 2:
                continue
            for cut in range(t[a], t[b]):
                ends = []
                for k in players:
                    ix = self.tracks[k]
                    p = np.searchsorted(ix, np.searchsorted(t, cut + 1))
                    if p < 6 or p > len(ix) - 6:
                        continue
                    i, j = ix[p - 1 : p + 1]
                    if cut - t[i] > 24 or t[j] - cut > 24:
                        continue
                    if self.cost(i, j) < 4:
                        ends.append(i)
                if a in ends and len(ends) >= 2:
                    groups.add(tuple(sorted(ends)))
        return sorted(groups)

    def group_links(self, penalty, confidence):
        options = []
        for ends in self.groups:
            if len(ends) < 3:
                continue
            start = [self.succ[i] for i in ends]
            cost = np.array([[self.cost(i, j) for j in start] for i in ends])
            blocked = np.minimum(self.rows[list(ends), 5, None], self.rows[start, 5]) < confidence
            extra = np.where(np.eye(len(ends), dtype=bool), 0, np.where(blocked, 100.0, penalty))
            _, cols = linear_sum_assignment(cost + extra)
            links = {ends[i]: start[j] for i, j in enumerate(cols) if i != j}
            if links:
                gain = sum(
                    self.cost(a, self.succ[a]) - self.cost(a, b) - penalty for a, b in links.items()
                )
                options.append((gain, links))
        result = {}
        locked = set()
        for _, links in sorted(options, key=lambda pair: -pair[0]):
            if any((self.rows[a, 6], self.t[a]) in locked for a in links):
                continue
            result.update(links)
            for a in links:
                locked.update(
                    (self.rows[a, 6], f) for f in range(self.t[a] - 24, self.t[self.succ[a]] + 25)
                )
        return result

    def global_links(self, penalty, confidence, join_budget):
        # Full-clip bipartite assignment. Preserve all old internal slots, while
        # allowing previously unconnected ends to terminate or join a later path.
        cuts = sorted(
            {
                i
                for g in self.groups
                for i in g
                if min(self.rows[i, 5], self.rows[self.succ[i], 5]) >= confidence
            }
        )
        ends = cuts + [ix[-1] for ix in self.tracks.values() if self.rows[ix[-1], 5] >= confidence]
        starts = [self.succ[i] for i in cuts] + [
            ix[0] for ix in self.tracks.values() if self.rows[ix[0], 5] >= confidence
        ]
        n = len(cuts)
        target = np.array(starts, dtype=int)
        edges = []
        for i, a in enumerate(ends):
            dt = self.t[target] - self.t[a]
            ids = np.flatnonzero((dt > 0) & (dt <= 125))
            dist = np.linalg.norm(self.xy[target[ids]] - self.xy[a], axis=1)
            for j in ids[dist <= (self.h[a] + self.h[target[ids]]) / 2 * (0.65 + 0.14 * dt[ids])]:
                b = starts[j]
                cost = self.cost(a, b)
                if cost >= 4:
                    continue
                # A large fixed bonus keeps all occupied slots matched.
                bonus = 1000 * (int(i < n) + int(j < n))
                change = 0 if i == j and i < n else penalty
                edges.append((i, int(j), bonus + join_budget - cost - change))
        mapping = solve(max(len(ends), len(starts)), edges)
        if not set(range(n)) <= set(mapping) or not set(range(n)) <= set(mapping.values()):
            raise ValueError("occupied slot lost")
        return {ends[i]: starts[j] for j, i in mapping.items() if not (i == j and i < n)}


def consensus(graph, local, global_links, mode):
    """Keep complete permutations with agreement on a visible split or merge."""
    if mode not in ("split", "merge", "either", "contact"):
        raise ValueError(mode)
    remaining = set(local)
    keep = {}
    while remaining:
        a = min(remaining)
        cycle = {}
        while a in remaining:
            remaining.remove(a)
            cycle[a] = local[a]
            a = graph.prev[local[a]]
        if a not in cycle:
            raise ValueError("incomplete exchange")
        if any(global_links.get(i) != j for i, j in cycle.items()):
            continue
        left = graph.t[list(cycle)]
        right = graph.t[list(cycle.values())]
        # At a clean split all tracks reappear together, one player stays
        # visible through the gap and the others have missing observations.
        split = right.min() == right.max() and left.max() + 1 == right.min()
        merge = left.min() == left.max() and left.max() + 1 == right.min()
        if not (split or merge):
            continue
        if mode == "split" and not split:
            continue
        if mode == "merge" and not merge:
            continue
        if mode != "contact" and right.max() - left.min() < 4:
            continue
        if min(graph.rows[list(cycle) + list(cycle.values()), 5]) < 0.48:
            continue
        keep.update(cycle)
    return keep
