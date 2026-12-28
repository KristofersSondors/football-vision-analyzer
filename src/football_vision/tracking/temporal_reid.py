"""Paired ReID sequences ordered from the gap outward. Offline only."""

import numpy as np
import torch
from torch import nn


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(12, 24, batch_first=True)
        self.head = nn.Sequential(nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.head(self.gru(x)[1][0]).flatten()


def sequence(rows, vec, left, right):
    """Compare two tracks in five steps. Each index array is N x 5."""
    a, b = rows[left], rows[right]
    dt = b[:, :, 0] - a[:, :, 0]
    if np.any(dt <= 0) or (np.diff(dt, axis=1) < 0).any():
        raise ValueError("invalid temporal ordering")

    def center(x):
        return (x[:, :, 1:3] + x[:, :, 3:5]) / 2

    h = a[:, :, 4] - a[:, :, 2]
    k = b[:, :, 4] - b[:, :, 2]
    scale = np.maximum(1, (h + k) / 2)
    u, v = center(a), center(b)

    def velocity(x, r):
        delta = r[:, :, 0] - r[:, :1, 0]
        return (x - x[:, :1]) / np.where(delta == 0, 1, delta)[:, :, None]

    va, vb = velocity(u, a), velocity(v, b)

    def norm(x):
        return np.linalg.norm(x, axis=2) / scale

    gap = dt[:, :1]
    d = v[:, :1] - u[:, :1]
    error = norm(d - (va + vb) * gap[:, :, None] / 2)
    sim = vec[left] @ vec[right].transpose(0, 2, 1)
    values = [
        sim.diagonal(axis1=1, axis2=2),
        sim.mean(1),
        sim.mean(2),
        sim.max(2),
        norm(v - u) * 10 / dt,
        error / (0.3 + 0.06 * gap),
        norm(va - vb) * 10,
        norm(va) * 10,
        norm(vb) * 10,
        np.abs(np.log(h / k)) * 5,
        dt / 60,
        np.broadcast_to(gap, dt.shape) / 60,
    ]
    return np.clip(np.stack(values, axis=2), -4, 4).astype(np.float32)


def windows(rows, idx):
    from football_vision.tracking.observed_gap_trial import group

    tracks = group(rows, 6)
    lookup = {i: j for j, i in enumerate(idx)}
    available = {k: np.array([lookup[i] for i in v if i in lookup], int) for k, v in tracks.items()}
    times = rows[idx, 0]

    def side(k, t, sign):
        ix = available[k]
        d = sign * (times[ix] - t)
        ok = ix[(d >= 0) & (d <= 38)][::sign]
        if len(ok) < 4 or abs(times[ok[0]] - t) > 6 or abs(times[ok[-1]] - t) < 12:
            return None
        return ok[np.rint(np.linspace(0, len(ok) - 1, 5)).astype(int)]

    return tracks, side


def predict(rows, idx, vec, model):
    from collections import defaultdict

    from football_vision.tracking.global_paths import solve
    from football_vision.tracking.observed_gap_trial import group

    tracks, side = windows(rows, idx)

    def score(pairs):
        if not pairs:
            return np.array([])
        l, r = map(np.stack, zip(*pairs))
        x = sequence(rows[idx], vec, l, r)
        with torch.no_grad():
            return model(torch.from_numpy(x)).numpy()

    xy = (rows[:, 1:3] + rows[:, 3:5]) / 2
    height = rows[:, 4] - rows[:, 2]
    near = defaultdict(list)
    for frame, ix in group(rows, 0).items():
        dist = np.linalg.norm(xy[ix, None] - xy[ix], axis=2) / np.maximum(
            height[ix, None], height[ix]
        )
        for a, b in zip(*np.where(np.triu(dist < 0.62, 1))):
            i, j = sorted(rows[[ix[a], ix[b]], 6])
            near[i, j].append((frame, dist[a, b]))
    events = []
    pairs = []
    for (i, j), hits in near.items():
        for segment in np.split(
            np.array(hits), np.where(np.diff(np.array(hits)[:, 0]) > 14)[0] + 1
        ):
            t = int(segment[segment[:, 1].argmin(), 0])
            ends = [side(k, t + 6 * s, s) for s in (-1, 1) for k in (i, j)]
            if any(e is None for e in ends):
                continue
            a, b, c, d = ends
            pairs.extend([(a, c), (b, d), (a, d), (b, c)])
            events.append((t, i, j))
    logits = score(pairs).reshape(-1, 4)

    def exchange(margin):
        selected = []
        gains = logits[:, 2:].min(1) - logits[:, :2].max(1)
        for n in np.argsort(-gains):
            t, i, j = events[n]
            if gains[n] < margin or min(logits[n, 2:]) < 1.5:
                continue
            if not any(abs(t - u) <= 40 and {i, j} & {k, l} for u, k, l in selected):
                selected.append((t, i, j))
        out = rows.copy()
        for t, i, j in sorted(selected, reverse=True):
            labels = out[:, 6].copy()
            mask = rows[:, 0] > t
            out[mask & (labels == i), 6] = j
            out[mask & (labels == j), 6] = i
        return out, {"exchanges": len(selected), "events": len(events)}

    g = list(tracks.values())
    start = [side(k, rows[v[0], 0], 1) for k, v in tracks.items()]
    end = [side(k, rows[v[-1], 0], -1) for k, v in tracks.items()]
    pairs = []
    links = []
    for i, ix in enumerate(g):
        if end[i] is None:
            continue
        a = ix[-1]
        for j, jx in enumerate(g):
            b = jx[0]
            gap = rows[b, 0] - rows[a, 0]
            if start[j] is None or not 1 <= gap <= 96:
                continue
            if np.linalg.norm(xy[a] - xy[b]) > (0.6 + 0.15 * gap) * (height[a] + height[b]) / 2:
                continue
            links.append((i, j, gap))
            pairs.append((end[i], start[j]))
    scores = score(pairs)

    def join(threshold, margin):
        edges = []
        for (i, j, gap), s in zip(links, scores):
            if s < threshold:
                continue
            if any(
                (u == i or v == j) and (u, v) != (i, j) and s - r < margin
                for (u, v, _), r in zip(links, scores)
            ):
                continue
            edges.append((i, j, float(s - threshold + 0.001)))
        parent = solve(len(g), edges)
        out = rows.copy()
        for k, ix in enumerate(g):
            while k in parent:
                k = parent[k]
            out[ix, 6] = rows[g[k][0], 6]
        return out, {"links": len(parent), "candidates": len(links)}

    return {
        "exchange": exchange(2),
        "strict_exchange": exchange(5),
        "strict": join(4, 2),
        "guarded": join(3, 1),
        "moderate": join(2, 0.5),
        "wide": join(0, 0),
    }
