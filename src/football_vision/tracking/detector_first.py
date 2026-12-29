"""Detector-first tracking with camera compensation and two-pass assignment (v55)."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from football_vision.evaluation.player_identity import box_iou_matrix as iou
from football_vision.tracking.observed_gap_trial import group
from football_vision.tracking.pan_repair import transport


def track(x, cam, features):
    """Assign IDs to sorted [frame, left, top, right, bottom, score] detections.

    Features have three role scores followed by a unit appearance embedding.
    The input is filtered at confidence 0.20. Unassigned rows receive ID -1.
    """
    if (
        x.ndim != 2
        or x.shape[1] != 6
        or features.ndim != 2
        or features.shape[1] < 4
        or len(x) != len(features)
    ):
        raise ValueError("Expected aligned detection and feature matrices")
    if len(x) and (
        np.any(np.diff(x[:, 0]) < 0)
        or x[0, 0] < 0
        or x[-1, 0] >= len(cam)
        or np.any(x[:, 3:5] <= x[:, 1:3])
    ):
        raise ValueError("Invalid frame order, bounds or box dimensions")
    # State per trajectory: centroid, width/height, velocity, last frame, descriptor, hit count.
    live = {}
    assignment = np.full(len(x), -1)
    nxt = 0
    frames = group(x, 0)
    center = (x[:, 1:3] + x[:, 3:5]) / 2
    size = x[:, 3:5] - x[:, 1:3]
    for f in range(len(cam)):
        H = transport(cam, f - 1, f)
        if H is None:
            if cam[f].get("boundary"):
                live.clear()
            H = np.eye(3)
        scale = np.linalg.norm(H[0, :2])
        for k in list(live):
            pos, wh, v, last, emb, hits = live[k]
            if f - last > (12 if hits >= 6 else 3):
                del live[k]
                continue
            live[k] = [H[:2, :2] @ (pos + v) + H[:2, 2], wh * scale, H[:2, :2] @ v, last, emb, hits]
        ix = np.asarray(frames.get(f, []), int)
        if not len(ix):
            continue
        keys = list(live)
        if keys:
            pos, wh, v, last, emb, hits = map(np.asarray, zip(*live.values()))
            gap = (f - last)[:, None]
            delta = center[ix][None] - pos[:, None]
            norm = delta / np.maximum((size[ix][None] + wh[:, None]) / 2, 1)
            dist = np.hypot(norm[:, :, 0] * 0.45, norm[:, :, 1])
            shape = np.abs(np.log(np.maximum(size[ix], 1)[None] / np.maximum(wh, 1)[:, None]))
            app = np.clip(1 - emb @ features[ix, 3:].T, 0, 2)
            cost = (
                dist
                + 0.27 * shape[:, :, 1]
                + 0.08 * shape[:, :, 0]
                + 0.38 * app
                + 0.026 * (gap - 1)
                + 0.1 * (1 - x[ix, 5])
            )
            valid = (
                (dist < 0.43 + 0.06 * gap) & (shape[:, :, 1] < 0.69) & (cost < 0.85 + 0.014 * gap)
            )
            for strong in [True, False]:
                available = np.array([assignment[i] < 0 for i in ix]) & (
                    (x[ix, 5] >= 0.5) == strong
                )
                alive = np.array([live[k][3] != f for k in keys])
                mask = valid & alive[:, None] & available[None]
                if not strong:
                    mask &= (gap <= 3) & (dist < 0.34)
                a, b = linear_sum_assignment(np.where(mask, cost, 50))
                for u, j in zip(a, b):
                    if not mask[u, j]:
                        continue
                    k = keys[u]
                    i = ix[j]
                    assignment[i] = k
                    vec = emb[u] * 0.8 + features[i, 3:] * 0.2
                    speed = v[u] + 0.32 * delta[u, j] / gap[u, 0]
                    live[k] = [
                        center[i],
                        wh[u] * 0.3 + size[i] * 0.7,
                        speed,
                        f,
                        vec / max(1e-8, np.linalg.norm(vec)),
                        hits[u] + 1,
                    ]
        for i in ix:
            if assignment[i] < 0 and x[i, 5] >= 0.50:
                live[nxt] = [center[i], size[i], np.zeros(2), f, features[i, 3:], 1]
                assignment[i] = nxt
                nxt += 1
    return np.c_[x, assignment]


def confirm(track, features, mode):
    keep = np.zeros(len(track), bool)
    for k, index in group(track, 6).items():
        if k < 0:
            continue
        t = np.array(index)
        s = track[t, 5]
        hi = np.flatnonzero(s >= 0.5)
        if mode == "direct":
            keep[t[hi]] = True
            continue
        if len(hi) < 3 or max(s) < 0.6:
            continue
        if mode == "strict" and (np.median(s) < 0.62 or len(hi) < 6):
            continue
        keep[t[: hi[-1] + 1]] = True
    return track[keep]


def pairing(x, z):
    frames = group(z, 0)
    pairs = np.full(len(x), -1)
    reverse = np.full(len(z), -1)
    hits = np.zeros(len(x))
    crowd = np.zeros(len(z))
    for f, t in group(x, 0).items():
        u = np.asarray(frames.get(f, []), int)
        if not len(u):
            continue
        sim = iou(x[t, 1:5], z[u, 1:5])
        hits[t] = sim.max(1)
        peer = iou(z[u, 1:5], z[u, 1:5])
        np.fill_diagonal(peer, 0)
        crowd[u] = peer.max(1)
        a, b = linear_sum_assignment(-np.where(sim > 0.42, 1 + sim, 0))
        for j, k in zip(a, b):
            if sim[j, k] <= 0.42:
                continue
            pairs[t[j]] = u[k]
            reverse[u[k]] = t[j]
    return pairs, reverse, hits, crowd


def verify(x, z, level):
    _, _, support, _ = pairing(z, x)
    keep = np.zeros(len(z), bool)
    for indices in group(z, 6).values():
        t = np.array(indices)
        hits = support[t] > 0.32
        score = z[t, 5]
        if np.mean(hits) < level and np.median(score) < 0.82:
            continue
        ok = hits | (score > 0.63)
        local = np.convolve(hits.astype(int), np.ones(5), mode="full")[2 : len(t) + 2]
        keep[t] = ok | (local >= 2)
    return z[keep]
