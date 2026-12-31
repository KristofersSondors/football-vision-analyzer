"""Offline v63 identity repair for 1280 x 720 broadcast tracks at 25 fps."""

from collections import defaultdict
import numpy as np
from football_vision.evaluation.player_identity import box_iou_matrix as iou


def repair_tracks(rows, features, projection):
    """Apply v63 to sorted float rows [frame, left, top, right, bottom, score, ID].

    Supply aligned OSNet vectors (vec), appearance vectors (z), stabilized
    centers (xy), heights (h) and the learned v38 OSNet projection matrix.
    Returns repaired rows and the source index of each retained detection.
    """
    if any(len(features[k]) != len(rows) for k in ("vec", "z", "xy", "h")):
        raise ValueError("Features must be aligned with rows")
    if np.any(np.diff(rows[:, 0]) < 0) or not np.issubdtype(rows.dtype, np.floating):
        raise ValueError("Expected floating point rows in frame order")
    split, _ = edges(rows, features)
    linked, _ = reconnect63(split, features, projection)
    result, indices, _ = duplicates(linked)
    return result, indices


def group(rows, col):
    result = defaultdict(list)
    for i, k in enumerate(rows[:, col]):
        result[int(k)].append(i)
    return result


def cos(a, b):
    return float((a @ b) / max(1e-8, np.linalg.norm(a) * np.linalg.norm(b)))


def options(x, data, projection):
    by = group(x, 6)
    vec = data["vec"]
    z = data["z"]
    xy = data["xy"]
    h = data["h"]
    W = projection
    L = vec @ W
    L /= np.maximum(1e-8, np.linalg.norm(L, axis=1, keepdims=True))
    for i, t in by.items():
        for j, r in by.items():
            dt = int(x[r[0], 0] - x[t[-1], 0])
            if dt <= 0 or min(len(t), len(r)) < 8:
                continue
            u, v = t[-40:], r[:40]
            os, learned, app = [cos(F[u].mean(0), F[v].mean(0)) for F in (vec, L, z)]
            dist = np.linalg.norm(xy[u[-1]] - xy[v[0]]) * 2 / (h[u[-1]] + h[v[0]])
            if dist > 1 + dt * 0.15:
                continue
            vertical = abs(xy[u[-1], 1] - xy[v[0], 1]) * 2 / (h[u[-1]] + h[v[0]])
            scale = abs(np.log(np.median(h[u]) / np.median(h[v])))
            yield int(i), int(j), dt, min(len(t), len(r)), dist, vertical, scale, os, learned, app


def proposals(x, d):
    by = group(x, 6)
    for i, t in by.items():
        t = np.array(t)
        for k in np.flatnonzero(np.diff(x[t, 0]) >= 30) + 1:
            u, v = t[:k], t[k:]
            if min(len(u), len(v)) < 10:
                continue
            row = x[v[0]]
            for j, r in by.items():
                dt = row[0] - x[r[-1], 0]
                if j == i or dt <= 0 or dt > 150 or len(r) < 15:
                    continue
                if min(row[1], 1280 - row[3]) > 50:
                    continue
                if abs(x[r[-1], 1] - row[1]) > 120:
                    continue

                def sim(a):
                    return [cos(d[f][a[-30:]].mean(0), d[f][v[:30]].mean(0)) for f in ("vec", "z")]

                yield (
                    i,
                    j,
                    int(row[0]),
                    np.round([dt, x[u[-1], 2], x[r[-1], 2], row[2], *sim(u), *sim(r)], 3),
                )


def edges(x, d):
    y = x.copy()
    jobs = []
    for i, j, t, r in proposals(x, d):
        gap, old, other, now, os, z, alt, app = r
        if abs(old - now) < 100 or abs(other - now) > 40 or alt < os + 0.1 or app < z + 0.05:
            continue
        q = (x[:, 6] == i) & (x[:, 0] >= t)
        if np.any(y[q, 6] != i) or y[y[:, 6] == j, 0].max() >= t:
            continue
        y[q, 6] = j
        jobs.append((j, i, t))
    # A short, clipped prefix can be captured by a taller player entering behind it.
    by = group(y, 6)
    for i, t in by.items():
        if len(t) < 20:
            continue
        for k in range(2, 7):
            u, v = t[:k], t[k]
            if min(y[u, 4]) < 715 or y[u[-1], 2] - y[v, 2] < 45 or y[v, 4] < 715:
                continue
            if y[v, 0] - y[u[0], 0] != k:
                continue
            candidates = []
            for j, r in by.items():
                a = r[0]
                dt = y[a, 0] - y[u[-1], 0]
                if not 1 <= dt <= 6 or len(r) < 20 or y[a, 4] < 715:
                    continue
                if abs(y[a, 2] - y[u[-1], 2]) > 15 or abs(y[a, 1] - y[u[-1], 1]) > 40 * dt:
                    continue
                if cos(d["z"][u].mean(0), d["z"][r[:10]].mean(0)) > 0.8:
                    candidates.append(j)
            if len(candidates) == 1:
                j = candidates[0]
                y[u, 6] = j
                jobs.append((i, j, y[v, 0]))
            break
    return y, jobs


def reconnect63(x, d, projection):
    y = x.copy()
    jobs = []
    by = group(x, 6)
    pool = list(options(x, d, projection))
    for i, j, t, min_length, di, v, s, o, a, f in pool:
        u = x[by[i][-40:]]
        b = x[by[j][:40]]
        if t < 100:
            if not (
                min_length >= 25
                and di < 4
                and v < 1
                and min(o, a) > 0.7
                and f > 0.85
                and min(u[-1, 4], b[0, 4]) >= 715
                and abs(u[-1, 2] - b[0, 2]) < 20
            ):
                continue
        else:
            if (
                t < 250
                or t > 450
                or min_length < 20
                or v > 1.6
                or s > 0.35
                or min(o, a) < 0.85
                or f < 0.9
            ):
                continue
            # Require a margin against competitors on both sides.
            if any(
                (ii == i or jj == j) and (ii, jj) != (i, j) and oo + aa > o + a - 0.12
                for ii, jj, _, _, _, _, _, oo, aa, _ in pool
            ):
                continue
            clipped = np.mean((u[:, 1] < 5) | (u[:, 3] > 1275) | (u[:, 4] > 715))
            if len(by[i]) < 50 or ((clipped > 0 or o < 0.9) and di >= 2):
                continue
        if any(i in pair or j in pair for pair in jobs):
            continue
        y[x[:, 6] == j, 6] = i
        jobs.append((i, j))
    return y, jobs


def duplicates(x, alpha=0.5):
    by = group(x, 6)
    y = x.copy()
    keep = np.ones(len(x), bool)
    jobs = []
    for j, t in by.items():
        if len(t) > 60:
            continue
        for u in np.split(np.array(t), np.where(np.diff(x[t, 0]) > 1)[0] + 1):
            if len(u) < 8 or np.median(x[u, 5]) > 0.5:
                continue
            for i, r in by.items():
                if len(r) < 120:
                    continue
                v = np.array(r)[np.isin(x[r, 0], x[u, 0])]
                if len(v) != len(u) or np.median(x[v, 5]) < 0.6:
                    continue
                ov = iou(x[u, 1:5], x[v, 1:5]).diagonal()
                if np.median(ov) < 0.5 or np.min(ov) < 0.15:
                    continue
                y[v, 1:5] = alpha * x[u, 1:5] + (1 - alpha) * x[v, 1:5]
                keep[u] = False
                jobs.append((i, j, x[u[0], 0], len(u)))
                break
    return y[keep], np.flatnonzero(keep), jobs
