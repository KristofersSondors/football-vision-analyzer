"""Offline measured-box recovery and mutual tracklet matching at 25 fps."""

from collections import defaultdict

import numpy as np

from football_vision.tracking.observed_gap_trial import group, iou


def signature(rows, feat, indices):
    ix = np.asarray(indices[:16])
    ix = ix[(feat[ix, 0] > 0.45) & (rows[ix, 5] > 0.45) & (abs(rows[ix, 0] - rows[ix[0], 0]) <= 20)]
    if len(ix) < 5:
        return None
    r = rows[ix]
    mid = (r[:, 1:3] + r[:, 3:5]) / 2
    velocity = np.median((mid[3:] - mid[:-3]) / (r[3:, 0] - r[:-3, 0])[:, None], 0)
    t = rows[indices[0], 0]
    pos = np.median(mid - (r[:, 0] - t)[:, None] * velocity, 0)
    return t, pos, velocity, np.median(r[:, 4] - r[:, 2]), np.median(feat[ix, 1:], 0).reshape(3, 3)


def reidentify(rows, feat):
    tracks = group(rows, 6)
    starts = {j: signature(rows, feat, ix) for j, ix in tracks.items()}
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    norm = np.linalg.norm
    for i, ix in tracks.items():
        end = signature(rows, feat, ix[::-1])
        if end is None:
            continue
        t, x, v, h, colors = end
        for j, start in starts.items():
            if start is None:
                continue
            u, y, w, k, other = start
            dt = u - t
            if not 1 <= dt <= 60 or abs(np.log(k / h)) > 0.20:
                continue
            distance = norm(colors - other, axis=1) @ np.array([0.50, 0.32, 0.18])
            if distance > 34 or norm(x - y) / h > 0.32 + 0.085 * dt:
                continue
            error = (norm(y - x - v * dt) + norm(y - x - w * dt)) / (2 * h)
            cost = error / (0.27 + 0.025 * dt) + distance / 52 + dt / 150
            if cost < 1.22:
                outgoing[i].append((cost, j))
                incoming[j].append((cost, i))

    def unique(options):
        ranked = sorted(options)
        if len(ranked) == 1 or ranked[1][0] - ranked[0][0] > 0.25:
            return ranked[0][1]

    parent = {}
    for i, options in outgoing.items():
        j = unique(options)
        if j is not None and unique(incoming[j]) == i:
            parent[j] = i
    result = rows.copy()
    for j, ix in tracks.items():
        while j in parent:
            j = parent[j]
        result[ix, 6] = j
    return result, len(parent)


def rescue(rows, feat, field, raw, excluded, small=True, occlusion=True):
    """Use actual proposals in short bounded gaps. Never output the motion estimate."""

    def frames(x):
        return {f: x[ix] for f, ix in group(x, 0).items()}

    present = frames(rows)
    tiny = frames(field[(field[:, 4] - field[:, 2] <= 36) & (field[:, 5] >= 0.10)]) if small else {}
    crowded = frames(raw[raw[:, 5] >= 0.2]) if occlusion else {}
    empty = np.empty((0, 7))
    options = defaultdict(list)
    for tid, ix in group(rows, 6).items():
        track = rows[ix]
        for n in np.flatnonzero(np.diff(track[:, 0]) > 1):
            a, b = track[n : n + 2]
            dt = int(b[0] - a[0])
            if dt > 14 or n < 3 or n + 4 >= len(track):
                continue
            sides = (ix[n - 3 : n + 1], ix[n + 1 : n + 5])
            if any(
                np.ptp(rows[s, 0]) > 6
                or np.median(rows[s, 5]) < 0.58
                or np.median(feat[s, 0]) < 0.55
                for s in sides
            ):
                continue
            h = a[4] - a[2]
            if (
                abs(np.log((b[4] - b[2]) / h)) > 0.16
                or np.linalg.norm(b[1:3] - a[1:3]) / h > 0.17 + 0.08 * dt
            ):
                continue
            for f in range(int(a[0]) + 1, int(b[0])):
                target = a[1:5] + (b[1:5] - a[1:5]) * (f - a[0]) / dt
                seen = present.get(f, empty)
                overlap = iou(target, seen).max(initial=0)
                if overlap < 0.18 and h <= 36 and small:
                    pool = tiny.get(f, empty)
                    kind = "small"
                elif 0.18 <= overlap < 0.63 and occlusion:
                    pool = crowded.get(f, empty)
                    kind = "occlusion"
                else:
                    continue
                scores = iou(target, pool)
                for k in np.flatnonzero(scores >= 0.66):
                    r = pool[k]
                    if tuple(r[:6]) in excluded:
                        continue
                    other = iou(r[1:5], seen).max(initial=0)
                    if kind == "small" and other >= 0.2:
                        continue
                    if kind == "occlusion" and not 0.15 <= other < 0.62:
                        continue
                    if scores[k] - other < 0.19:
                        continue
                    options[f].append((scores[k] + 0.09 * r[5], tid, r, kind))
    counts = {"small": 0, "occlusion": 0}
    added = []
    for items in options.values():
        used = set()
        taken = []
        for score, tid, row, kind in sorted(items, key=lambda p: -p[0]):
            if tid in used or (taken and iou(row[1:5], np.array(taken)).max() > 0.4):
                continue
            if any(
                j != tid and abs(score - s) < 0.1 and np.array_equal(row[1:5], r[1:5])
                for s, j, r, _ in items
            ):
                continue
            copy = row.copy()
            copy[6] = tid
            added.append(copy)
            taken.append(row)
            used.add(tid)
            counts[kind] += 1
    result = np.vstack([rows, added]) if added else rows.copy()
    return result[result[:, 0].argsort(kind="stable")], counts
