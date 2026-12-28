"""Opt-in fixed-camera repair, 25 FPS. Rows are frame, xyxy, score, track ID."""

from collections import defaultdict

import numpy as np


def iou(box, rows):
    inter = np.maximum(
        0, np.minimum(box[2:], rows[:, 3:5]) - np.maximum(box[:2], rows[:, 1:3])
    ).prod(1)
    return inter / ((box[2:] - box[:2]).prod() + (rows[:, 3:5] - rows[:, 1:3]).prod(1) - inter)


def group(rows, col):
    result = defaultdict(list)
    for i, k in enumerate(rows[:, col]):
        result[int(k)].append(i)
    return result


def endpoint(block, colors):
    ix = np.abs(block[:, 0] - block[0, 0]) <= 9
    b = block[ix]
    if len(b) < 4:
        return None
    xy = (b[:, 1:3] + b[:, 3:5]) / 2
    v = np.median((xy[2:] - xy[0]) / (b[2:, 0] - b[0, 0])[:, None], 0)
    return b[0, 0], xy[0], v, np.median(b[:, 3:5] - b[:, 1:3], 0), np.median(colors[ix], 0)


def reconnect(rows, colors):
    """Match mutually unique fragment ends using both velocities and torso BGR."""
    groups = group(rows, 6)
    starts = {i: endpoint(rows[ix], colors[ix]) for i, ix in groups.items()}
    options = defaultdict(list)
    incoming = defaultdict(list)
    norm = np.linalg.norm
    for i, ix in groups.items():
        left = endpoint(rows[ix[::-1]], colors[ix[::-1]])
        if left is None:
            continue
        t, x, v, size, color = left
        for j, right in starts.items():
            if right is None:
                continue
            u, y, w, other, tint = right
            dt = u - t
            if not 1 <= dt <= 26:
                continue
            scale = (size + other) / 2
            appearance = norm(color - tint)
            if appearance > 57 or abs(np.log(other[1] / size[1])) > 0.24:
                continue
            forward = norm((y - x - v * dt) / scale)
            reverse = norm((y - x - w * dt) / scale)
            if (
                norm((y - x) / scale) > 0.42 + 0.18 * dt
                or min(forward, reverse) > 0.42 + 0.042 * dt
            ):
                continue
            cost = (forward + reverse) / (1.1 + 0.095 * dt) + appearance / 110 + 0.012 * dt
            if cost < 1.26:
                options[i].append((cost, j))
                incoming[j].append((cost, i))

    def unique(pairs):
        p = sorted(pairs)
        if len(p) == 1 or p[1][0] - p[0][0] > 0.22:
            return p[0][1]

    parent = {}
    for i, pairs in options.items():
        j = unique(pairs)
        if j is not None and unique(incoming[j]) == i:
            parent[j] = i
    result = rows.copy()
    for tid, ix in groups.items():
        root = tid
        while root in parent:
            root = parent[root]
        result[ix, 6] = root
    return result, len(parent)


def recover(rows, field, raw, weak=True, crossing=True):
    """Motion finds candidates. Output contains measurements only."""

    def frames(x):
        return {f: x[ix] for f, ix in group(x, 0).items()}

    existing = frames(rows)
    weak_pool = frames(field[(field[:, 5] >= 0.15) & (field[:, 5] < 0.35)]) if weak else {}
    raw_pool = frames(raw[raw[:, 5] >= 0.25]) if crossing else {}
    proposals = defaultdict(list)
    empty = np.empty((0, 7))
    for tid, ix in group(rows, 6).items():
        track = rows[ix]
        for n in np.where(np.diff(track[:, 0]) > 1)[0]:
            l, r = track[n : n + 2]
            dt = int(r[0] - l[0])
            if dt > 18 or n < 2 or n + 3 >= len(track):
                continue
            if l[0] - track[n - 2, 0] > 4 or track[n + 3, 0] - r[0] > 4:
                continue
            size = (l[3:5] - l[1:3] + r[3:5] - r[1:3]) / 2
            if np.linalg.norm((r[1:3] - l[1:3]) / size) > 0.35 + 0.16 * dt:
                continue
            if abs(np.log((r[4] - r[2]) / (l[4] - l[2]))) > 0.22:
                continue
            for f in range(int(l[0]) + 1, int(r[0])):
                target = l[1:5] + (r[1:5] - l[1:5]) * (f - l[0]) / dt
                present = existing.get(f, empty)
                nearest = iou(target, present).max(initial=0)
                if nearest < 0.25 and weak:
                    pool = weak_pool.get(f, empty)
                    floor = 0.73
                    kind = "weak"
                elif 0.30 <= nearest < 0.57 and crossing:
                    pool = raw_pool.get(f, empty)
                    floor = 0.75
                    kind = "overlap"
                else:
                    continue
                scores = iou(target, pool)
                for k in np.flatnonzero(scores >= floor):
                    row = pool[k]
                    other = iou(row[1:5], present).max(initial=0)
                    if kind == "weak" and other >= 0.25:
                        continue
                    if kind == "overlap" and not 0.40 < other < 0.60:
                        continue
                    if scores[k] - other < 0.21:
                        continue
                    proposals[f].append((scores[k] + 0.05 * row[5], tid, row, kind))
    added = []
    counts = {"weak": 0, "overlap": 0}
    for items in proposals.values():
        used = set()
        accepted = []
        for score, tid, row, kind in sorted(items, key=lambda i: -i[0]):
            if tid in used:
                continue
            if accepted and iou(row[1:5], np.array(accepted)).max() > 0.4:
                continue
            if any(
                j != tid and abs(score - s) < 0.1 and np.array_equal(b[1:5], row[1:5])
                for s, j, b, _ in items
            ):
                continue
            copy = row.copy()
            copy[6] = tid
            added.append(copy)
            accepted.append(copy)
            used.add(tid)
            counts[kind] += 1
    result = np.vstack([rows, added]) if added else rows.copy()
    return result[result[:, 0].argsort(kind="stable")], counts
