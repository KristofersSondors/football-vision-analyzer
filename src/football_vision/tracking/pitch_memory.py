"""Experimental offline identity checks for two fixed panoramic cameras."""

from collections import Counter, defaultdict
from functools import lru_cache

import cv2
import numpy as np

from football_vision.tracking.observed_gap_trial import group

# Painted landmarks read from 1400-wide panoramas. Nominal 105 x 68 pitch.
# Near corners, halfway line, far corners, goal centres, centre circle extremes.
LANDMARKS = {
    "118575": (
        4096,
        [
            (34, 205),
            (728, 245),
            (1347, 188),
            (382, 75),
            (695, 52),
            (992, 66),
            (171, 126),
            (1120, 107),
            (605, 87),
            (796, 87),
            (698, 76),
            (703, 102),
        ],
    ),
    "132831": (
        3840,
        [
            (108, 278),
            (733, 416),
            (1300, 343),
            (500, 89),
            (727, 81),
            (922, 116),
            (308, 160),
            (1127, 220),
            (623, 130),
            (831, 144),
            (728, 111),
            (729, 155),
        ],
    ),
}
WORLD = np.array(
    [
        (0, 0),
        (52.5, 0),
        (105, 0),
        (0, 68),
        (52.5, 68),
        (105, 68),
        (0, 34),
        (105, 34),
        (43.35, 34),
        (61.65, 34),
        (52.5, 43.15),
        (52.5, 24.85),
    ]
)


def basis(uv):
    x, y = ((np.asarray(uv) - [700, 100]) / [600, 150]).T
    return np.column_stack([np.ones(len(x)), x, y, x * x, x * y, x * x * x])


def fit(uv, world):
    # Shared perspective denominator with quadratic horizontal curvature.
    a = basis(uv)
    xy = (world - [52.5, 34]) / 50
    z = np.zeros_like(a)
    A = np.vstack(
        [
            np.column_stack([a, z, -a[:, 1:4] * xy[:, 0, None]]),
            np.column_stack([z, a, -a[:, 1:4] * xy[:, 1, None]]),
        ]
    )
    return np.linalg.lstsq(
        np.vstack([A, np.eye(15) * 0.025]), np.r_[xy.T.flatten(), np.zeros(15)], rcond=None
    )[0]


def project(uv, params):
    a = basis(uv)
    denom = 1 + a[:, 1:4] @ params[12:]
    return (a @ params[:12].reshape(2, 6).T) / np.maximum(0.05, denom[:, None]) * 50 + [52.5, 34]


def calibrate(m, rows):
    width, pts = LANDMARKS[m]
    pts = np.array(pts)
    params = fit(pts, WORLD)
    feet = np.column_stack([(rows[:, 1] + rows[:, 3]) / 2, rows[:, 4]]) * 1400 / width
    errors = []
    for i, pt in enumerate(pts):
        ix = np.arange(len(pts)) != i
        errors.append(
            float(np.linalg.norm(project(pt[None], fit(pts[ix], WORLD[ix]))[0] - WORLD[i]))
        )
    return project(feet, params), errors


def glyph(mask):
    x, y, w, h = cv2.boundingRect(mask)
    a = (
        cv2.resize(mask[y : y + h, x : x + w], (14, 22), interpolation=cv2.INTER_AREA)
        .astype(float)
        .flatten()
    )
    return a / max(np.linalg.norm(a), 1)


@lru_cache
def templates():
    bank = []
    for d in range(10):
        for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_PLAIN):
            for thickness in (2, 3, 4):
                layer = np.zeros((64, 64), np.uint8)
                cv2.putText(layer, str(d), (6, 48), font, 1.5, 255, thickness)
                bank.append(glyph(layer))
    return np.array(bank)


def jersey(img):
    """Two distinct digit components only. Ignore partial and single-digit readings."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[18:60, 7:57]
    results = []
    for light in (gray, 255 - gray):
        for threshold in (135, 175, 205):
            mask = (light > threshold).astype(np.uint8)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            parts = []
            for j, (x, y, w, h, n) in enumerate(stats[1:], 1):
                if not (
                    10 <= h <= 24
                    and 2 <= w <= 16
                    and 0 < x < 50 - w
                    and 0 < y < 42 - h
                    and 0.14 < n / (w * h) < 0.92
                ):
                    continue
                scores = (
                    (templates() @ glyph((labels == j).astype(np.uint8) * 255))
                    .reshape(10, -1)
                    .max(1)
                )
                digit = int(scores.argmax())
                if scores[digit] < 0.77 or scores[digit] - np.partition(scores, -2)[-2] < 0.025:
                    continue
                parts.append((x, y, w, h, digit, scores[digit]))
            for x, y, w, h, a, s in parts:
                for u, v, _, k, b, t in parts:
                    if a != 0 and 0 <= u - x - w <= 7 and abs(y - v) <= 4 and abs(k - h) <= 4:
                        results.append((min(s, t), 10 * a + b))
    return max(results)[1] if results else None


def numbers(rows, data):
    votes = defaultdict(Counter)
    for i, img in zip(data["index"], data["shirts"]):
        value = jersey(img)
        if value is not None:
            votes[int(rows[i, 6])][value] += 1
    trusted = {}
    for tid, counts in votes.items():
        value, n = counts.most_common(1)[0]
        if n >= 3 and n >= 0.8 * sum(counts.values()):
            trusted[tid] = value
    return trusted, sum(sum(c.values()) for c in votes.values())


def unit(z):
    return z / max(np.linalg.norm(z), 1e-8)


def gallery(rows, data, features):
    cache = defaultdict(list)
    for i, z in zip(data["idx"], data["vec"]):
        cache[int(rows[i, 6])].append(unit(z))
    for tid, ix in group(rows, 6).items():
        # Use a single summary per end so dense endpoint crops do not swamp history.
        for segment in (ix[:12], ix[-12:]):
            vectors = [features[i] for i in segment if i in features and rows[i, 5] >= 0.5]
            if len(vectors) >= 3:
                cache[tid].append(unit(np.mean(vectors, axis=0)))
    memory = {}
    for tid, v in cache.items():
        if len(v) < 2:
            continue
        z = np.array(v)
        center = unit(np.median(z, axis=0))
        keep = z @ center > 0.55
        if keep.sum() >= max(2, 0.6 * len(z)):
            memory[tid] = unit(z[keep].mean(0))
    return memory


def plausible(p, q, dt):
    # A generous position tolerance for noisy foot landmarks, with 25 fps input.
    return np.linalg.norm(p - q) <= 2.5 + 12 * dt / 25


def views(m, rows):
    width, pts = LANDMARKS[m]
    pts = np.asarray(pts)
    feet = np.column_stack([(rows[:, 1] + rows[:, 3]) / 2, rows[:, 4]]) * 1400 / width
    return np.stack(
        [project(feet, fit(np.delete(pts, i, 0), np.delete(WORLD, i, 0))) for i in range(len(pts))],
        axis=1,
    )


def refine(rows, pairs, positions, ensemble, memory=None, jerseys=None, *, veto_only=False):
    tracks = group(rows, 6)
    stats = Counter()
    parent = {}
    following = set()

    def physical(i, j):
        if veto_only:
            return True
        a, b = tracks[i][-1], tracks[j][0]
        dt = rows[b, 0] - rows[a, 0]
        if plausible(positions[a], positions[b], dt):
            return True
        votes = np.linalg.norm(ensemble[a] - ensemble[b], axis=1) > 2.5 + 12 * dt / 25
        return votes.mean() < 0.9

    def conflict(i, j):
        return jerseys and i in jerseys and j in jerseys and jerseys[i] != jerseys[j]

    for i, j in pairs:
        if not physical(i, j):
            stats["speed_veto"] += 1
        elif conflict(i, j):
            stats["number_veto"] += 1
        elif memory and i in memory and j in memory and memory[i] @ memory[j] < 0.5:
            stats["memory_veto"] += 1
        else:
            parent[j] = i
            following.add(i)
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    if memory and not veto_only:
        for i, z in memory.items():
            if i in following or len(tracks[i]) < 12:
                continue
            a = tracks[i][-1]
            for j, w in memory.items():
                if j in parent or len(tracks[j]) < 12:
                    continue
                b = tracks[j][0]
                dt = rows[b, 0] - rows[a, 0]
                if not 1 <= dt <= 125 or conflict(i, j):
                    continue
                sim = z @ w
                if sim < 0.78 + 0.08 * dt / 125 or not physical(i, j):
                    continue
                delta = np.linalg.norm(positions[a] - positions[b])
                if delta > 1.3 + 7 * dt / 25:
                    continue
                scale = np.mean(rows[[a, b], 4] - rows[[a, b], 2])
                displacement = np.linalg.norm(rows[a, 1:3] - rows[b, 1:3]) / scale
                if displacement > 0.4 + 0.09 * dt:
                    continue
                cost = 1 - sim + 0.12 * delta / (1.3 + 7 * dt / 25) + 0.08 * dt / 125
                incoming[j].append((cost, i))
                outgoing[i].append((cost, j))

        def unique(options):
            ranked = sorted(options)
            if len(ranked) == 1 or ranked[1][0] - ranked[0][0] > 0.06:
                return ranked[0][1]

        for i, opts in outgoing.items():
            j = unique(opts)
            if j is not None and unique(incoming[j]) == i:
                parent[j] = i
                stats["memory_links"] += 1
    result = rows.copy()
    for j, ix in tracks.items():
        while j in parent:
            j = parent[j]
        result[ix, 6] = j
    return result, dict(stats, links=len(parent), pairs=[[i, j] for j, i in parent.items()])
