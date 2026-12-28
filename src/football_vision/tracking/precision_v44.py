"""Prediction-only role and duplicate filtering. Never interpolate a removed observation."""

import numpy as np

from football_vision.detection.rfdetr import _tile_bounds
from football_vision.tracking.observed_gap_trial import group


def geometry(x, f):
    l, u, r, b = x[:, 1:5].T
    w = r - l
    h = b - u
    q = x[:, 5]
    seam = np.zeros((len(x), 4), bool)
    for tile in _tile_bounds(
        frame_width=1280, frame_height=720, rows=2, columns=3, overlap_ratio=0.15
    ):
        for j, v in enumerate(tile):
            if v not in (0, 720, 1280):
                seam[:, j] |= abs(x[:, 1 + j] - v) < 1.5
    # A tall player and an overlapping leg crop can have low IoU but nearly
    # complete smaller-box coverage. Preserve evidence of both quantities.
    a = w * h
    frame = np.zeros((len(x), 8))
    for ix in group(x, 0).values():
        ix = np.asarray(ix)
        boxes = x[ix, 1:5]
        inter = np.maximum(
            0,
            np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
            - np.maximum(boxes[:, None, :2], boxes[None, :, :2]),
        ).prod(2)
        np.fill_diagonal(inter, 0)
        large = a[ix][None, :] > a[ix, None] * 1.3
        coverage = inter / a[ix, None]
        iou = inter / (a[ix, None] + a[ix] - inter)
        near = np.abs(b[ix, None] - b[ix]) < 65
        valid = (q[ix] > 0.65) & (~seam[ix].any(1)) & (h[ix] > 36)
        heights = np.percentile(h[ix][valid], 60) if valid.any() else 70.0
        local = np.array(
            [np.median(h[ix][mask]) if mask.sum() >= 3 else heights for mask in near & valid]
        )
        frame[ix] = np.stack(
            [
                (coverage * large).max(1),
                iou.max(1),
                (iou * (q[ix][None, :] > q[ix, None])).max(1),
                (coverage * (a[ix][None, :] > 2 * a[ix, None])).max(1),
                h[ix] / local,
                w[ix] / local,
                local,
                coverage.max(1),
            ],
            axis=1,
        )
    raw = np.nan_to_num(
        np.c_[
            frame, seam.any(1), seam[:, [0, 2]].any(1), seam[:, [1, 3]].any(1), h, w, w / h, q, f
        ],
        nan=-1.0,
        posinf=10.0,
        neginf=-1.0,
    )
    result = np.empty((len(x), raw.shape[1] * 2 + 6))
    for ix in group(x, 6).values():
        v = raw[ix]
        result[ix] = np.c_[
            v,
            np.broadcast_to(np.median(v, axis=0), v.shape),
            np.tile(
                [
                    len(ix),
                    np.mean(v[:, 8]),
                    np.mean(v[:, 0] > 0.6),
                    np.max(v[:, 4]),
                    np.mean(q[ix]),
                    np.max(q[ix]),
                ],
                (len(ix), 1),
            ),
        ]
    return result.astype("float32")


def role_vectors(x, f, z):
    # Aggregate several observations for each training or inference example.
    vectors = []
    keys = []
    for k, ix in group(x, 6).items():
        for block in np.array_split(ix, max(1, len(ix) // 12)):
            vec = z[block].mean(0)
            vec /= max(np.linalg.norm(vec), 1e-8)
            context = np.nan_to_num(f[block], nan=0.0)
            color = np.median(context[:, 4:11], axis=0)
            pos = np.clip(np.median(context[:, 1]), -1, 1)
            vectors.append(np.r_[vec, color * 0.18, pos * 0.15, 1.0])
            keys.append((int(k), block))
    return np.array(vectors), keys


def roles(x, f, z, W):
    vectors, keys = role_vectors(x, f, z)
    scores = np.zeros((len(x), 4))
    for v, (_, ix) in zip(vectors @ W, keys):
        scores[ix] = v
    return scores


def select(x, feat, quality, scores, mode="guarded"):
    """Require model and geometry agreement. Preserve every interior edge."""
    if mode not in ("duplicate", "partial", "guarded", "safe", "broad"):
        raise ValueError(mode)
    coverage, _, _, nested, ratio = feat[:, :5].T
    seam = feat[:, 8] > 0
    margin = scores[:, 2:].max(1) - scores[:, :2].max(1)
    duplicate = (
        (coverage > 0.78) & (quality < 0.04) & ((nested > 0.75) | (ratio < 0.48) | (margin > -0.38))
    )
    partial = seam & (quality < 0.035) & ((ratio < 0.52) | (feat[:, 5] < 0.15) | (margin > -0.35))
    bad = duplicate.copy()
    if mode != "duplicate":
        bad |= partial
    if mode == "safe":
        bad &= quality < 0.02
    if mode == "broad":
        bad |= (quality < 0.055) & ((margin > -0.25) | (nested > 0.8))
    keep = np.ones(len(x), bool)
    reason = np.full(len(x), "keep", dtype="<U12")
    for ix in group(x, 6).values():
        v = np.asarray(ix)
        if (
            mode not in ("duplicate", "partial")
            and len(ix) >= 8
            # Officiating and sideline predictions must persist, and
            # box quality must independently reject the track.
            and np.median(margin[v]) > 0.2
            and np.quantile(quality[v], 0.90) < 0.18
            and max(quality[v]) < 0.35
            and (mode == "broad" or np.mean(seam[v]) < 0.3 or np.median(margin[v]) > 0.6)
        ):
            keep[v] = False
            reason[v] = "role"
            continue
        for seq in (ix, ix[::-1]):
            for i in seq:
                if not bad[i]:
                    break
                keep[i] = False
                reason[i] = "duplicate" if duplicate[i] else "partial"
    return np.flatnonzero(keep), reason
