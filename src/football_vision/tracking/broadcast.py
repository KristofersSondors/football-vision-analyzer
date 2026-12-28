"""Offline moving-camera geometry and conservative track filtering, no labels."""

import itertools

import cv2
import numpy as np
from scipy.ndimage import median_filter

from football_vision.tracking.observed_gap_trial import group


def boundary(img):
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (29, 36, 32), (89, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 19), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    pitch = max(contours, key=cv2.contourArea)
    if cv2.contourArea(pitch) < 0.24 * w * h:
        return None
    mask.fill(0)
    cv2.drawContours(mask, [pitch], -1, 255, -1)
    valid = np.flatnonzero(mask.any(axis=0))
    if len(valid) < 0.8 * w:
        return None
    top = mask.argmax(axis=0)
    return median_filter(np.interp(np.arange(w), valid, top[valid]), size=35)


def camera(prev, gray):
    # Estimate the local pan/zoom from background features. Reject cuts and bad fits.
    if prev is None:
        return None, None
    p = cv2.goodFeaturesToTrack(prev, 500, 0.008, 8)
    if p is None or len(p) < 24:
        return None, None
    q, st, err = cv2.calcOpticalFlowPyrLK(prev, gray, p, None, winSize=(21, 21), maxLevel=3)
    ok = (st.ravel() > 0) & (err.ravel() < 22)
    a = p[ok].reshape(-1, 2)
    b = q[ok].reshape(-1, 2)
    if len(a) < 20:
        return None, None
    A, k = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2)
    if A is None or k.sum() < max(16, 0.4 * len(a)) or not 0.9 < A[0, 0] < 1.1:
        return None, None
    good = k.ravel().astype(bool)
    residual = np.linalg.norm(a @ A[:, :2].T + A[:, 2] - b, axis=1)
    return A, [
        float(np.median(np.linalg.norm(a[good] - b[good], axis=1))),
        float(np.median(residual[good])),
    ]


def projected(y, A):
    pts = np.column_stack([np.arange(len(y)), y]) @ A[:, :2].T + A[:, 2]
    return np.interp(np.arange(len(y)), pts[:, 0], pts[:, 1])


def measure(rows, images):
    frames = group(rows, 0)
    features = np.zeros((len(rows), 6))
    prev = last = None
    diagnostics = []
    for f, img in enumerate(images):
        if img is None:
            raise ValueError(f)
        small = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        A, res = camera(prev, gray)
        raw = boundary(small)
        line = raw
        if A is not None and last is not None and raw is not None:
            prior = projected(last, A)
            line = raw + 0.45 * np.clip(prior - raw, -6, 6)
        diagnostics.append(
            {
                "boundary": raw is not None,
                "pan": res,
                "transform": None if A is None else A.tolist(),
                "top": None if line is None else line[::10].tolist(),
            }
        )
        for i in frames.get(f, []):
            _, x, y, r, b, _, _ = rows[i]
            w = r - x
            h = b - y
            u = int(np.clip((x + r) / 4, 0, len(gray[0]) - 1))
            crop = img[
                max(0, int(y + 0.22 * h)) : int(y + 0.5 * h),
                max(0, int(x + 0.24 * w)) : int(x + 0.76 * w),
            ]
            dark = yellow = 0.0
            if crop.size:
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                dark = np.mean(hsv[:, :, 2] < 86)
                yellow = np.mean(cv2.inRange(hsv, (18, 120, 120), (37, 255, 255)) > 0)
            features[i] = [np.nan if z is None else (b - 2 * z[u]) / h for z in [raw, line]] + [
                dark,
                yellow,
                h,
                np.nan,
            ]
        prev, last = gray, line
    # Compare motion after subtracting camera displacement across adjacent frames.
    for ix in group(rows, 6).values():
        for i, j in itertools.pairwise(ix):
            f = int(rows[j, 0])
            A = diagnostics[f]["transform"]
            if f - rows[i, 0] != 1 or A is None:
                continue
            a, b = (rows[[i, j], 1:3] + rows[[i, j], 3:5]) / 4
            features[j, 5] = 2 * np.linalg.norm(np.array(A) @ np.r_[a, 1] - b) / features[j, 4]
    return features, diagnostics


def classify(rows, feat):
    _raw, z, dark, yellow, h, speed = feat.T
    roles = np.full(len(z), "unknown", dtype="<U16")
    for ix in group(rows, 6).values():
        vel = speed[ix]
        vel = vel[np.isfinite(vel)]
        steady = len(vel) >= 3 and np.median(vel) < 0.09
        small = np.median(h[ix]) < 44
        pos = np.median(z[ix])
        role = "unknown"
        if pos > 0.05:
            role = "referee" if np.median(dark[ix]) > 0.65 else "player"
        elif pos < -0.12 and np.median(yellow[ix]) > 0.32:
            role = "sideline"
        elif pos < -0.15 and small and steady:
            role = "spectator"
        elif pos < -0.65:
            role = "off_field"
        roles[ix] = role
    return roles


def tile_fragments(rows, width=1280, height=720):
    """Reject small tile-edge fragments only when covered by a larger detection."""
    from football_vision.detection.rfdetr import _tile_bounds

    tiles = list(
        _tile_bounds(frame_width=width, frame_height=height, rows=2, columns=3, overlap_ratio=0.15)
    )
    clipped = np.zeros(len(rows), bool)
    for k in range(4):
        for v in {t[k] for t in tiles} - {0, width if k % 2 == 0 else height}:
            clipped |= abs(rows[:, k + 1] - v) < 1.5
    bad = np.zeros(len(rows), bool)
    boxes = rows[:, 1:5]
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    for ix in group(rows, 0).values():
        for i in np.asarray(ix)[clipped[ix]]:
            other = boxes[ix]
            inter = np.prod(
                np.maximum(
                    0,
                    np.minimum(other[:, 2:], boxes[i, 2:]) - np.maximum(other[:, :2], boxes[i, :2]),
                ),
                axis=1,
            )
            bad[i] = np.any((inter > 0.80 * area[i]) & (area[ix] > 2.5 * area[i]))
    return bad


def select(rows, features, mode):
    raw, z = features[:, :2].T
    roles = classify(rows, features)
    depth = raw if mode == "boundary" else z
    bad = depth < -0.55
    if mode in ("roles", "fragments"):
        bad |= np.isin(roles, ["spectator", "sideline"]) & (depth < -0.12)
    if mode == "fragments":
        bad |= tile_fragments(rows)
    keep = np.ones(len(rows), bool)
    for ix in group(rows, 6).values():
        for seq in (ix, ix[::-1]):
            for i in seq:
                if not bad[i]:
                    break
                keep[i] = False
    return keep, roles
