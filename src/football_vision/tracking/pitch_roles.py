"""Camera-stabilized turf segmentation and track-level role evidence."""

import itertools

import cv2
import numpy as np

from football_vision.tracking.observed_gap_trial import group


def turf(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, s, v = cv2.split(hsv)
    ok = (s > 40) & (v > 35) & (hue >= 28) & (hue <= 84)
    h, w = ok.shape
    region = ok[h // 3 :]
    if region.mean() < 0.22:
        return None
    peak = np.bincount(hue[h // 3 :][region]).argmax()
    grass = ((abs(hue.astype(int) - peak) <= 12) & (s >= 30) & (v > 30)).astype("uint8")
    clean = cv2.morphologyEx(grass, cv2.MORPH_OPEN, np.ones((4, 4), "uint8"))
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, np.ones((11, 19), "uint8"))
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) < 0.22 * h * w:
        return None
    mask = np.zeros_like(clean)
    cv2.drawContours(mask, [biggest], -1, 1, -1)
    return mask, grass


def stabilize(raw, cam, last):
    if raw is None:
        return None
    if last is None or cam["transform"] is None:
        return raw.astype("float32")
    A = np.asarray(cam["transform"])
    history = cv2.warpAffine(last, A, raw.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
    if np.mean(abs(history - raw)) > 0.18:
        return raw.astype("float32")
    return 0.55 * raw + 0.45 * history


def extract(x, cam, read):
    frames = group(x, 0)
    prev = None
    features = np.full((len(x), 14), np.nan)
    for f, info in enumerate(cam):
        img = read(f)
        small = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
        result = turf(small)
        prev = stabilize(None if result is None else result[0], info, prev)
        if prev is None:
            continue
        mask = prev >= 0.5

        def signed(m):
            return cv2.distanceTransform(m.astype("uint8"), cv2.DIST_L2, 3) - cv2.distanceTransform(
                (1 - m).astype("uint8"), cv2.DIST_L2, 3
            )

        dist = signed(mask)
        raw = signed(result[0])
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for i in frames.get(f, []):
            l, u, r, b = x[i, 1:5]
            h = b - u
            w = r - l
            a = int(np.clip((l + r) / 4, 0, 639))
            y = int(np.clip(b / 2, 0, 359))
            rad = max(3, int(h * 0.24))
            part = result[1][max(0, y - rad) : y + rad, max(0, a - rad) : a + rad]
            crop = hsv[int(u + 0.18 * h) : int(u + 0.48 * h), int(l + 0.23 * w) : int(l + 0.77 * w)]
            shorts = hsv[
                int(u + 0.48 * h) : int(u + 0.64 * h), int(l + 0.25 * w) : int(l + 0.75 * w)
            ]
            if not crop.size or not shorts.size:
                continue
            H, S, V = cv2.split(crop)
            features[i] = [
                2 * raw[y, a] / h,
                2 * dist[y, a] / h,
                part.mean(),
                (prev[y, a]),
                (V < 85).mean(),
                ((H >= 82) & (H <= 102) & (S > 75) & (V > 105)).mean(),
                (((H < 10) | (H > 168)) & (S > 90)).mean(),
                ((H >= 18) & (H < 35) & (S > 110) & (V > 125)).mean(),
                ((H > 102) & (H < 137) & (S > 80)).mean(),
                ((S < 60) & (V > 155)).mean(),
                (shorts[:, :, 2] < 90).mean(),
                np.median(V),
                np.median(S),
                np.nan,
            ]
    for ix in group(x, 6).values():
        for i, j in itertools.pairwise(ix):
            f = int(x[j, 0])
            A = cam[f]["transform"]
            if A is not None and f - x[i, 0] == 1:
                p = (x[[i, j], 1:3] + x[[i, j], 3:5]) / 4
                features[j, 13] = (
                    2 * np.linalg.norm(np.asarray(A) @ np.r_[p[0], 1] - p[1]) / (x[j, 4] - x[j, 2])
                )
    return features


def select(x, features, mode="combined"):
    """Estimate kit and role per track. Only trim ends, never splice tracks."""
    if mode not in ("pitch", "camera", "combined", "strict", "wide", "visibility"):
        raise ValueError(mode)
    f = features
    depth = f[:, 0] if mode == "pitch" else f[:, 1]
    # Infer the two prevalent shirt colours from full-size on-field crops.
    h = x[:, 4] - x[:, 2]
    interior = (depth > 0.55) & (x[:, 5] > 0.7) & (h > 32)
    palette = np.flatnonzero(
        np.sum(f[interior, 6:10] > 0.30, axis=0) > max(12, interior.sum() * 0.075)
    )
    teams = palette[np.argsort(np.sum(f[interior, 6:10][:, palette] > 0.3, axis=0))[-2:]]
    roles = np.full(len(x), "unknown", dtype="<U16")
    drop = np.zeros(len(x), bool)
    # Position relative to the field players helps protect goalkeepers.
    central = np.zeros(len(x), bool)
    for ix in group(x, 0).values():
        ix = np.array(ix)
        players = ix[interior[ix] & np.any(f[ix, 6:10][:, teams] > 0.25, axis=1)]
        if len(players) >= 6:
            lo, hi = np.percentile(x[players, 1], [10, 90])
            central[ix] = (x[ix, 1] > lo) & (x[ix, 1] < hi)
    for ids in group(x, 6).values():
        ix = np.array(ids)
        valid = ix[np.isfinite(depth[ix])]
        if len(valid) < 3:
            continue
        obs = f[valid]
        speed = obs[:, 13]
        speed = speed[np.isfinite(speed)]
        stationary = len(speed) >= 3 and np.median(speed) < 0.045
        dist = depth[valid]
        grass = np.median(obs[:, 2])
        dark, cyan, red, yellow, _blue, _white, shorts, value, sat = np.median(obs[:, 4:13], axis=0)
        team = np.any(obs[:, 6:10][:, teams] > 0.25, axis=1)
        role = "player" if team.mean() > 0.45 else "unknown"
        sustained = len(valid) >= 15 and len(valid) >= 0.9 * len(ix)
        if sustained and np.median(dist) > 0.4 and team.mean() < 0.12:
            official = (
                dark > 0.60 or cyan > 0.36 or (sat < 52 and value > 100 and 3 not in teams)
            ) and shorts > 0.47
            # A dark uniform can be distinguished from both light and red kits.
            distinct_black = (
                set(teams) == {0, 3}
                and dark > 0.48
                and shorts > 0.58
                and len(valid) >= 40
                and value < 90
            )
            if (official and central[valid].mean() > 0.42) or distinct_black:
                role = "official"
            elif central[valid].mean() < 0.18:
                role = "keeper_candidate"
        high_vis = (red > 0.45 and 0 not in teams) or (yellow > 0.45 and 1 not in teams)
        if (stationary or high_vis) and np.quantile(dist, 0.90) < 0.14 and grass < 0.60:
            role = "sideline"
        if (
            sustained
            and stationary
            and np.quantile(dist, 0.90) < 0.22
            and sat > 145
            and value > 150
            and grass < 0.78
        ):
            role = "sideline"
        # High visibility clothing can overlap the green hue of the turf.
        # Require persistent camera-relative stillness near the outer edge.
        if (
            mode == "visibility"
            and sustained
            and stationary
            and value > 155
            and sat > 145
            and np.median(dist) < 0.13
            and np.quantile(dist, 0.90) < 0.5
            and np.median(x[valid, 4] - x[valid, 2]) < 55
            and np.median(x[valid, 4]) < 360
        ):
            role = "sideline"
            drop[ix] = True
        roles[ix] = role
        if mode == "pitch":
            bad = (dist < -0.16) & (obs[:, 2] < 0.32)
        else:
            bad = (dist < -0.12) & (obs[:, 3] < 0.25) & (obs[:, 2] < 0.38)
        if mode not in ("pitch", "camera"):
            if role in ("player", "keeper_candidate") and np.median(dist) > 0.4:
                continue
            if (
                role == "sideline"
                and mode != "strict"
                and sustained
                and stationary
                and np.quantile(dist, 0.98) < 0.30
                and (team.mean() < 0.20 or sat > 155 or np.median(dist) < -0.10)
            ):
                drop[ix] = True
                continue
            if role == "official" and (mode != "strict" or cyan > 0.4 or dark > 0.72):
                drop[ix] = True
                continue
            if role == "sideline" and (
                mode in ("wide", "visibility") or team.mean() < 0.2 or np.median(dist) < -0.08
            ):
                bad |= (dist < 0.16) & (obs[:, 2] < 0.68)
        if mode == "strict":
            bad &= dist < -0.08
        # Evidence missing from a frame cannot justify removing it.
        rejected = set(valid[bad])
        for seq in (ix, ix[::-1]):
            for i in seq:
                if i not in rejected:
                    break
                drop[i] = True
    return np.flatnonzero(~drop), roles, teams
