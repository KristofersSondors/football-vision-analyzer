"""Repair short excursions inside a supported trajectory without changing boxes."""

import itertools
from functools import lru_cache

import numpy as np

from football_vision.tracking.observed_gap_trial import group
from football_vision.tracking.pan_repair import transport


def unit(v):
    return v / max(1e-8, np.linalg.norm(v))


def proposals(x, cam, z):
    tracks = group(x, 6)
    t = x[:, 0].astype(int)
    xy = (x[:, 1:3] + x[:, 3:5]) / 2
    h = x[:, 4] - x[:, 2]
    q = x[:, 5]
    pos = {i: n for ix in tracks.values() for n, i in enumerate(ix)}

    @lru_cache(None)
    def context(i, direction):
        ix = tracks[x[i, 6]]
        n = pos[i]
        seq = ix[max(0, n - 23) : n + 1] if direction < 0 else ix[n : n + 24]
        ids = [k for k in seq if abs(t[k] - t[i]) <= 32]
        if len(ids) < 4:
            return None
        return unit(q[ids] @ z[ids])

    for key, ix in tracks.items():
        for a, b in itertools.pairwise(ix):
            dt = int(t[b] - t[a])
            if not 2 <= dt <= 13 or min(q[a], q[b]) < 0.42:
                continue
            l = context(a, -1)
            r = context(b, 1)
            if l is None or r is None or l @ r < 0.61:
                continue
            start, stop = np.searchsorted(t, [t[a] + 1, t[b]])
            for i in range(start, stop):
                if q[i] < 0.45 or h[i] < 24:
                    continue
                A = transport(cam, t[a], t[i])
                B = transport(cam, t[i], t[b])
                if A is None or B is None:
                    continue
                alpha = (t[i] - t[a]) / dt
                center = (1 - alpha) * (A[:2] @ np.r_[xy[a], 1]) + alpha * np.linalg.solve(
                    B[:2, :2], xy[b] - B[:2, 2]
                )
                height = (1 - alpha) * h[a] * np.linalg.norm(A[0, :2]) + alpha * h[
                    b
                ] / np.linalg.norm(B[0, :2])
                if not 0.54 <= h[i] / height <= 1.38:
                    continue
                delta = center - xy[i]
                feet = delta + np.array([0, (height - h[i]) / 2])
                error = float(
                    min(np.linalg.norm(delta), np.linalg.norm(feet) + 0.035 * height) / height
                )
                if error > 0.36:
                    continue
                score = float(min(l @ z[i], r @ z[i]))
                if score < 0.44:
                    continue
                donor = tracks[x[i, 6]]
                n = pos[i]
                refs = [
                    context(donor[j], d)
                    for j, d in ((n - 1, -1), (n + 1, 1))
                    if 0 <= j < len(donor)
                ]
                alt = max((float(v @ z[i]) for v in refs if v is not None), default=None)
                margin = score - alt if alt is not None else None
                yield {
                    "a": int(a),
                    "b": int(b),
                    "i": int(i),
                    "target": int(key),
                    "source": int(x[i, 6]),
                    "dt": dt,
                    "error": error,
                    "score": score,
                    "margin": margin,
                    "confidence": float(q[i]),
                    "agreement": float(l @ r),
                    "endpoint": n == 0 or n == len(donor) - 1,
                    "peak": all(q[i] > q[j] for j in donor[max(0, n - 1) : n + 2] if j != i),
                }


def resolve(x, jobs, mode):
    if mode in ("supported", "tile", "run"):
        return repair(x, jobs, mode)
    y = x.copy()
    accepted = []
    busy = set()
    for job in sorted(jobs, key=lambda r: r["score"] - r["error"], reverse=True):
        i = job["i"]
        a = job["a"]
        b = job["b"]
        if i in busy or a in busy or b in busy:
            continue
        if job["confidence"] < 0.62 or job["error"] > 0.24 or job["score"] < 0.60:
            continue
        if not job["endpoint"] and mode == "ends":
            continue
        margin = job["margin"]
        if margin is None:
            if mode != "fragments" or job["score"] < 0.72 or job["error"] > 0.16:
                continue
        elif margin < 0.15 and (
            mode == "ends"
            or not job["peak"]
            or margin < 0.0
            or job["dt"] > 5
            or job["error"] > 0.18
        ):
            continue
        if any(
            k["i"] == i
            and k["target"] != job["target"]
            and k["score"] - k["error"] >= job["score"] - job["error"] - 0.1
            for k in jobs
        ):
            continue
        if np.any((x[:, 0] == x[i, 0]) & (y[:, 6] == job["target"])):
            continue
        y[i, 6] = job["target"]
        accepted.append(job)
        busy.update([i, a, b])
    return y, accepted


def repair(x, jobs, mode):
    """Transfer only isolated observations or a coherent leading run.

    Split the displaced track to avoid a speculative join across the hole.
    """
    from football_vision.detection.rfdetr import _tile_bounds

    bounds = _tile_bounds(frame_width=1280, frame_height=720, rows=2, columns=3, overlap_ratio=0.15)

    def clipped(i):
        return any(
            abs(x[i, k + 1] - v) < 1.5
            for rect in bounds
            for k, v in enumerate(rect)
            if v not in (0, 720, 1280)
        )

    y = x.copy()
    tracks = group(x, 6)
    used = set()
    accepted = []
    fresh = int(x[:, 6].max()) + 1
    for j in sorted(jobs, key=lambda r: r["score"] - r["error"], reverse=True):
        a, b, i = j["a"], j["b"], j["i"]
        source, target = j["source"], j["target"]
        if target in used or j["confidence"] < 0.62 or j["error"] > 0.2:
            continue
        donor = tracks[source]
        margin = j["margin"]
        ids = [i]
        strong = margin is not None and margin > 0.25 and j["score"] > 0.65 and j["dt"] <= 3
        tiny = (
            margin is None
            and len(donor) <= 3
            and j["dt"] <= 3
            and j["agreement"] > 0.85
            and j["score"] > 0.60
            and j["endpoint"]
        )
        partial = (
            mode != "supported"
            and clipped(i)
            and j["peak"]
            and j["dt"] <= 4
            and j["score"] > 0.65
            and j["agreement"] > 0.8
            and j["error"] < 0.16
            and margin is not None
            and margin > -0.1
            and max(x[a, 5], x[b, 5]) < j["confidence"]
        )
        if not (strong or tiny or partial):
            if mode != "run" or i != donor[0] or not 3 <= j["dt"] <= 8 or j["score"] < 0.72:
                continue
            block = [
                r
                for r in jobs
                if r["a"] == a
                and r["source"] == source
                and r["error"] < 0.14
                and r["confidence"] > 0.75
            ]
            ids = sorted(r["i"] for r in block)
            if (
                len(ids) != j["dt"] - 1
                or ids != donor[: len(ids)]
                or not any(clipped(k) for k in ids)
            ):
                continue
        if any(
            r["i"] in ids
            and r["target"] != target
            and r["score"] - r["error"] >= j["score"] - j["error"] - 0.1
            for r in jobs
        ):
            continue
        # A leading run may coexist with a distant repair later on the same path.
        if source in used and not (
            mode == "run"
            and len(ids) > 1
            and ids[0] == donor[0]
            and np.all(y[ids, 6] == source)
            and all(
                x[r["a"], 0] - x[b, 0] > 32
                for r in accepted
                if source in (r["source"], r["target"])
            )
        ):
            continue
        y[ids, 6] = target
        if ids[0] != donor[0] and ids[-1] != donor[-1]:
            y[donor[donor.index(ids[-1]) + 1 :], 6] = fresh
            fresh += 1
        used.update((source, target))
        accepted.append({**j, "rows": list(map(int, ids))})
    return y, accepted
