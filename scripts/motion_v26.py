"""Bidirectional motion through long gaps. Predictions never add boxes."""

import json
from collections import defaultdict

import numpy as np
import score_groups_v17 as scoring
from audit_switches_v23 import CLIPS, ROOT, group
from infer_large_v19 import sha

BASE = ROOT / "selected-480"
OUT = ROOT / "motion-v26"


def curve(p, q, v, w, dt, f):
    u = np.asarray(f)[:, None] / dt
    linear = p + u * (q - p)
    cubic = (
        (2 * u**3 - 3 * u**2 + 1) * p
        + (u**3 - 2 * u**2 + u) * dt * v
        + (-2 * u**3 + 3 * u**2) * q
        + (u**3 - u**2) * dt * w
    )
    return linear + 0.7 * (cubic - linear)


def proposals(x, colors):
    tracks = {k: np.asarray(ix) for k, ix in group(x, 6).items()}
    t = x[:, 0].astype(int)
    h = x[:, 4] - x[:, 2]
    xy = (x[:, 1:3] + x[:, 3:5]) / 2
    kit = colors[:, 1:7]

    def profile(k, start, end):
        ix = tracks[k]
        a = ix[(t[ix] < start) & (t[ix] >= start - 24)][-12:]
        b = ix[(t[ix] > end) & (t[ix] <= end + 24)][:12]
        if min(len(a), len(b)) < 6 or start - t[a[-1]] > 9 or t[b[0]] - end > 9:
            return None
        scale = np.median(h[np.r_[a, b]])

        def fit(ids, at):
            times = t[ids] - at
            u = times - times.mean()
            vel = u @ xy[ids] / (u @ u)
            p = xy[ids].mean(0) - times.mean() * vel
            error = np.median(np.linalg.norm(xy[ids] - p - times[:, None] * vel, axis=1)) / scale
            return p, vel, error

        lo, hi = t[a[-1]], t[b[0]]
        p, v, e = fit(a, lo)
        q, w, d = fit(b, hi)
        if max(e, d) > 0.105:
            return None
        drift = np.linalg.norm(q - p - (v + w) * (hi - lo) / 2) / scale
        turn = np.linalg.norm(v - w) / scale
        if drift > 0.25 + 0.035 * (hi - lo) or turn > 0.13:
            return None
        c1, c2 = np.median(kit[a], 0), np.median(kit[b], 0)
        if np.linalg.norm(c1 - c2) > 110:
            return None

        def costs(ids):
            pred = curve(p, q, v, w, hi - lo, t[ids] - lo)
            err = np.linalg.norm(xy[ids] - pred, axis=1) / scale + 0.18 * abs(
                np.log(h[ids] / scale)
            )
            color = np.linalg.norm(kit[ids] - (c1 + c2) / 2, axis=1) / 245
            return err, color

        return costs

    windows = set()
    near = defaultdict(list)
    for f, ix in group(x, 0).items():
        dist = np.linalg.norm(xy[ix, None] - xy[ix], axis=2) / np.maximum(h[ix, None], h[ix])
        for a, b in zip(*np.where(np.triu(dist < 0.65, 1))):
            near[tuple(sorted([int(x[ix[a], 6]), int(x[ix[b], 6])]))].append(f)
    for (k, l), hits in near.items():
        for run in np.split(hits, np.flatnonzero(np.diff(hits) > 8) + 1):
            if 5 <= run[-1] - run[0] <= 59:
                windows.add((k, l, int(run[0]), int(run[-1])))
    for k, ix in tracks.items():
        for j in np.flatnonzero((np.diff(t[ix]) >= 7) & (np.diff(t[ix]) <= 61)):
            a, b = ix[j : j + 2]
            lo, hi = np.searchsorted(t, [t[a] + 1, t[b]])
            guess = xy[a] + (t[lo:hi, None] - t[a]) * (xy[b] - xy[a]) / (t[b] - t[a])
            for i in lo + np.flatnonzero(np.linalg.norm(xy[lo:hi] - guess, axis=1) < 0.45 * h[a]):
                l = int(x[i, 6])
                windows.add((min(k, l), max(k, l), int(t[a] + 1), int(t[b] - 1)))
    out = []
    for k, l, start, end in sorted(windows):
        a, b = profile(k, start, end), profile(l, start, end)
        ids = np.r_[tracks[k], tracks[l]]
        ids = ids[(t[ids] >= start) & (t[ids] <= end)]
        if a is None or b is None:
            if a is None and b is None:
                continue
            donor, target, p = (k, l, b) if a is None else (l, k, a)
            if (
                len(tracks[donor]) > 5
                or len(ids) != len(tracks[donor])
                or not np.all(x[ids, 6] == donor)
            ):
                continue
            err, col = p(ids)
            if max(err) < 0.2 and col.mean() < 0.35:
                out.append(
                    (
                        "fragment",
                        float(0.5 - err.mean() - 0.45 * col.mean()),
                        start,
                        end,
                        donor,
                        target,
                        ids.tolist(),
                    )
                )
            continue
        if not len(ids):
            continue
        ea, ca = a(ids)
        eb, cb = b(ids)
        sign = np.where(x[ids, 6] == k, 1, -1)
        motion = sign * (ea - eb)
        color = sign * (ca - cb)
        error = np.where(sign == 1, eb, ea)
        keep = []
        for f in np.unique(t[ids]):
            mask = t[ids] == f
            if max(error[mask]) < 0.24 and min(motion[mask]) > 0.035 and min(color[mask]) > -0.15:
                keep.append(f)
        if not keep:
            continue
        for seg in np.split(keep, np.flatnonzero(np.diff(keep) > 2) + 1):
            mask = (t[ids] >= seg[0]) & (t[ids] <= seg[-1])
            if min(motion[mask]) < 0.02 or max(error[mask]) > 0.24:
                continue
            gain = float(motion[mask].mean() + 0.65 * np.clip(color[mask].mean(), -0.15, 0.25))
            kind = "paired" if len(set(x[ids[mask], 6])) == 2 else "gap"
            out.append((kind, gain, start, end, k, l, ids[mask].tolist()))
    return out


def repair(x, choices, threshold, kinds):
    y = x.copy()
    moves = []
    used = set()
    for kind, gain, start, end, k, l, ids in sorted(choices, key=lambda a: -a[1]):
        if kind not in kinds or gain < threshold:
            continue
        slots = {(tid, f) for tid in (k, l) for f in range(start - 12, end + 13)}
        if slots & used:
            continue
        used.update(slots)
        y[ids, 6] = np.where(x[ids, 6] == k, l, k)
        moves.append([kind, gain, start, end, k, l, ids])
    assert len(set(zip(y[:, 0], y[:, 6]))) == len(y)
    return y, {"moves": moves}


def generate(m):
    path = BASE / f"{m}-paired-pred.npy"
    assert (
        sha(path) == json.loads((BASE / "selected-baseline.json").read_text())["clips"][m]["sha256"]
    )
    x = np.load(path)
    source = np.load(ROOT / "observed-gap-20261216" / f"{m}-combined-pred.npy")
    features = np.load(ROOT / "recovery-evidence-v1" / f"{m}-features.npy")
    lookup = {tuple(r[:6]): c for r, c in zip(source, features)}
    colors = np.array([lookup[tuple(r[:6])] for r in x])
    choices = proposals(x, colors)
    (OUT / f"{m}-choices.json").write_text(json.dumps(choices))
    print(m, len(choices), flush=True)
    runs = {"direction": (x, {"moves": []})}
    for name, threshold, kinds in [
        ("fragment", 0.24, ["fragment"]),
        ("paired", 0.15, ["paired"]),
        ("strict", 0.32, ["fragment", "paired", "gap"]),
        ("balanced", 0.23, ["fragment", "paired", "gap"]),
        ("open", 0.13, ["fragment", "paired", "gap"]),
    ]:
        runs[name] = repair(x, choices, threshold, kinds)
    # Limit velocity extrapolation to a one-second crossing. Avoid taking long
    # runs from another track and competing explanations for the same path.
    limited = [r for r in choices if r[3] - r[2] < 25 and r[0] == "gap"]

    def unambiguous(r):
        return not any(
            set(q[4:6]) & set(r[4:6])
            and q[4:6] != r[4:6]
            and q[2] <= r[3]
            and r[2] <= q[3]
            and q[1] >= 0.25
            for q in limited
        )

    stable = [r for r in limited if unambiguous(r)]
    runs["second"] = repair(x, stable, 0.32, ["gap"])
    runs["stable"] = repair(x, [r for r in stable if len(r[-1]) <= 3], 0.3, ["gap"])
    runs["sustained"] = repair(x, [r for r in stable if len(r[-1]) >= 2], 0.3, ["gap"])
    # Avoid moving the first or last observations of a crossing.
    interior = []
    for r in stable:
        _, _gain, start, end, _k, _l, ids = r
        pad = max(2, int(0.15 * (end - start + 1)))
        if min(x[ids, 0]) >= start + pad and max(x[ids, 0]) <= end - pad:
            interior.append(r)
    runs["interior"] = repair(x, interior, 0.30, ["gap"])
    return runs


if __name__ == "__main__":
    scoring.OUT = OUT
    scoring.generate = generate
    for m in CLIPS[::-1]:
        scoring.main(m, reference_dir=BASE, reference_key="paired")
