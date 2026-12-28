"""Offline local interval swaps. Inputs contain no ground-truth IDs."""

import json
from collections import defaultdict

import numpy as np
import score_groups_v17 as scoring
from audit_switches_v23 import CLIPS, ROOT, group
from infer_large_v19 import sha

from football_vision.tracking.local_repair import apply_repairs

BASE = ROOT / "selected-484"
OUT = ROOT / "temporary-v25"


def propose(x, colors, short=False):
    tracks = {k: np.asarray(ix) for k, ix in group(x, 6).items()}
    t = x[:, 0].astype(int)
    h = x[:, 4] - x[:, 2]
    xy = (x[:, 1:3] + x[:, 3:5]) / 2
    # Look for crossings, including alternating detections during a dropout.
    pairs = defaultdict(set)
    for f, ix in group(x, 0).items():
        dist = np.linalg.norm(xy[ix, None] - xy[ix], axis=2) / np.maximum(h[ix, None], h[ix])
        for a, b in zip(*np.where(np.triu(dist < 0.68, 1))):
            pairs[tuple(sorted([int(x[ix[a], 6]), int(x[ix[b], 6])]))].add(f)
    for k, ix in tracks.items():
        for j in np.flatnonzero((np.diff(t[ix]) >= 2) & (np.diff(t[ix]) <= 22)):
            a, b = ix[j : j + 2]
            lo, hi = np.searchsorted(t, [t[a] + 1, t[b]])
            guess = xy[a] + (t[lo:hi, None] - t[a]) * (xy[b] - xy[a]) / (t[b] - t[a])
            for i in lo + np.flatnonzero(np.linalg.norm(xy[lo:hi] - guess, axis=1) < 0.45 * h[a]):
                pairs[tuple(sorted([k, int(x[i, 6])]))].add(t[i])
    results = []
    for (k, l), hits in pairs.items():
        for run in np.split(sorted(hits), np.flatnonzero(np.diff(sorted(hits)) > 7) + 1):
            if len(run) > 60:
                continue
            u, v = run[0], run[-1]
            # Multiple scopes allow one transient inside a longer crossing.
            scopes = [(u, v)] + ([(f, f + 4) for f in run[::4]] if v - u > 5 else [])
            if short:
                scopes = [
                    (f, f + n)
                    for f in run
                    for n in (0, 2)
                    if t[tracks[k][0]] < f < t[tracks[k][-1]]
                    and t[tracks[l][0]] < f < t[tracks[l][-1]]
                ]
            window = 5 if short else 10
            for start, end in scopes:
                predictions = []
                for tid in (k, l):
                    ix = tracks[tid]
                    ts = t[ix]
                    a = ix[(ts < start) & (ts >= start - 20)][-window:]
                    b = ix[(ts > end) & (ts <= end + 20)][:window]
                    if min(len(a), len(b)) < 4 or start - t[a[-1]] > 9 or t[b[0]] - end > 9:
                        break
                    ids = np.r_[a, b]
                    scale = np.median(h[ids])
                    time = t[ids] - start
                    vel = (time - time.mean()) @ xy[ids] / np.sum((time - time.mean()) ** 2)
                    center = xy[ids].mean(0) - time.mean() * vel
                    residual = (
                        np.linalg.norm(xy[ids] - center - time[:, None] * vel, axis=1) / scale
                    )
                    if np.median(residual) > 0.12 or np.percentile(residual, 85) > 0.23:
                        break
                    kit = np.median(colors[ids, 1:7], axis=0)
                    predictions.append((center, vel, scale, kit))
                if len(predictions) != 2:
                    continue
                ids = np.r_[tracks[k], tracks[l]]
                ids = ids[(t[ids] >= start) & (t[ids] <= end)]
                if not len(ids):
                    continue
                spatial = []
                appearance = []
                for center, vel, scale, kit in predictions:
                    spatial.append(
                        np.linalg.norm(xy[ids] - center - (t[ids] - start)[:, None] * vel, axis=1)
                        / scale
                        + 0.15 * abs(np.log(h[ids] / scale))
                    )
                    appearance.append(np.linalg.norm(colors[ids, 1:7] - kit, axis=1) / 245)
                sign = np.where(x[ids, 6] == k, 1, -1)
                motion = sign * (spatial[0] - spatial[1])
                color = sign * (appearance[0] - appearance[1])
                error = np.where(sign == 1, spatial[1], spatial[0])
                for f in np.unique(t[ids]):
                    mask = t[ids] == f
                    if error[mask].max() > 0.22 or motion[mask].min() < -0.02:
                        continue
                    gain = motion[mask].mean()
                    kit = color[mask].mean()
                    if gain < 0.04 or kit < -0.09:
                        continue
                    results.append((int(f), k, l, ids[mask].tolist(), float(gain), float(kit)))
    return results


def correct(x, proposals, threshold, weight, paired=False):
    selected = {}
    for f, k, l, ids, m, c in proposals:
        if paired and len(ids) != 2:
            continue
        gain = m + weight * np.clip(c, -0.1, 0.2)
        if gain < threshold:
            continue
        key = (k, l, f)
        if key not in selected or gain > selected[key][0]:
            selected[key] = (float(gain), ids)
    moves = []
    for k, l in sorted({(k, l) for k, l, _ in selected}):
        frames = sorted(f for a, b, f in selected if a == k and b == l)
        for seg in np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1):
            if len(seg) > 10:
                continue
            ids = [i for f in seg for i in selected[k, l, f][1]]
            left = [i for i in ids if x[i, 6] == k]
            right = [i for i in ids if x[i, 6] == l]
            if not left:
                left, right, k1, l1 = right, left, l, k
            else:
                k1, l1 = k, l
            moves.append(("swap", max(selected[k, l, f][0] for f in seg), left, l1, right, k1))
    return apply_repairs(x, moves, 0, ("swap",))


def generate(m):
    p = BASE / f"{m}-clean-pred.npy"
    assert sha(p) == json.loads((BASE / "selected-baseline.json").read_text())["clips"][m]["sha256"]
    x = np.load(p)
    source = np.load(ROOT / "observed-gap-20261216" / f"{m}-combined-pred.npy")
    features = np.load(ROOT / "recovery-evidence-v1" / f"{m}-features.npy")
    lookup = {tuple(r[:6]): c for r, c in zip(source, features)}
    colors = np.array([lookup[tuple(r[:6])] for r in x])
    proposals = propose(x, colors)
    (OUT / f"{m}-proposals.json").write_text(json.dumps(proposals))
    runs = {"direction": (x, {"moves": []})}
    for name, args in [
        ("paired", (0.12, 0.5, True)),
        ("motion", (0.22, 0)),
        ("strict", (0.3, 0.5)),
        ("kit", (0.22, 1)),
        ("open", (0.15, 0.5)),
    ]:
        runs[name] = correct(x, proposals, *args)
    extra = propose(x, colors, short=True)
    for name, threshold in [("short", 0.12), ("short_guard", 0.22)]:
        runs[name] = correct(x, proposals + extra, threshold, 0.5, True)
    return runs


if __name__ == "__main__":
    scoring.OUT = OUT
    scoring.generate = generate
    for m in CLIPS[::-1]:
        scoring.main(m, reference_dir=BASE, reference_key="clean")
