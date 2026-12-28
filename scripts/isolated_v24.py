"""Offline second-pass NMS for two tracks crossing inside a short gap."""

import json

import numpy as np
from audit_switches_v23 import CLIPS, ROOT, group, iou, match
from fusion_v20 import score
from infer_large_v19 import sha
from score_large_v19 import compare_events, link_audit

BASE = ROOT / "selected-484"
OUT = ROOT / "occlusion-v24b"


def suppressed(raw, nms):
    # Reconsider a discarded detection only if a higher-ranked box suppressed it.
    if not len(nms):
        return raw[:0]
    kept = {tuple(r[:6]) for r in nms}
    candidates = np.asarray([r for r in raw if r[5] >= 0.15 and tuple(r[:6]) not in kept])
    if not len(candidates):
        return raw[:0]
    overlap = iou(candidates[:, 1:5], nms[:, 1:5])
    return candidates[((overlap > 0.4) & (nms[None, :, 5] >= candidates[:, None, 5])).any(1)]


def proposals(x, raw, nms):
    tracks = group(x, 6)
    frames = group(x, 0)
    ts = x[:, 0].astype(int)

    # Predict a box without using the current frame.
    def predict(ix, n, t):
        left = ix[max(0, n - 5) : n]
        j = n + int(ts[ix[n]] == t)
        right = ix[j : j + 5]
        if len(left) < 3 or len(right) < 3:
            return None
        a, b = ts[left[-1]], ts[right[0]]
        if b - a > 16 or a - ts[left[-3]] > 5 or ts[right[2]] - b > 5:
            return None

        def fit(ids, at):
            dt = ts[ids] - at
            keep = abs(dt) <= 8
            v = dt[keep]
            y = x[np.asarray(ids)[keep], 1:5]
            z = v - v.mean()
            return y.mean(0) - v.mean() * (z @ y) / (z @ z)

        return (fit(left, a) * (b - t) + fit(right, b) * (t - a)) / (b - a)

    gaps = {}
    for k, ix in tracks.items():
        for n in np.flatnonzero((np.diff(ts[ix]) > 1) & (np.diff(ts[ix]) <= 16)) + 1:
            for t in range(ts[ix[n - 1]] + 1, ts[ix[n]]):
                p = predict(ix, n, t)
                if p is not None:
                    gaps.setdefault(t, []).append((k, p))
    pos = {r: j for ix in tracks.values() for j, r in enumerate(ix)}
    rr, nn = group(raw, 0), group(nms, 0)
    for t, holes in gaps.items():
        ids = frames[t]
        if not ids:
            continue
        obs = x[ids, 1:5]
        pool = suppressed(raw[rr[t]], nms[nn[t]])
        if not len(pool):
            continue
        ov = iou(pool[:, 1:5], obs)
        winner = ov.argmax(1)
        for k, p in holes:
            fit = iou(p[None], pool[:, 1:5])[0]
            prev = iou(p[None], obs)[0]
            for i in np.flatnonzero((fit > 0.45) & (fit > prev.max() + 0.025)):
                j = winner[i]
                if not 0.25 < ov[i, j] < 0.78:
                    continue
                idx = ids[j]
                q = predict(tracks[x[idx, 6]], pos[idx], t)
                if q is None:
                    continue
                a, b = iou(q[None], np.array([obs[j], pool[i, 1:5]]))[0]
                if a < 0.45 or b >= a:
                    continue
                margin = min(fit[i] - prev.max(), a - b)
                yield (
                    float(fit[i] + a + margin + pool[i, 5] * 0.2),
                    int(k),
                    pool[i],
                    idx,
                    float(fit[i]),
                    float(a),
                    float(margin),
                    float(ov[i, j]),
                )


def apply(x, candidates, confidence, fit, margin, limit):
    y = x.copy()
    extra = []
    used = set()
    for _, k, row, idx, f, g, d, o in sorted(candidates, key=lambda v: -v[0]):
        if row[5] < confidence or min(f, g) < fit or d < margin or o > limit:
            continue
        if idx in used or (row[0], k) in used:
            continue
        if any(r[0] == row[0] and iou(row[None, 1:5], r[None, 1:5])[0, 0] > 0.4 for r in extra):
            continue
        used.update([idx, (row[0], k)])
        extra.append(np.r_[row[:6], k])
    if extra:
        y = np.vstack([y, extra])
        y = y[y[:, 0].argsort(kind="stable")]
    assert len(set(zip(y[:, 0], y[:, 6]))) == len(y)
    return y


def confirm(x, y, choices):
    frames = group(y, 0)
    tracks = group(x, 6)
    result = []
    for proposal in choices:
        _, k, row, i, *_ = proposal
        t = int(row[0])
        boxes = y[frames[t]]
        if len(boxes) < 2:
            continue
        z = iou(np.array([row[1:5], x[i, 1:5]]), boxes[:, 1:5])
        a, b = z.argmax(1)
        if (
            a == b
            or min(z[0, a], z[1, b]) < 0.6
            or min(z[0, a] - z[0, b], z[1, b] - z[1, a]) < 0.10
        ):
            continue

        def stable(track, other, t=t):
            side = x[tracks[track]]
            for sign in (-1, 1):
                ids = side[(sign * (side[:, 0] - t) > 0) & (sign * (side[:, 0] - t) <= 16)]
                count = 0
                for r in ids:
                    candidates = y[frames[int(r[0])]]
                    if not len(candidates):
                        continue
                    overlaps = iou(r[None, 1:5], candidates[:, 1:5])[0]
                    j = overlaps.argmax()
                    if overlaps[j] >= 0.6 and candidates[j, 6] == other:
                        count += 1
                if count < 3:
                    return False
            return True

        if stable(k, boxes[a, 6]) and stable(x[i, 6], boxes[b, 6]):
            result.append(proposal)
    return result


def evaluate(m):
    path = BASE / f"{m}-clean-pred.npy"
    assert (
        sha(path) == json.loads((BASE / "selected-baseline.json").read_text())["clips"][m]["sha256"]
    )
    x = np.load(path)
    data = np.load(ROOT / "observed-gap-20261216" / f"{m}-base.npz")
    choices = list(proposals(x, data["raw"], data["nms"]))
    print(m, len(choices), flush=True)
    runs = {"reference": x}
    for mode, cfg in [
        ("strict", (0.45, 0.6, 0.1, 0.60)),
        ("balanced", (0.3, 0.55, 0.06, 0.65)),
        ("open", (0.15, 0.45, 0.025, 0.75)),
    ]:
        runs[mode] = apply(x, choices, *cfg)
    confirmed = []
    for folder in ("football-large-v19", "hard-large-v21"):
        file = ROOT / folder / f"{m}-direction-pred.npy"
        assert (
            sha(file)
            == json.loads((file.parent / f"{m}-scores.json").read_text())["large"]["sha256"]
        )
        confirmed.append(confirm(x, np.load(file), choices))
    agreed = [r for r in confirmed[0] if id(r) in {id(q) for q in confirmed[1]}]
    runs["supported"] = apply(x, confirmed[0] + confirmed[1], 0.3, 0.55, 0.06, 0.65)
    runs["dual"] = apply(x, agreed, 0.3, 0.55, 0.06, 0.65)
    runs["conservative"] = apply(x, confirmed[0] + confirmed[1], 0.6, 0.65, 0.15, 0.55)
    runs["motion"] = apply(x, choices, 0.7, 0.7, 0.2, 0.55)
    # Require consistent motion and distinct positions outside the overlap.
    tracks = group(x, 6)

    def isolated(item):
        _, k, row, i, *_ = item
        t = row[0]
        if x[i, 5] < 0.55:
            return False
        for sign in (-1, 1):
            sides = []
            for track in (k, x[i, 6]):
                r = x[tracks[track]]
                dt = sign * (r[:, 0] - t)
                side = r[(dt > 0) & (dt <= 12)]
                if len(side) < 8 or np.median(side[:, 5]) < 0.6:
                    return False
                sides.append(side)
            _, a, b = np.intersect1d(sides[0][:, 0], sides[1][:, 0], return_indices=True)
            z = iou(sides[0][a, 1:5], sides[1][b, 1:5]).diagonal()
            if (z < 0.2).sum() < 3:
                return False
        return True

    runs = {
        "reference": x,
        "isolated": apply(x, list(filter(isolated, choices)), 0.5, 0.6, 0.1, 0.6),
        "verified": apply(
            x, list(filter(isolated, confirmed[0] + confirmed[1])), 0.55, 0.6, 0.1, 0.6
        ),
        "consensus": apply(x, agreed, 0.65, 0.65, 0.15, 0.55),
    }
    gt = data["gt"].reshape(3000, 22, 6)
    results = {}
    for name, y in runs.items():
        np.save(OUT / f"{m}-{name}.npy", y)
        metrics, tr, _ = score(y, gt)
        if name == "reference":
            old = tr
            assert (
                metrics["IDSW"]
                == json.loads((BASE / f"{m}-scores.json").read_text())["clean"]["IDSW"]
            )
        _, idx, _ = match(gt[:, :, 1:5], y)
        origin = y.copy()
        slots = set(zip(x[:, 0], x[:, 6]))
        added = np.array([(t, k) not in slots for t, k in zip(y[:, 0], y[:, 6])])
        assert np.array_equal(y[~added], x)
        origin[added, 6] = np.arange(added.sum()) + x[:, 6].max() + 1
        audit = link_audit(y, idx, origin)
        delta = {k: compare_events(old[k], tr[k]) for k in old}
        results[name] = dict(metrics=metrics, added=y[added].tolist(), delta=delta, **audit)
        print(
            m,
            name,
            metrics["IDSW"],
            metrics["precision"],
            metrics["CLR_FN"],
            metrics["CLR_FP"],
            audit["direct"],
            audit["window"],
            len(delta["transitions"]["new"]),
            flush=True,
        )
        (OUT / f"{m}-scores.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for m in CLIPS[::-1]:
        evaluate(m)
