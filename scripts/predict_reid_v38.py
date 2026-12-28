"""Label-free tracklet stitching on hash-verified v36 predictions."""

import json

import numpy as np
from features_reid_v38 import group, out, sha, tests

from football_vision.tracking.group_paths import rewire
from football_vision.tracking.pan_repair import transport


def unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-8)


def candidates(x, cam):
    tracks = group(x, 6)
    t = x[:, 0].astype(int)
    xy = (x[:, 1:3] + x[:, 3:5]) / 2
    h = x[:, 4] - x[:, 2]
    w = x[:, 3] - x[:, 1]

    def side(i):
        return -1 if x[i, 1] < 0.5 * h[i] else 1 if x[i, 3] > 1280 - 0.5 * h[i] else 0

    def good(i):
        return x[i, 5] >= 0.55 and h[i] >= 28 and w[i] > 0.15 * h[i]

    seqs = [ix for ix in tracks.values() if len(ix) >= 6]
    for left in seqs:
        i = left[-1]
        if not good(i):
            continue
        for right in seqs:
            j = right[0]
            dt = int(t[j] - t[i])
            if not good(j) or not 1 <= dt <= 300:
                continue
            edge = side(i) != 0 and side(i) == side(j)
            if not edge and dt > 40:
                continue
            A = transport(cam, t[i], t[j])
            if A is None:
                continue
            scale = np.linalg.norm(A[0, :2])
            size = (h[i] * scale + h[j]) / 2
            ratio = abs(np.log(h[i] * scale / h[j]))
            dx, dy = abs(A[:2] @ np.r_[xy[i], 1.0] - xy[j]) / size
            if ratio > 0.29 or dy > min(0.65, 0.20 + 0.035 * dt) or dx > 0.25 + 0.092 * dt:
                continue
            geom = dx / (0.25 + 0.092 * dt) + dy + ratio
            yield int(i), int(j), float(geom), dt


def stitch(x, z, jobs, floor):
    tracks = group(x, 6)
    templates = {}
    for ix in tracks.values():
        for seq in (ix, ix[::-1]):
            ids = sorted(seq[:18], key=lambda i: -x[i, 5])[:10]
            templates[seq[0]] = unit(z[ids].mean(0))
    ranked = []
    for i, j, cost, dt in jobs:
        a, b = templates[i], templates[j]
        sim = float(a @ b)
        # Compare with players present alongside either endpoint.
        other = []
        for k, query in ((i, b), (j, a)):
            for ix in tracks.values():
                if x[ix[0], 6] == x[k, 6] or not x[ix[0], 0] <= x[k, 0] <= x[ix[-1], 0]:
                    continue
                ids = [u for u in ix if abs(x[u, 0] - x[k, 0]) <= 9]
                if len(ids) >= 4:
                    other.append(float(query @ unit(z[ids].mean(0))))
        margin = sim - max(other, default=-1)
        score = sim - 0.09 * cost
        ranked.append(
            {
                "i": i,
                "j": j,
                "gap": dt,
                "geometry": cost,
                "similarity": sim,
                "margin": margin,
                "score": score,
            }
        )
    links = {}
    for r in ranked:
        i, j = r["i"], r["j"]
        r["accept"] = False
        if r["similarity"] < floor or r["margin"] < 0.015 or r["geometry"] > 1.28:
            continue
        if any(
            s is not r and (s["i"] == i or s["j"] == j) and s["score"] >= r["score"] - 0.04
            for s in ranked
        ):
            continue
        r["accept"] = True
        links[i] = j
    return rewire(x, links)[0], ranked


def predict():
    report = json.loads((out / "training.json").read_text())
    assert sha(out / "projection.npy") == report["sha256"]
    W = np.load(out / "projection.npy")
    manifest = {}
    for d, p, x, cam in tests():
        dest = out / d.name
        data = np.load(dest / "features.npz")
        assert np.array_equal(data["x"], x)
        z = data["z"]
        jobs = list(candidates(x, cam))
        manifest[d.name] = {}
        for mode, vec, cal in [
            ("osnet", z, report["control"]),
            ("v38", unit(z @ W), report["epochs"][report["selected"] - 1]),
        ]:
            y, ranked = stitch(x, vec, jobs, cal["negative99"])
            assert np.array_equal(x[:, :6], y[:, :6]) and len(set(zip(y[:, 0], y[:, 6]))) == len(y)
            file = dest / (mode + ".npy")
            np.save(file, y)
            manifest[d.name][mode] = sha(file)
            (dest / (mode + ".json")).write_text(json.dumps(ranked, indent=2))
            print(d.name, mode, len(jobs), sum(r["accept"] for r in ranked), flush=True)
    assert len(manifest) == 6
    (out / "predictions.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    predict()
