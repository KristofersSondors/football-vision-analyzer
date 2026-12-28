"""Fit roles and box quality excluding the evaluated fixture, then fit final models."""

import json

import cv2
import numpy as np
from audit_switches_v23 import match
from eval_pan_v36 import labels
from features_v43 import base, clips, sha
from features_v43 import out as old

from football_vision.tracking.precision_v44 import geometry, role_vectors, roles

out = base / "pitch-v44"


def inputs():
    rec = json.loads((old / "candidate.json").read_text())
    for d, p, x, c in clips():
        assert sha(d / "v43.npy") == rec[d.name]["sha256"]
        ix = np.load(d / "visibility.npy")
        assert np.array_equal(x[ix], np.load(d / "v43.npy"))
        src = base / ("validation-v42" if d.name.startswith("v_dw") else "reid-v38/results")
        data = np.load(src / d.name / "features.npz")
        assert np.array_equal(data["x"][:, :6], x[:, :6])
        yield out / d.name, p, x, c, np.load(d / "features.npy"), data["z"], ix


def manual():
    # Track annotations reviewed on two crops per track. The rest are left unlabeled.
    result = {}
    for name, ids in [
        (
            "extra",
            {
                2: [1, 8, 10, 14, 15, 16, 17, 18, 24, 25, 30, 32, 72],
                3: [0, 2, 3, 4, 5, 6, 7, 9, 11, 13, 19, 21, 22, 23, 26, 27, 28, 29, 31]
                + [i for i in range(33, 101) if i != 72],
            },
        ),
        (
            "reference",
            {2: [0, 3, 28, 39, 41, 52, 61, 78, 80, 82, 85, 94, 96, 97, 101], 3: [47, 69, 79]},
        ),
        ("keepers", {1: [15, 94]}),
    ]:
        rows = json.loads((out / (name + ".json")).read_text())
        for label, idx in ids.items():
            for i in idx:
                n, k, _ = rows[i]
                result[n, k] = label
    return result


def train():
    cv2.setNumThreads(2)
    annotations = manual()
    sets = {}
    for d, p, x, c, f, z, ix in inputs():
        d.mkdir(exist_ok=True)
        feat = geometry(x[ix], f[ix])
        _, idx, _ = match(labels(p, len(c)), x[ix])
        hits = np.zeros(len(ix), bool)
        hits[idx[idx >= 0]] = True
        assert np.array_equal(hits, np.load(out / (d.name + ".npy")))
        rows = np.zeros(len(x), bool)
        rows[ix] = hits
        V, K = role_vectors(x, f, z)
        classes = np.array(
            [annotations.get((d.name, k), 0 if rows[seg].mean() > 0.85 else -1) for k, seg in K]
        )
        print(d.name, np.bincount(classes + 1), flush=True)
        sets[d.name] = (feat, hits, V[classes >= 0], classes[classes >= 0])
        np.savez(
            d / "train.npz", features=feat, hits=hits, V=V[classes >= 0], y=classes[classes >= 0]
        )
    for excluded in sorted({k[:-5] for k in sets}) + ["final"]:
        selected = [v for k, v in sets.items() if k[:-5] != excluded]
        feat, hits, V, y = [np.concatenate(col) for col in zip(*selected)]
        weights = np.minimum(15, 500 / np.maximum(np.bincount(y, minlength=4), 1))[y]
        W = np.linalg.solve(
            (V.T * weights) @ V + np.eye(V.shape[1]) * 1.5, (V.T * weights) @ np.eye(4)[y]
        )
        np.save(out / (excluded + ".npy"), W)
        rng = np.random.default_rng(44)
        idx = np.r_[np.flatnonzero(~hits), rng.choice(np.flatnonzero(hits), 12000, replace=False)]
        import joblib
        from sklearn.ensemble import RandomForestClassifier

        rf = RandomForestClassifier(
            n_estimators=100, max_depth=16, min_samples_leaf=3, n_jobs=3, random_state=44
        )
        rf.fit(feat[idx], hits[idx])
        joblib.dump(rf, out / (excluded + ".joblib"), compress=3)
        print(excluded, "fit", np.bincount(y), flush=True)
        for n, s in sets.items():
            if n[:-5] != excluded:
                continue
            votes = rf.predict_proba(s[0])[:, 1]
            np.save(out / n / "quality.npy", votes)
    for d, p, x, c, f, z, ix in inputs():
        np.save(d / "scores.npy", roles(x[ix], f[ix], z[ix], np.load(out / (d.name[:-5] + ".npy"))))


if __name__ == "__main__":
    train()
