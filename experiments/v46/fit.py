"""Leave one fixture out of both the hard-negative and role fits."""

import json

import joblib
import numpy as np
from prepare import manifest, root
from sklearn.ensemble import RandomForestClassifier
from train_v44 import out

from football_vision.tracking.precision_v44 import role_vectors, roles

# Reviewed goalkeeper tracks in cards.json. IDs are training labels only.
cards = json.loads((root / "cards.json").read_text())
keepers = {tuple(cards[i][:2]) for i in [45, 83, 109, 123, 203, 241]}
officials = {tuple(cards[i][:2]) for i in [21, 70, 158, 234, 244, 269, 274, 275, 276, 281]}


def samples(n):
    d = root / n
    a = dict(np.load(d / "data.npz"))
    x, f, z, _g, h = [a[k] for k in ["x", "f", "z", "g", "hits"]]
    v, keys = role_vectors(x, f, z)
    y = []

    for k, t in keys:
        label = (
            1 if (n, k) in keepers else 2 if (n, k) in officials else 0 if h[t].mean() > 0.8 else -1
        )
        y.append(label)
    y = np.array(y)
    # Retain previously annotated officials/staff from the training fixtures.
    if (out / n / "train.npz").exists():
        old = np.load(out / n / "train.npz")
        ix = old["y"] >= 2
        v = np.vstack([v, old["V"][ix]])
        y = np.r_[y, old["y"][ix]]
    return a, v[y >= 0], y[y >= 0]


def train():
    sets = {n: samples(n) for n in manifest}
    import sys

    for fold in ["full"] if "full" in sys.argv else sorted({n[:-5] for n in sets}):
        train = [s for n, s in sets.items() if n[:-5] != fold]
        a, v, y = zip(*train)
        v = np.concatenate(v)
        y = np.concatenate(y)
        w = np.minimum(20, 600 / np.maximum(np.bincount(y, minlength=4), 1))[y]
        W = np.linalg.solve((v.T * w) @ v + np.eye(v.shape[1]) * 1.5, (v.T * w) @ np.eye(4)[y])
        g, h = [np.concatenate([b[k] for b in a]) for k in ["g", "hits"]]
        rng = np.random.default_rng(46)
        idx = np.r_[np.flatnonzero(~h), rng.choice(np.flatnonzero(h), 14000, replace=False)]
        rf = RandomForestClassifier(
            n_estimators=120, max_depth=17, min_samples_leaf=2, n_jobs=4, random_state=46
        )
        rf.fit(g[idx], h[idx])
        joblib.dump((rf, W), root / (fold + ".joblib"), compress=3)
        print(fold, sum(~h), np.bincount(y), flush=True)
        for n, (b, _, _) in sets.items():
            if fold != "full" and n[:-5] != fold:
                continue
            s = roles(b["x"], b["f"], b["z"], W)
            q = rf.predict_proba(b["g"])[:, 1]
            np.savez(root / n / ("full.npz" if fold == "full" else "pred.npz"), q=q, s=s)


if __name__ == "__main__":
    train()
