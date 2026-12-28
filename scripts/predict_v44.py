import json

import numpy as np
from train_v44 import inputs, out, sha

from football_vision.tracking.precision_v44 import geometry, select


def clips():
    for d, p, x, c, f, z, ix in inputs():
        yield d, p, x[ix], c


def predict():
    saved = {}
    for d, p, x, c, f, z, ix in inputs():
        x = x[ix]
        feat = geometry(x, f[ix])
        quality = np.load(d / "quality.npy")
        scores = np.load(d / "scores.npy")
        saved[d.name] = {}
        for mode in ("duplicate", "partial", "safe", "broad", "guarded"):
            keep, why = select(x, feat, quality, scores, mode)
            path = d / (mode + ".npy")
            np.save(path, keep)
            saved[d.name][mode] = sha(path)
            if mode == "guarded":
                np.save(d / "reasons.npy", why)
                np.save(d / "v44.npy", x[keep])
    assert len(saved) == 8
    (out / "predictions.json").write_text(json.dumps(saved, indent=2))


if __name__ == "__main__":
    predict()
