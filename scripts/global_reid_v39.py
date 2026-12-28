import json

import numpy as np
from features_reid_v38 import out as prior
from features_reid_v38 import sha, tests
from predict_reid_v38 import unit

from football_vision.tracking.visual_identity import build, solve

out = prior.parent.parent / "global-v39"


def sources():
    receipt = json.loads((prior / "predictions.json").read_text())
    for d, p, x, cam in tests():
        f = prior / d.name / "v38.npy"
        assert sha(f) == receipt[d.name]["v38"]
        y = np.load(f)
        assert np.array_equal(x[:, :6], y[:, :6])
        yield d, p, y, cam


def predict():
    f = prior / "projection.npy"
    assert sha(f) == json.loads((prior / "training.json").read_text())["sha256"]
    W = np.load(f)
    manifest = {}
    for d, p, x, cam in sources():
        dest = out / d.name
        dest.mkdir(parents=True, exist_ok=True)
        data = np.load(prior / d.name / "features.npz")
        assert np.array_equal(data["x"][:, :6], x[:, :6])
        g = build(x, cam, unit(data["z"] @ W))
        manifest[d.name] = {}
        for mode in ("joint", "ends", "wide", "stable", "edge", "handoff"):
            y, added, removed = solve(x, g, mode)
            assert np.array_equal(x[:, :6], y[:, :6]) and len(set(zip(y[:, 0], y[:, 6]))) == len(y)
            target = dest / (mode + ".npy")
            np.save(target, y)
            manifest[d.name][mode] = sha(target)
            (dest / (mode + ".json")).write_text(
                json.dumps(
                    {
                        "added": added,
                        "removed": removed,
                        "options": [o for o in g[1] if o[:2] in added],
                    },
                    indent=2,
                )
            )
            print(d.name, mode, len(added), len(removed), flush=True)
    assert len(manifest) == 6
    (out / "predictions.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    predict()
