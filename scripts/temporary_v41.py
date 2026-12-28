import json

import numpy as np
from crossing_v40 import out as baseline
from crossing_v40 import prior, sha, unit
from crossing_v40 import sources as previous

from football_vision.tracking.temporary_identity import proposals, resolve

out = baseline.parent / "temporary-v41"


def sources():
    receipt = json.loads((baseline / "candidate.json").read_text())
    for d, p, x, cam in previous():
        f = baseline / d.name / "guarded.npy"
        assert sha(f) == receipt[d.name]["sha256"]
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
        jobs = list(proposals(x, cam, unit(data["z"] @ W)))
        (dest / "jobs.json").write_text(json.dumps(jobs, indent=2))
        manifest[d.name] = {}
        for mode in ("ends", "peak", "fragments", "supported", "tile", "run"):
            y, log = resolve(x, jobs, mode)
            assert np.array_equal(x[:, :6], y[:, :6]) and len(set(zip(y[:, 0], y[:, 6]))) == len(y)
            target = dest / (mode + ".npy")
            np.save(target, y)
            manifest[d.name][mode] = sha(target)
            (dest / (mode + ".json")).write_text(json.dumps(log, indent=2))
            print(d.name, mode, [(r["i"], r["source"], r["target"]) for r in log], flush=True)
    assert len(manifest) == 6
    (out / "predictions.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    predict()
