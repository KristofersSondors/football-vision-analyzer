import json

import numpy as np
from eval_precision_v44 import evaluate
from filter46 import select
from prepare import Path, manifest, root, sha


def source():
    for n, m in manifest.items():
        d = root / n
        p, c = json.loads((d / "source.json").read_text())
        assert sha(Path(m["path"])) == m["sha256"]
        yield d, Path(p), np.load(m["path"]), c


def predict():
    rec = {}
    roles = {}
    for d, p, x, c in source():
        a = np.load(d / "data.npz")
        assert np.array_equal(a["x"], x)
        roles[d.name] = {}
        rec[d.name] = {}
        for mode, filename in [("crossfit", "pred"), ("refit", "full")]:
            if not (d / (filename + ".npz")).exists():
                continue
            keep, labels = select(x, a["g"], a["z"], **np.load(d / (filename + ".npz")))
            roles[d.name][mode] = labels
            file = d / (mode + ".npy")
            np.save(file, keep)
            np.save(d / (mode + "_tracks.npy"), x[keep])
            rec[d.name][mode] = sha(file)
    (root / "roles.json").write_text(json.dumps(roles, indent=2))
    (root / "predictions.json").write_text(json.dumps(rec, indent=2))


if __name__ == "__main__":
    predict()
    evaluate(root, source, 9)
