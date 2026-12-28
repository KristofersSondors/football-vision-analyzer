"""Post-scoring closed-set retrieval among matched detections, independent of track IDs."""

import json

import numpy as np
import torch
from audit_switches_v23 import match
from eval_pan_v36 import labels
from features_reid_v38 import out, sha, tests
from train_reid_v38 import retrieval


def check():
    torch.set_num_threads(3)
    report = json.loads((out / "training.json").read_text())
    assert sha(out / "projection.npy") == report["sha256"]
    W = torch.from_numpy(np.load(out / "projection.npy"))
    rows = {}
    for d, p, x, cam in tests():
        gt = labels(p, len(cam))
        _, idx, _ = match(gt, x)
        f, k = np.where(idx >= 0)
        ids = idx[f, k]
        a = x[ids].copy()
        a[:, 6] = k
        assert (a[:, 0] == f).all()
        z = torch.from_numpy(np.load(out / d.name / "features.npz")["z"][ids])
        rows[d.name] = {
            mode: retrieval(a, vec)
            for mode, vec in [("osnet", z), ("v38", torch.nn.functional.normalize(z @ W))]
        }
        print(d.name, [(r["queries"], r["rank1"]) for r in rows[d.name].values()], flush=True)
    (out / "retrieval.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    check()
