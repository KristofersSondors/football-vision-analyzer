import json

import numpy as np
from features_v43 import clips, out, sha

from football_vision.tracking.pitch_roles import select


def predict():
    saved = {}
    for d, p, x, cam in clips():
        f = np.load(d / "features.npy")
        assert len(f) == len(x)
        saved[d.name] = {}
        for mode in ("pitch", "camera", "combined", "strict", "wide", "visibility"):
            keep, roles, teams = select(x, f, mode)
            path = d / (mode + ".npy")
            np.save(path, keep)
            saved[d.name][mode] = sha(path)
            if mode == "visibility":
                np.save(d / "roles.npy", roles)
                print(
                    d.name,
                    teams,
                    len(x) - len(keep),
                    np.unique(roles, return_counts=True),
                    flush=True,
                )
    assert len(saved) == 8
    (out / "predictions.json").write_text(json.dumps(saved, indent=2))


if __name__ == "__main__":
    predict()
