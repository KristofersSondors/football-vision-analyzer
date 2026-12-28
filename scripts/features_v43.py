import json

import cv2
import numpy as np
from temporary_v41 import out as prior
from temporary_v41 import sha, sources

from football_vision.tracking.pitch_roles import extract

base = prior.parent
out = base / "pitch-v43"


def clips():
    rec = json.loads((prior / "candidate.json").read_text())
    for d, p, _, cam in sources():
        f = prior / d.name / "run.npy"
        assert sha(f) == rec[d.name]["sha256"]
        yield out / d.name, p, np.load(f), cam
    v = base / "validation-v42"
    for n, r in json.loads((v / "predictions.json").read_text()).items():
        f = v / n / "run.npy"
        assert sha(f) == r["run"]
        yield (
            out / n,
            base / "holdout-v42" / n,
            np.load(f),
            json.loads((base / "broadcast-v42" / n / "camera.json").read_text()),
        )


if __name__ == "__main__":
    cv2.setNumThreads(3)
    for d, p, x, cam in clips():
        d.mkdir(exist_ok=True)
        file = d / "features.npy"
        if not file.exists():
            feat = extract(x, cam, lambda i, p=p: cv2.imread(str(p / f"{i + 1:06}.jpg")))
            np.save(file, feat)
            print(d.name, len(x), np.isfinite(feat[:, 1]).sum(), flush=True)
