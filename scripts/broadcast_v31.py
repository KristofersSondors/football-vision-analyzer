import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from football_vision.tracking.broadcast import measure, select

base = Path("outputs/research")
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def process(p):
    d = base / "broadcast-v31" / p.name
    d.mkdir(parents=True, exist_ok=True)
    src = next((p / "jump").glob("*pred.npy"))
    assert sha(src) == json.loads((p / "predictions.json").read_text())["jump"]["sha256"]
    x = np.load(src)
    n = int((p / "seqinfo.ini").read_text().split("seqLength=")[1].splitlines()[0])
    f = d / "features.npy"
    if not f.exists() or "refresh" in sys.argv:
        features, stats = measure(x, (cv2.imread(str(p / f"{i:06}.jpg")) for i in range(1, n + 1)))
        (d / "camera.json").write_text(json.dumps(stats))
        np.save(f, features)
    feat = np.load(f)
    for mode in ("boundary", "motion", "roles", "fragments"):
        keep, roles = select(x, feat, mode)
        print(p.name, mode, keep.sum(), flush=True)
        np.save(d / (mode + ".npy"), x[keep])
        np.save(d / (mode + "-indices.npy"), np.flatnonzero(keep))
    np.save(d / "classes.npy", roles)


if __name__ == "__main__":
    cv2.setNumThreads(3)
    for folder in sorted((base / "holdout-v30").glob("v_I*/jump")):
        process(folder.parent)
