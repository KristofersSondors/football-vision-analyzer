"""Evaluate the frozen unanimous filter against v43 on the fifth broadcast."""

import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from eval_precision_v44 import evaluate
from train_v44 import base, inputs, out, sha

from football_vision.tracking import pitch_roles, precision_v44

root = base / "validation-v45"
dev = out / "consensus"


def files():
    return [
        Path("src/football_vision/tracking/precision_v44.py"),
        *sorted(Path("scripts").glob("*v44.py")),
        Path(__file__),
        *sorted(out.glob("v_*.joblib")),
        *[p.with_suffix(".npy") for p in sorted(out.glob("v_*.joblib"))],
        out / "final.joblib",
        out / "final.npy",
        base / "holdout-v45/protocol.json",
        root / "predict_v45.py",
    ]


def lock():
    rec = {
        "mode": "guarded",
        "source": "v_2QhNRucNC7E_c017",
        "hashes": {str(f): sha(f) for f in files()},
    }
    path = out / "consensus.json"
    if path.exists():
        assert json.loads(path.read_text()) == rec
    elif sys.argv[1] == "lock":
        path.write_text(json.dumps(rec, indent=2))
    else:
        raise RuntimeError("missing lock")


def fifth():
    name = "v_2QhNRucNC7E_c017"
    d = root / name
    p = base / "holdout-v45" / name
    assert sha(d / "run.npy") == json.loads((root / "predictions.json").read_text())[name]["run"]
    c = json.loads((base / "broadcast-v45" / name / "camera.json").read_text())
    x = np.load(d / "run.npy")
    data = np.load(d / "features.npz")
    assert np.array_equal(data["x"][:, :6], x[:, :6])
    f = pitch_roles.extract(x, c, lambda i: cv2.imread(str(p / f"{i + 1:06}.jpg")))
    np.save(d / "turf.npy", f)
    ix, _, _ = pitch_roles.select(x, f, "visibility")
    yield d, p, x, c, f, data["z"], ix


def predict(holdout):
    lock()
    cv2.setNumThreads(3)
    rf = joblib.load(out / "final.joblib")
    W = np.load(out / "final.npy")
    folder = root / "consensus" if holdout else dev
    rec = {}
    for d, p, x, c, f, z, ix in fifth() if holdout else inputs():
        dest = folder / d.name
        dest.mkdir(exist_ok=True, parents=True)
        x = x[ix]
        f = f[ix]
        feats = precision_v44.geometry(x, f)
        reason = np.full(len(x), "keep", dtype="<U12")
        votes = np.zeros(len(x), int)
        for file in sorted(out.glob("*.joblib")):
            rf = joblib.load(file)
            W = np.load(file.with_suffix(".npy"))
            scores = precision_v44.roles(x, f, z[ix], W)
            quality = rf.predict_proba(feats)[:, 1]
            _, why = precision_v44.select(x, feats, quality, scores, "guarded")
            votes += why != "keep"
            reason[why != "keep"] = why[why != "keep"]
        assert len(list(out.glob("*.joblib"))) == 5
        keep = np.flatnonzero(votes < 5)
        reason[keep] = "keep"
        np.save(dest / "votes.npy", votes)
        for key, val in [
            ("v43", x),
            ("v44", x[keep]),
            ("guarded", keep),
            ("reason", reason),
            ("quality", quality),
            ("scores", scores),
        ]:
            np.save(dest / (key + ".npy"), val)
        print(d.name, len(x), len(keep), flush=True)
        rec[d.name] = {"guarded": sha(dest / "guarded.npy")}
    (folder / "predictions.json").write_text(json.dumps(rec, indent=2))
    (folder / "snapshots.json").write_text(
        json.dumps(
            {n: {k: sha(folder / n / (k + ".npy")) for k in ("v43", "v44")} for n in rec}, indent=2
        )
    )


def score(holdout):
    lock()
    folder = root / "consensus" if holdout else dev

    def source():
        for n, s in json.loads((folder / "snapshots.json").read_text()).items():
            assert all(sha(folder / n / (k + ".npy")) == v for k, v in s.items())
            p = base / "holdout-v45" / n
            c = base / "broadcast-v45" / n / "camera.json"
            if not holdout:
                from predict_v44 import clips

                yield from clips()
                return
            yield folder / n, p, np.load(folder / n / "v43.npy"), json.loads(c.read_text())

    evaluate(folder, source, 1 if holdout else 8)


if __name__ == "__main__":
    lock()
    if sys.argv[1] == "predict":
        predict(True)
    if sys.argv[1] == "score":
        score(True)
    if sys.argv[1] == "refit":
        predict(False)
        score(False)
