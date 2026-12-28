"""Apply the saved v44 and v46 stages on identical held-out trajectories."""

import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from audit_switches_v23 import match
from eval_pan_v36 import labels
from eval_precision_v44 import evaluate
from filter46 import select
from setup47 import base, d, lock, n, o, p, sha, v, w

from football_vision.tracking import pitch_roles, precision_v44

dest = w / n
out = w / "comparison"
folder = out / n
camfile = base / "broadcast-v47" / n / "camera.json"


def predict():
    lock()
    cv2.setNumThreads(3)
    folder.mkdir(exist_ok=True, parents=True)
    cam = json.loads(camfile.read_text())
    assert len(cam) == 750
    assert sha(dest / "run.npy") == json.loads((w / "predictions.json").read_text())[n]["run"]
    x = np.load(dest / "run.npy")
    data = np.load(dest / "features.npz")
    assert np.array_equal(data["x"][:, :6], x[:, :6])
    f = pitch_roles.extract(x, cam, lambda i: cv2.imread(str(p / f"{i + 1:06}.jpg")))
    ix, _, _ = pitch_roles.select(x, f, "visibility")
    x, f, z = x[ix], f[ix], data["z"][ix]
    geom = precision_v44.geometry(x, f)
    votes = np.zeros(len(x), int)
    for model in sorted(v.glob("*.joblib")):
        rf = joblib.load(model)
        scores = precision_v44.roles(x, f, z, np.load(model.with_suffix(".npy")))
        quality = rf.predict_proba(geom)[:, 1]
        _, reason = precision_v44.select(x, geom, quality, scores, "guarded")
        votes += reason != "keep"
    mask = votes < 5
    x, f, z = x[mask], f[mask], z[mask]
    rf, W = joblib.load(o / "full.joblib")
    g = precision_v44.geometry(x, f)
    keep, roles = select(x, g, z, rf.predict_proba(g)[:, 1], precision_v44.roles(x, f, z, W))
    for k, val in [("v44", x), ("v46", keep), ("tracks", x[keep])]:
        np.save(folder / (k + ".npy"), val)
    (folder / "roles.json").write_text(json.dumps(roles, indent=2))
    (out / "predictions.json").write_text(json.dumps({n: {"v46": sha(folder / "v46.npy")}}))
    record = {
        str(q): sha(q)
        for q in [
            folder / "v44.npy",
            folder / "v46.npy",
            folder / "tracks.npy",
            folder / "roles.json",
            camfile,
            Path(__file__),
            d / "protocol.json",
            p / "gt.txt",
        ]
    }
    (out / "sealed.json").write_text(json.dumps(record, indent=2))
    print(len(x), len(keep), flush=True)


def score():
    lock()
    for q, h in json.loads((out / "sealed.json").read_text()).items():
        assert sha(Path(q)) == h
    x = np.load(folder / "v44.npy")
    keep = np.load(folder / "v46.npy")
    assert np.array_equal(x[keep], np.load(folder / "tracks.npy"))
    evaluate(out, lambda: iter([(folder, p, x, json.loads(camfile.read_text()))]), 1)
    gt = labels(p, 750)
    _, idx, _ = match(gt, x)
    _, new, _ = match(gt, x[keep])
    hit = np.zeros(len(x), bool)
    hit[idx[idx >= 0]] = True
    assert hit.sum() == (idx >= 0).sum()
    dropped = np.ones(len(x), bool)
    dropped[keep] = False
    table = []
    roles = json.loads((folder / "roles.json").read_text())
    for k in np.unique(x[dropped, 6]):
        rows = (x[:, 6] == k) & dropped
        table.append(
            [int(k), int(rows.sum()), int((rows & hit).sum()), roles.get(str(int(k)), "partial")]
        )
    (out / "removed.json").write_text(json.dumps(table, indent=2))
    print("removed", table[:15])
    a = json.loads((d / "SNGS-033/Labels-GameState.json").read_text())
    ids = np.unique(np.loadtxt(p / "gt.txt", delimiter=",")[:, 1])
    for key in sorted({b["track_id"] for b in a["annotations"] if b["category_id"] == 2}):
        col = list(ids).index(key)
        print(
            "goalkeeper",
            key,
            int(gt[:, col].any(axis=1).sum()),
            int((idx[:, col] >= 0).sum()),
            int((new[:, col] >= 0).sum()),
        )
    print((out / "results.csv").read_text())


if __name__ == "__main__":
    if sys.argv[1] == "predict":
        predict()
    elif sys.argv[1] == "score":
        score()
