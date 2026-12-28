import csv
import itertools
import json
import sys

import cv2
import numpy as np
from audit_switches_v23 import match
from broadcast_v31 import base, sha
from score_large_v19 import (
    ROOT,
    BoundingBox,
    Detection,
    evaluate_identities,
    link_audit,
    transitions,
)

from football_vision.tracking.global_identity import graph, optimize
from football_vision.tracking.long_pan import guarded, kits, proposals
from football_vision.tracking.micro_return import candidates, redirect, restore
from football_vision.tracking.pan_repair import repair

out = base / "pan-v37"
raw = base / "holdout-v37"


def inputs():
    for name in json.loads((raw / "protocol.json").read_text())["clips"]:
        d = base / "broadcast-v37" / name
        p = raw / name
        cam = json.loads((d / "camera.json").read_text())
        n = int((p / "seqinfo.ini").read_text().split("seqLength=")[1].splitlines()[0])
        assert len(cam) == n
        for model in ["small", "coco", "v19", "v21"]:
            blocks = [np.load(p / model / f"{name}-{start}.npz") for start in range(0, n, 100)]
            assert np.array_equal(np.concatenate([v["frames"] for v in blocks]), np.arange(n))
            assert len({v["weight"].item() for v in blocks}) == 1
        yield d, p, cam


def predict():
    cv2.setNumThreads(3)
    saved = {}
    for d, p, cam in inputs():
        dest = out / d.name
        dest.mkdir(exist_ok=True, parents=True)
        x = np.load(d / "fragments.npy")
        x33 = repair(x, cam, "guarded")
        colors = kits(x33, lambda t, p=p: cv2.imread(str(p / f"{t + 1:06}.jpg")))
        x34 = guarded(x33, proposals(x33, cam, colors))
        split = redirect(x34, cam)
        x35 = restore(split, candidates(split, cam), 0.30, 0.70)
        x36 = optimize(x35, graph(x35, cam), 0.37, 15, 0.68, True, True, True, support=3)
        saved[d.name] = {}
        for key, y in [("v35", x35), ("v36", x36)]:
            assert np.array_equal(x[:, :6], y[:, :6])
            assert len(set(zip(y[:, 0], y[:, 6]))) == len(y)
            path = dest / (key + ".npy")
            np.save(path, y)
            saved[d.name][key] = sha(path)
        print(d.name, len(cam), len(x), flush=True)
    (out / "predictions.json").write_text(json.dumps(saved, indent=2))


def labels(p, n):
    file = p / "gt.txt"
    assert sha(file) == json.loads((p / "plan.json").read_text())["labels_sha256"]
    data = np.loadtxt(file, delimiter=",")
    a = data[data[:, 6] > 0]
    gt = np.zeros((n, len(set(a[:, 1])), 4))
    gt[a[:, 0].astype(int) - 1, np.unique(a[:, 1], return_inverse=True)[1]] = a[:, 2:6]
    gt[:, :, 2:] += gt[:, :, :2]
    return gt


def movement(cam):
    speed = np.array([2 * r["pan"][0] if r["pan"] else 0 for r in cam])
    zoom = np.array(
        [
            abs(np.linalg.norm(np.array(r["transform"])[0, :2]) - 1) if r["transform"] else 0
            for r in cam
        ]
    )
    return speed, zoom


def switches(ids):
    for j, col in enumerate(ids.T):
        for a, b in itertools.pairwise(np.flatnonzero(col >= 0)):
            if col[a] != col[b]:
                yield int(a), int(b), j


def evaluate():
    rows = []
    saved = json.loads((out / "predictions.json").read_text())
    for name, models in saved.items():
        for key, h in models.items():
            assert sha(out / name / (key + ".npy")) == h
    for d, p, cam in inputs():
        dest = out / d.name
        variants = {k: np.load(dest / (k + ".npy")) for k in ("v35", "v36")}
        x = variants["v35"]
        gt = labels(p, len(cam))
        truth = {
            f: [(j + 1, box.tolist()) for j, box in enumerate(batch) if box.any()]
            for f, batch in enumerate(gt)
        }
        speed, zoom = movement(cam)
        audit = {}
        for k, y in variants.items():
            records = [
                Detection(
                    str(i),
                    int(f),
                    f / 25,
                    "player",
                    float(c),
                    BoundingBox(l, t, r, b),
                    track_id=int(tid),
                )
                for i, (f, l, t, r, b, c, tid) in enumerate(y)
            ]
            m = evaluate_identities(
                records, truth, list(truth), trackeval_root=ROOT.parent / "dependencies/TrackEval"
            )
            ids, idx, _ = match(gt, y)
            ev = transitions(y, idx)
            sw = set(switches(ids))
            assert len(sw) == m["IDSW"] and (idx >= 0).sum() == m["CLR_TP"]
            if k == "v35":
                old = ev
                original = sw
                initial = idx
            a = link_audit(y, idx, x)
            a["fixed"] = link_audit(y, initial, x)
            a["new"] = {
                key: sorted({tuple(z[:4]) for z in v} - {tuple(z[:4]) for z in old[key]})
                for key, v in ev.items()
            }
            a["removed_switches"] = sorted(original - sw)
            a["added_switches"] = sorted(sw - original)
            audit[k] = a
            row = dict(
                clip=d.name,
                mode=k,
                **{j: m[j] for j in ("IDSW", "IDF1", "HOTA", "CLR_TP", "CLR_FP", "CLR_FN")},
                precision=m["CLR_TP"] / len(y),
                recall=m["CLR_TP"] / (m["CLR_TP"] + m["CLR_FN"]),
                IDTP=m["IDTP"],
                IDFN=m["IDFN"],
                IDFP=m["IDFP"],
                pan=int(sum(speed[b] >= 4 for _, b, _ in sw)),
                zoom=int(sum(zoom[b] >= 0.002 for _, b, _ in sw)),
                lost=int(((initial >= 0) & (idx < 0)).sum()),
                changed=int((idx != initial).sum()),
                added=len(sw - original),
                edges=len(a["links"]),
                new_conflicts=sum(map(len, a["new"].values())),
            )
            rows.append(row)
            print(
                d.name[-3:],
                k,
                m["IDSW"],
                round(m["IDF1"], 4),
                a["direct"],
                a["window"],
                row["new_conflicts"],
                row["changed"],
                row["added"],
                flush=True,
            )
        (dest / "audit.json").write_text(json.dumps(audit, indent=2))
    with (out / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    {"predict": predict, "score": evaluate}[sys.argv[1]]()
