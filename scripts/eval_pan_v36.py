import csv
import itertools
import json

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

out = base / "pan-v36"
out.mkdir(exist_ok=True)


def clips():
    for v in (31, 32):
        for d in sorted((base / f"broadcast-v{v}").glob("v_*")):
            p = base / ("holdout-v30" if v == 31 else "holdout-v32") / d.name
            yield d, p, np.load(d / "fragments.npy"), json.loads((d / "camera.json").read_text())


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
    for d, p, x, cam in clips():
        dest = out / d.name
        dest.mkdir(exist_ok=True)
        original_path = base / "pan-v35" / d.name / "linked.npy"
        assert (
            sha(original_path)
            == json.loads((original_path.parent.parent / "selected.json").read_text())[d.name][
                "sha256"
            ]
        )
        x = np.load(original_path)
        g = graph(x, cam)
        variants = {
            "baseline": x,
            "guarded": optimize(x, g, 0.37, 15, 0.68, True, True),
            "supported": optimize(x, g, 0.37, 15, 0.68, True, True, True, support=3),
            "bridge": optimize(x, g, 0.37, 15, 0.68, True, True, True),
            "tiles": optimize(x, g, 0.37, 15, 0.68, True),
            "stable": optimize(x, g, 0.34, 15, 0.68, True),
            "flex": optimize(x, g, 0.42, 15, 0.68, True),
            "fast": optimize(x, g),
            "strict": optimize(x, g, 0.32, 20, 0.62),
            "open": optimize(x, g, 0.48, 8, 0.42),
        }
        for k, y in variants.items():
            assert np.array_equal(x[:, :6], y[:, :6])
            assert len(set(zip(y[:, 0], y[:, 6]))) == len(y)
            np.save(dest / (k + ".npy"), y)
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
            if k == "baseline":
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
                pan=int(sum(speed[b] >= 4 for _, b, _ in sw)),
                zoom=int(sum(zoom[b] >= 0.002 for _, b, _ in sw)),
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
    evaluate()
