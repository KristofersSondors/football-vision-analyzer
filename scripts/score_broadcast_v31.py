import csv
import json
from collections import Counter

import numpy as np
from audit_switches_v23 import match
from broadcast_v31 import base, sha
from score_groups_v17 import edges
from score_large_v19 import ROOT, BoundingBox, Detection, evaluate_identities, transitions


def score(d):
    p = base / "holdout-v30" / d.name
    label = p / "gt.txt"
    assert sha(label) == json.loads((p / "plan.json").read_text())["labels_sha256"]
    data = np.loadtxt(label, delimiter=",")
    data = data[data[:, 6] > 0]
    players = sorted(set(map(int, data[:, 1])))
    n = int(data[:, 0].max())
    gt = np.zeros((n, len(players), 4))
    truth = {t: [] for t in range(n)}
    for frame, player, l, t, w, h, *_ in data:
        f = int(frame) - 1
        j = players.index(int(player))
        gt[f, j] = [l, t, l + w, t + h]
        truth[f].append((j + 1, gt[f, j].tolist()))
    for batch in truth.values():
        batch.sort()
    ref = np.load(next((p / "jump").glob("*pred.npy")))
    old = edges(ref)
    cam = json.loads((d / "camera.json").read_text())
    assert len(cam) == n
    residual = np.array([v["pan"] for v in cam if v["pan"]])
    stats = {
        "frames": n,
        "boundaries": sum(v["boundary"] for v in cam),
        "motion_frames": len(residual),
        "full_px_displacement_before_after": (2 * np.median(residual, axis=0)).tolist(),
    }
    roles = np.load(d / "classes.npy")
    stats["class_counts"] = dict(Counter(roles.tolist()))
    for mode in ("baseline", "boundary", "motion", "roles", "fragments"):
        ix = np.arange(len(ref)) if mode == "baseline" else np.load(d / (mode + "-indices.npy"))
        x = ref[ix]
        if mode != "baseline":
            assert np.array_equal(x, np.load(d / (mode + ".npy")))
        new = {(ix[i], ix[j]) for i, j in edges(x)} - old
        assert not new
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
            for i, (f, l, t, r, b, c, tid) in enumerate(x)
        ]
        m = evaluate_identities(
            records, truth, list(truth), trackeval_root=ROOT.parent / "dependencies/TrackEval"
        )
        ids, idx, _ = match(gt, x)
        assert (idx >= 0).sum() == m["CLR_TP"]
        events = transitions(x, idx)
        if mode == "baseline":
            original = events
            original_ids = ids
            prior = json.loads((p / "results.json").read_text())["scores"]["jump"]
            assert all(prior[k] == m[k] for k in ("IDSW", "CLR_TP", "CLR_FP", "CLR_FN", "IDF1"))
        added = {
            k: sorted(set(map(tuple, v)) - set(map(tuple, original[k]))) for k, v in events.items()
        }
        stats[mode] = {
            "added": added,
            "lost": np.argwhere((original_ids >= 0) & (ids < 0)).tolist(),
            "removed_roles": dict(Counter(roles[np.setdiff1d(np.arange(len(ref)), ix)].tolist())),
        }
        row = dict(
            clip=d.name,
            stage=mode,
            precision=m["CLR_TP"] / len(x),
            recall=m["CLR_TP"] / len(data),
            **{k: m[k] for k in ("CLR_TP", "CLR_FP", "CLR_FN", "IDSW", "IDF1", "HOTA")},
            new_edges=len(new),
            conflicts=len(events["transitions"]),
            persistent=len(events["persistent"]),
            new_conflicts=len(added["transitions"]),
            lost=len(stats[mode]["lost"]),
        )
        print(*row.values(), flush=True)
        yield row
    (d / "audit.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    root = base / "broadcast-v31"
    rows = [r for d in sorted(root.glob("v_I*")) for r in score(d)]
    assert len(rows) == 10
    with (root / "scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
