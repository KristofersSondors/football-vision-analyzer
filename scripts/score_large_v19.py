"""Evaluate different sets of detections using CLEAR assignments, not row offsets."""

import itertools
import json
from collections import Counter

import numpy as np
from audit_switches_v14 import match
from infer_large_v19 import CLIPS, OUT, ROOT, sha

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.tracking.observed_gap_trial import group


def transitions(rows, idx):
    # Every transition between successive annotated observations on a track.
    # Row indices cannot be compared between detectors.
    owner = {int(idx[t, j]): int(j + 1) for t, j in zip(*np.where(idx >= 0))}
    conflicts = []
    persistent = []
    for tid, ix in group(rows, 6).items():
        matched = [i for i in ix if i in owner]
        people = [owner[i] for i in matched]
        for n, (a, b) in enumerate(itertools.pairwise(matched)):
            if owner[a] == owner[b]:
                continue
            event = [int(rows[a, 0]), int(rows[b, 0]), owner[a], owner[b], int(tid)]
            conflicts.append(event)

            def stable(x, k):
                return x.count(k) >= 3 and x.count(k) > len(x) / 2

            if stable(people[max(n - 11, 0) : n + 1], owner[a]) and stable(
                people[n + 1 : n + 13], owner[b]
            ):
                persistent.append(event)
    return {"transitions": conflicts, "persistent": persistent}


def compare_events(old, new):
    # Tolerate a small timing shift, but never reuse a matched baseline transition.
    candidates = []
    for i, (a, b, p, q, _) in enumerate(new):
        for j, (c, d, u, v, _) in enumerate(old):
            if (p, q) == (u, v) and max(abs(a - c), abs(b - d)) <= 5:
                candidates.append((abs(a - c) + abs(b - d), i, j))
    used = set()
    covered = set()
    for _, i, j in sorted(candidates):
        if i not in covered and j not in used:
            used.add(j)
            covered.add(i)
    return {
        "shared": len(covered),
        "new": [e for i, e in enumerate(new) if i not in covered],
        "removed": [e for j, e in enumerate(old) if j not in used],
    }


def link_audit(rows, idx, origin):
    # Check all new trajectory edges since the pre-linking player-rescue stage.
    assert np.array_equal(origin[:, :6], rows[:, :6])
    owner = {idx[t, j]: int(j + 1) for t, j in zip(*np.where(idx >= 0))}
    old = {(a, b) for ix in group(origin, 6).values() for a, b in itertools.pairwise(ix)}
    added = []

    def vote(ix):
        counts = Counter(owner[i] for i in ix if i in owner)
        if counts:
            k, n = counts.most_common(1)[0]
            if n >= 3 and n > sum(counts.values()) / 2:
                return k

    for ix in group(rows, 6).values():
        for n, (a, b) in enumerate(itertools.pairwise(ix)):
            if (a, b) in old:
                continue
            added.append(
                [
                    int(rows[a, 0]),
                    int(rows[b, 0]),
                    owner.get(a),
                    owner.get(b),
                    vote(ix[max(0, n - 11) : n + 1]),
                    vote(ix[n + 1 : n + 13]),
                ]
            )

    def counts(k):
        return dict(
            Counter(
                "unknown" if None in z[k : k + 2] else "agree" if z[k] == z[k + 1] else "conflict"
                for z in added
            )
        )

    return {"links": added, "direct": counts(2), "window": counts(4)}


def evaluate(m):
    base = ROOT / "crossing-repair-v16"
    saved = json.loads((base / "selected-baseline.json").read_text())["clips"][m]
    assert sha(base / f"{m}-direction-pred.npy") == saved["sha256"]
    gt = np.load(ROOT / "observed-gap-20261216" / f"{m}-base.npz")["gt"].reshape(3000, 22, 6)
    assert np.all(gt[:, :, 0] == np.arange(3000)[:, None]) and np.all(
        gt[:, :, 5] == np.arange(1, 23)
    )
    truth = {f: [(int(r[5]), r[1:5].tolist()) for r in batch] for f, batch in enumerate(gt)}
    result = {}
    for name, p in [("small", base), ("large", OUT)]:
        path = p / f"{m}-direction-pred.npy"
        x = np.load(path)
        assert np.isfinite(x).all() and set(x[:, 0]) <= set(range(3000))
        records = [
            Detection(
                str(i),
                int(f),
                f / 25,
                "player",
                float(conf),
                BoundingBox(l, t, r, b),
                track_id=int(tid),
            )
            for i, (f, l, t, r, b, conf, tid) in enumerate(x)
        ]
        metrics = evaluate_identities(
            records, truth, list(truth), trackeval_root=ROOT.parent / "dependencies/TrackEval"
        )
        metrics["precision"] = metrics["CLR_TP"] / (metrics["CLR_TP"] + metrics["CLR_FP"])
        metrics["recall"] = metrics["CLR_TP"] / 66000
        if name == "small":
            assert (
                metrics["IDSW"] == saved["switches"] and metrics["precision"] == saved["precision"]
            )
            origin = np.load(ROOT / "player-rescue-v1" / f"{m}-reid-pred.npy")
        else:
            origin = np.load(OUT / f"{m}-refined.npz")["rows"]
        ids, idx, _ = match(gt[:, :, 1:5], x)
        assert int((idx >= 0).sum()) == metrics["CLR_TP"]
        assert (
            sum(int(np.count_nonzero(np.diff(col[col >= 0]))) for col in ids.T) == metrics["IDSW"]
        )
        result[name] = dict(
            metrics=metrics, sha256=sha(path), **transitions(x, idx), **link_audit(x, idx, origin)
        )
        print(
            m,
            name,
            {k: metrics[k] for k in ("IDSW", "precision", "CLR_FN", "CLR_FP", "IDF1", "HOTA")},
            result[name]["direct"],
            result[name]["window"],
            flush=True,
        )
    for k in ("transitions", "persistent"):
        comp = compare_events(result["small"][k], result["large"][k])
        result[k] = comp
        print(m, k, comp["shared"], len(comp["new"]), len(comp["removed"]), flush=True)
    (OUT / f"{m}-scores.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    for m in CLIPS:
        evaluate(m)
