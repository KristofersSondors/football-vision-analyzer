"""Generate all predictions before loading the annotations for scoring."""

import hashlib
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.tracking import football_reid as trial
from football_vision.tracking.observed_gap_trial import group, iou


def main(m):
    if m not in ("118575", "132831"):
        raise ValueError(m)
    root = Path("outputs/player-tracking")
    base = root / "observed-gap-20261216"
    prior = root / "edge-refinement-v1"
    v11 = root / "gap-assignment-v1"
    v12 = root / "football-reid-v12"
    out = root / "football-reid-v13"
    out.mkdir(exist_ok=True)
    control = np.load(prior / f"{m}-cautious-pred.npy")
    source = np.load(base / f"{m}-combined-pred.npy")
    colors = np.load(root / "recovery-evidence-v1" / f"{m}-features.npy")
    lookup = {tuple(r[:6]): c for r, c in zip(source, colors)}
    aligned = np.array([lookup[tuple(r[:6])] for r in control])
    ref = np.load(v11 / f"{m}-moving-pred.npy")
    data = np.load(v12 / f"{m}-features.npz")
    report = json.loads((out / "training.json").read_text())
    path = out / "hard-projection.npy"
    assert report["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert data["model"].item() == report["encoder"]
    assert data["digest"].item() == hashlib.sha256(ref.tobytes()).hexdigest()
    assert set(report["training"]) == {"117092", "118576", "128058"}
    learned = trial.project(data["vec"], np.load(path))
    from football_vision.tracking import hard_reid

    v11rows = ref
    ref = np.load(v12 / f"{m}-incremental-pred.npy")
    assert np.array_equal(ref[:, :6], v11rows[:, :6])
    runs = {"incremental": (ref, {})}
    initial = v12 / "football-projection.npy"
    assert hashlib.sha256(initial.read_bytes()).hexdigest() == report["initial"]
    old = trial.project(data["vec"], np.load(initial))
    for prefix, z in [("prior", old), ("hard", learned)]:
        features = dict(zip(data["idx"], z))
        for mode in ("standard", "broad", "distinct", "active", "short"):
            runs[prefix + "_" + mode] = trial.connect(ref, aligned, features, mode)
        runs[prefix + "_recover"] = trial.recover(ref, features)
        runs[prefix + "_cross"] = hard_reid.repair(ref, features)
        runs[prefix + "_cautious"] = hard_reid.repair(ref, features, 0.2)
    runs["delta"] = trial.incremental(ref, runs["hard_active"][0], runs["prior_active"][0])
    for name, (x, stats) in runs.items():
        assert np.array_equal(control[:, :6], x[:, :6])
        assert len(set(zip(x[:, 0], x[:, 6]))) == len(x)
        np.save(out / f"{m}-{name}-pred.npy", x)
    paths = [Path(__file__), Path(trial.__file__), Path(hard_reid.__file__)]
    (out / f"{m}-hashes.json").write_text(
        json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, indent=2)
    )
    truth = {i: [] for i in range(3000)}
    for f, l, t, r, d, j in np.load(base / f"{m}-base.npz")["gt"]:
        truth[int(f)].append((int(j), [l, t, r, d]))
    boxes = [np.array([[f, *box] for _, box in v]) for f, v in truth.items()]
    tracks = group(control, 6)

    def majority(index, tail):
        ids = tracks[int(control[index, 6])]
        k = np.searchsorted(ids, index)
        votes = Counter()
        for i in ids[max(0, k - 11) : k + 1] if tail else ids[k : k + 12]:
            r = control[i]
            f = int(r[0])
            scores = iou(r[1:5], boxes[f])
            if scores.max(initial=0) >= 0.5:
                votes[truth[f][scores.argmax()][0]] += 1
        if votes:
            who, n = votes.most_common(1)[0]
            if n >= 3 and n > sum(votes.values()) / 2:
                return who

    prev = json.loads((v12 / f"{m}-scores.json").read_text())

    def edges(r):
        return {(i, j) for ix in group(r, 6).values() for i, j in itertools.pairwise(ix)}

    original = edges(control)
    result = {}
    for name, (x, counts) in runs.items():
        audit = Counter()
        new = Counter()
        baseline = set(map(tuple, prev["incremental"]["changes"]["joins"]))
        counts["joins"] = sorted(edges(x) - original)
        if name == "incremental":
            assert set(counts["joins"]) == set(map(tuple, prev[name]["changes"]["joins"]))
        for a, b in counts.get("joins", []):
            i, j = majority(a, True), majority(b, False)
            if (a, b) not in baseline:
                new["unclear" if i is None or j is None else "agree" if i == j else "disagree"] += 1
            audit["unclear" if i is None or j is None else "agree" if i == j else "disagree"] += 1
        counts["audit"] = dict(audit)
        counts["added_audit"] = dict(new)
        counts["edits"] = int(np.sum(x[:, 6] != ref[:, 6]))
        rows = [
            Detection(
                str(i),
                int(f),
                f / 25,
                "player",
                float(conf),
                BoundingBox(l, t, r, d),
                track_id=int(tid),
            )
            for i, (f, l, t, r, d, conf, tid) in enumerate(x)
        ]
        metrics = evaluate_identities(
            rows, truth, list(truth), trackeval_root=Path("outputs/dependencies/TrackEval")
        )
        metrics["precision"] = metrics["CLR_TP"] / (metrics["CLR_TP"] + metrics["CLR_FP"])
        fields = ["CLR_FN", "CLR_FP", "IDSW", "precision", "IDF1", "HOTA"]
        if name == "incremental":
            assert all(np.isclose(metrics[k], prev[name][k]) for k in fields)
        result[name] = dict(metrics, changes=counts)
        print(
            m,
            name,
            {k: v for k, v in counts.items() if k not in ("joins", "changes")},
            [metrics[k] for k in fields],
            flush=True,
        )
        (out / f"{m}-scores.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
