"""Compare angular calibration and conservative appearance matching."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.tracking import panorama_link as angular
from football_vision.tracking import pitch_memory as trial
from football_vision.tracking.observed_gap_trial import group, iou
from football_vision.tracking.sports_link import link


def main(m):
    if m not in ("118575", "132831"):
        raise ValueError(m)
    base = Path("outputs/player-tracking/observed-gap-20261216")
    last = base.parent / "player-rescue-v1"
    prior = base.parent / "tracklet-sports-v1"
    v6 = base.parent / "pitch-memory-v1"
    out = base.parent / "panorama-link-v1"
    out.mkdir(exist_ok=True)
    control = np.load(last / f"{m}-reid-pred.npy")
    data = np.load(prior / f"{m}-sports.npz")
    assert data["digest"].item() == hashlib.sha256(control.tobytes()).hexdigest()
    features = dict(zip(data["idx"], data["vec"]))
    bank = np.load(v6 / f"{m}-sports.npz")
    assert (
        bank["digest"].item() == data["digest"].item()
        and bank["model"].item() == data["model"].item()
    )
    position, ensemble, diag = angular.calibrate(m, control)
    np.save(out / f"{m}-approximate-xy.npy", position)
    memory = trial.gallery(control, bank, features)
    old, stats = link(control, features)
    assert np.array_equal(old, np.load(prior / f"{m}-sports-pred.npy"))
    motion = link(control)[1]["pairs"]
    extras = angular.mutual_history(control, memory, stats["pairs"]) + motion
    args = (control, features, memory, stats["pairs"], extras)
    oldpos, _ = trial.calibrate(m, control)
    full = trial.refine(control, stats["pairs"], oldpos, trial.views(m, control), memory)
    assert np.array_equal(full[0], np.load(v6 / f"{m}-full-pred.npy"))
    runs = {
        "sports": (old, stats),
        "v6": full,
        "angular": angular.reconcile(*args, position, ensemble, identity=False),
        "identity": angular.reconcile(*args),
        "combined": angular.reconcile(*args, position, ensemble),
    }
    source = np.load(base / f"{m}-combined-pred.npy")
    colors = np.load(base.parent / "recovery-evidence-v1" / f"{m}-features.npy")
    index = {tuple(r[:6]): v for r, v in zip(source, colors)}
    aligned = np.array([index[tuple(r[:6])] for r in control])
    for key, label in [("sports", "bridge"), ("combined", "complete")]:
        result, bridges = angular.bridge(runs[key][0], aligned)
        runs[label] = (result, dict(runs[key][1], bridges=bridges))
    print(diag)
    (out / f"{m}-diagnostics.json").write_text(json.dumps(diag, indent=2))
    for name, (x, counts) in runs.items():
        assert len(set(zip(x[:, 0], x[:, 6]))) == len(x)
        assert np.array_equal(x[:, :6], control[:, :6])
        np.save(out / f"{m}-{name}-pred.npy", x)
    paths = [Path(__file__), Path(trial.__file__), Path("scripts/extract_pitch_memory.py")]
    (out / f"{m}-hashes.json").write_text(
        json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, indent=2)
    )
    truth = {i: [] for i in range(3000)}
    for f, l, t, r, d, j in np.load(base / f"{m}-base.npz")["gt"]:
        truth[int(f)].append((int(j), [l, t, r, d]))
    boxes = [np.array([[f, *box] for _, box in v]) for f, v in truth.items()]
    prev = json.loads((prior / f"{m}-scores.json").read_text())
    result = {}
    for name, (x, counts) in runs.items():
        # Labels below are used only for a post-hoc check of accepted joins.
        tracks = group(control, 6)

        def majority(indices):
            votes = Counter()
            for i in indices:
                r = control[i]
                f = int(r[0])
                overlaps = iou(r[1:5], boxes[f])
                if overlaps.max(initial=0) >= 0.5:
                    votes[truth[f][overlaps.argmax()][0]] += 1
            if votes:
                who, n = votes.most_common(1)[0]
                if n >= 3 and n > sum(votes.values()) / 2:
                    return who

        audit = Counter()
        for i, j in counts.get("pairs", []):
            left = majority(tracks[i][-12:])
            right = majority(tracks[j][:12])
            audit[
                "unclear"
                if left is None or right is None
                else "agree"
                if left == right
                else "disagree"
            ] += 1
        counts["audit"] = dict(audit)
        if "bridges" in counts:
            before = runs["sports" if name == "bridge" else "combined"][0]
            prev_tracks = group(before, 6)
            checks = Counter()
            for a, j in counts["bridges"]:
                ids = prev_tracks[j]
                anchor = prev_tracks[a]
                k = np.searchsorted(anchor, ids[0])
                left = majority(anchor[max(0, k - 8) : k])
                right = majority(anchor[k : k + 8])
                for index in ids:
                    row = before[index]
                    f = int(row[0])
                    scores = iou(row[1:5], boxes[f])
                    if left is None or left != right or scores.max(initial=0) < 0.5:
                        checks["unclear"] += 1
                    else:
                        checks["agree" if truth[f][scores.argmax()][0] == left else "disagree"] += 1
            counts["bridge_frames"] = dict(checks)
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
        if name in prev:
            assert all(np.isclose(metrics[k], prev[name][k]) for k in fields)
        result[name] = dict(metrics, changes=counts)
        print(
            m,
            name,
            {k: v for k, v in counts.items() if k != "pairs"},
            [metrics[k] for k in fields],
            flush=True,
        )
        (out / f"{m}-scores.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
