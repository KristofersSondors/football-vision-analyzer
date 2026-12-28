"""Compare fixed detections using v7 as the control."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.tracking import line_refinement as trial
from football_vision.tracking.observed_gap_trial import group, iou


def main(m):
    if m not in ("118575", "132831"):
        raise ValueError(m)
    base = Path("outputs/player-tracking/observed-gap-20261216")
    prior = base.parent / "panorama-link-v1"
    out = base.parent / "line-refinement-v1"
    out.mkdir(exist_ok=True)
    control = np.load(prior / f"{m}-complete-pred.npy")
    source = np.load(base / f"{m}-combined-pred.npy")
    colors = np.load(base.parent / "recovery-evidence-v1" / f"{m}-features.npy")
    index = {tuple(r[:6]): v for r, v in zip(source, colors)}
    aligned = np.array([index[tuple(r[:6])] for r in control])
    position, ensemble, diag = trial.calibrate(m, control)
    np.save(out / f"{m}-approximate-xy.npy", position)
    adjacent, pairs = trial.adjacent(control, aligned, position, ensemble)
    crossed, events = trial.crossings(control, aligned)
    full, more = trial.crossings(adjacent, aligned)
    bounded, bridges = trial.contained(control, aligned, position, ensemble)
    runs = {
        "complete": (control, {}),
        "adjacent": (adjacent, {"pairs": pairs}),
        "crossings": (crossed, {"events": events}),
        "bounded": (bounded, {"bridges": bridges}),
        "cross_and_link": (full, {"pairs": pairs, "events": more}),
    }
    print(diag["median_original_12"])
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
        counts["links"] = len(counts.get("pairs", []))
        counts["swaps"] = len(counts.get("events", []))
        if "bridges" in counts:
            before = control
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
        if name == "complete":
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
