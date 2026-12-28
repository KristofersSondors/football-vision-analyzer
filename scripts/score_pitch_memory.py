"""Compare v5 with fixed-camera pitch and appearance memory checks."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.tracking import pitch_memory as trial
from football_vision.tracking.observed_gap_trial import group, iou
from football_vision.tracking.sports_link import link


def main(m):
    if m not in ("118575", "132831"):
        raise ValueError(m)
    base = Path("outputs/player-tracking/observed-gap-20261216")
    last = base.parent / "player-rescue-v1"
    prior = base.parent / "tracklet-sports-v1"
    out = base.parent / "pitch-memory-v1"
    control = np.load(last / f"{m}-reid-pred.npy")
    data = np.load(prior / f"{m}-sports.npz")
    assert data["digest"].item() == hashlib.sha256(control.tobytes()).hexdigest()
    features = dict(zip(data["idx"], data["vec"]))
    bank = np.load(out / f"{m}-sports.npz")
    assert (
        bank["digest"].item() == data["digest"].item()
        and bank["model"].item() == data["model"].item()
    )
    position, errors = trial.calibrate(m, control)
    ensemble = trial.views(m, control)
    np.save(out / f"{m}-approximate-xy.npy", position)
    numbers, reads = trial.numbers(control, bank)
    memory = trial.gallery(control, bank, features)
    old, stats = link(control, features)
    assert np.array_equal(old, np.load(prior / f"{m}-sports-pred.npy"))
    args = (control, stats["pairs"], position, ensemble)
    runs = {
        "sports": (old, stats),
        "memory_check": trial.refine(*args, memory, veto_only=True),
        "speed": trial.refine(*args),
        "memory": trial.refine(*args, memory),
        "full": trial.refine(*args, memory, numbers),
    }
    diag = {
        "held_out_errors": errors,
        "median_error": float(np.median(errors)),
        "jersey_crops": len(bank["shirts"]),
        "tentative": reads,
        "trusted": len(numbers),
        "memory_tracks": len(memory),
    }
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
