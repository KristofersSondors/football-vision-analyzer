"""Compare cross-ID filtering with recovery alone and the original baseline."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.tracking import recurring_scene as trial
from football_vision.tracking.observed_gap_trial import iou


def keys(x):
    return {tuple(r[:6]) for r in x}


def main(m):
    if m not in ("118575", "132831"):
        raise ValueError(m)
    base = Path("outputs/player-tracking/observed-gap-20261216")
    prior = base.parent / "recovery-evidence-v1"
    out = base.parent / "recurring-scene-v1"
    out.mkdir(exist_ok=True)
    b = np.load(base / f"{m}-baseline-pred.npy")
    c = np.load(base / f"{m}-combined-pred.npy")
    feat = np.load(prior / f"{m}-features.npy")
    assert feat.shape == (len(c), 10) and np.isfinite(feat).all()
    four = np.load(prior / f"{m}-four-pred.npy")
    lookup = {tuple(r[:6]): v for r, v in zip(c, feat[:, 0])}
    fg = np.array([lookup[tuple(r[:6])] for r in four])
    mask = trial.recurring_scene(four, fg)
    anchors = keys(b)
    is_base = np.array([tuple(r[:6]) in anchors for r in four])
    runs = {
        "baseline": (b, {}),
        "four": (four, {}),
        "recurring": (four[~mask], {}),
        "additions_only": (four[~(mask & ~is_base)], {}),
    }
    for name, (x, counts) in runs.items():
        assert len(set(zip(x[:, 0], x[:, 6]))) == len(x)
        assert keys(x) <= keys(c)
        np.save(out / f"{m}-{name}-pred.npy", x)
    paths = [Path(__file__), Path(trial.__file__), Path("scripts/extract_recovery_evidence.py")]
    (out / f"{m}-hashes.json").write_text(
        json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, indent=2)
    )
    truth = {i: [] for i in range(3000)}
    for f, l, t, r, d, j in np.load(base / f"{m}-base.npz")["gt"]:
        truth[int(f)].append((int(j), [l, t, r, d]))
    boxes = [np.array([[f, *box] for _, box in v]) for f, v in truth.items()]
    prev = json.loads((prior / f"{m}-scores.json").read_text())
    # Audit coverage of near-stationary labels over a one-second window.
    tracks = {(f, j): np.array(box) for f, v in truth.items() for j, box in v}
    stationary = set()
    for (f, j), box in tracks.items():
        if (f - 12, j) not in tracks or (f + 12, j) not in tracks:
            continue
        feet = lambda a: np.array([(a[0] + a[2]) / 2, a[3]])
        if max(np.linalg.norm(feet(tracks[f + k, j]) - feet(box)) for k in (-12, 12)) < 0.2 * (
            box[3] - box[1]
        ):
            stationary.add((f, j))
    result = {}
    for name, (x, counts) in runs.items():
        for label, subset in [("removed", keys(b) - keys(x)), ("added", keys(x) - keys(b))]:
            counts[label + "_overlap50"] = sum(
                int(iou(np.array(r[1:5]), boxes[int(r[0])]).max() >= 0.5) for r in subset
            )
            counts[label] = len(subset)
        lost = keys(four) - keys(x)
        if name != "baseline":
            counts["dropped"] = len(lost)
            counts["dropped_overlap50"] = 0
            counts["stationary_labels"] = len(stationary)
            counts["dropped_stationary_overlap50"] = 0
            for r in lost:
                f = int(r[0])
                ids = np.flatnonzero(iou(np.array(r[1:5]), boxes[f]) >= 0.5)
                counts["dropped_overlap50"] += int(len(ids) > 0)
                counts["dropped_stationary_overlap50"] += int(
                    any((f, truth[f][k][0]) in stationary for k in ids)
                )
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
        print(m, name, counts, [metrics[k] for k in fields], flush=True)
        (out / f"{m}-scores.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
