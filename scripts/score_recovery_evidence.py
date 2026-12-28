"""Replay both controls and four leave-one-out comparisons on exposed development data."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.tracking import recovery_evidence as trial
from football_vision.tracking.observed_gap_trial import iou


def keys(x):
    return {tuple(r[:6]) for r in x}


def main(m):
    if m not in ("118575", "132831"):
        raise ValueError(m)
    base = Path("outputs/player-tracking/observed-gap-20261216")
    out = base.parent / "recovery-evidence-v1"
    b = np.load(base / f"{m}-baseline-pred.npy")
    c = np.load(base / f"{m}-combined-pred.npy")
    feat = np.load(out / f"{m}-features.npy")
    assert feat.shape == (len(c), 10) and np.isfinite(feat).all()
    ctx = trial.prepare(c, b, feat)
    runs = {"baseline": (b, {}), "combined": (c, {}), "four": trial.refine(c, feat, ctx)}
    for k in ("background", "appearance", "teams", "confidence"):
        runs["without_" + k] = trial.refine(c, feat, ctx, **{k: False})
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
    prev = json.loads((base / f"{m}-scores.json").read_text())
    result = {}
    for name, (x, counts) in runs.items():
        for label, subset in [("removed", keys(b) - keys(x)), ("added", keys(x) - keys(b))]:
            counts[label + "_overlap50"] = sum(
                int(iou(np.array(r[1:5]), boxes[int(r[0])]).max() >= 0.5) for r in subset
            )
            counts[label] = len(subset)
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
