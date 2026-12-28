"""One fixed ablation per change plus combined. Run from repository root."""

import json
import sys
from pathlib import Path

import numpy as np

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.evaluation.player_identity import evaluate_identities
from football_vision.tracking import observed_gap_trial as repair

w = Path(sys.argv[1])
m = sys.argv[2]
assert m in ["118575", "132831"]
a = np.load(w / (m + "-base.npz"))
b = a["final"]
b = b[b[:, 6] >= 0]
raw, field = a["raw"], a["field"]
linked, links = repair.reconnect(b, np.load(w / (m + "-colors.npy")))
arms = {"baseline": (b, {}), "association": (linked, {"links": links})}
for name, x, weak, cross in [
    ("weak", b, True, False),
    ("overlap", b, False, True),
    ("combined", linked, True, True),
]:
    rows, counts = repair.recover(x, field, raw, weak, cross)
    arms[name] = rows, dict(counts, links=links if name == "combined" else 0)
sources = {tuple(r[:6]) for r in raw}
for name, (x, counts) in arms.items():
    assert len({(f, i) for f, *_, i in x}) == len(x)
    np.save(w / f"{m}-{name}-pred.npy", x)
orig = {tuple(r[:6]) for r in b}
for x, _ in arms.values():
    assert all(tuple(r[:6]) in sources or tuple(r[:6]) in orig for r in x)
truth = {i: [] for i in range(3000)}
for f, l, t, r, d, j in a["gt"]:
    truth[int(f)].append((int(j), [l, t, r, d]))
result = {}
for name, (x, counts) in arms.items():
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
    if name == "baseline":
        assert (metrics["CLR_FN"], metrics["IDSW"], metrics["CLR_FP"]) == {
            "118575": (16387, 370, 2379),
            "132831": (2968, 240, 5640),
        }[m]
    result[name] = dict(metrics, changes=counts)
    print(
        m,
        name,
        counts,
        [metrics[k] for k in ["CLR_FN", "CLR_FP", "IDSW", "precision", "IDF1", "HOTA"]],
        flush=True,
    )
    (w / f"{m}-scores.json").write_text(json.dumps(result, indent=2))
