"""Isolate detector output before tracking with identical pitch filters."""

import json
from collections import Counter

import numpy as np
from evaluate_expanded_players import configuration
from evaluate_hard_player_detector import field_filter
from infer_large_v19 import BASE, CLIPS, OUT, ROOT, STARTS, WEIGHT, sha
from score_large_v18 import raw_counts

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection import class_aware_nms
from football_vision.tracking.observed_gap_trial import group


def report(m):
    config = configuration(m, candidate=json.loads((BASE / "candidate.json").read_text()))
    field = field_filter(
        m,
        config,
        json.loads(
            (ROOT / "camera-scale-player-training-20261113-v1/locked-plan.json").read_text()
        ),
        json.loads((ROOT / "focused-player-detector-v1/evaluation-plan.json").read_text()),
    )
    original = np.load(ROOT / "observed-gap-20261216" / f"{m}-base.npz")
    labels = original["gt"].reshape(3000, 22, 6)
    digest = sha(WEIGHT)
    blocks = []
    for start in STARTS:
        with np.load(OUT / f"{m}-{start}.npz") as cache:
            assert cache["weight"].item() == digest and np.array_equal(
                cache["frames"], np.arange(start, start + 100)
            )
            blocks.append(cache["rows"])
    result = {}
    for name, x in [("small", original["raw"]), ("large", np.vstack(blocks))]:
        ix = group(x, 0)
        cuts = [0.35] if name == "small" else [0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65]
        buckets = {cut: Counter() for cut in cuts}
        for f in range(3000):
            rows = [
                Detection(
                    str(i),
                    f,
                    f / 25,
                    "player",
                    float(x[i, 5]),
                    BoundingBox(*x[i, 1:5]),
                    source_class_id=0,
                )
                for i in ix.get(f, [])
                if x[i, 5] >= 0.35
            ]
            kept = field.partition(class_aware_nms(rows, iou_threshold=0.4))[0]
            for cut in cuts:
                buckets[cut].update(
                    raw_counts([d for d in kept if d.confidence >= cut], labels[f, :, 1:5])
                )
        counts = buckets[0.35]
        if name == "large":
            (OUT / f"{m}-thresholds.json").write_text(json.dumps(buckets, indent=2))
        assert counts["tp"] + counts["fn"] == 66000
        result[name] = {
            **counts,
            "precision": counts["tp"] / (counts["tp"] + counts["fp"]),
            "recall": counts["tp"] / 66000,
        }
        print(m, name, result[name], flush=True)
    (OUT / f"{m}-boxes.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    for m in CLIPS:
        report(m)
