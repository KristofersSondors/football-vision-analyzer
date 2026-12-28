"""Reconstruct the two exposed clips from local, frozen inputs. No training."""

import json
import sys
from pathlib import Path

import cv2
import evaluate_hard_player_detector as e
import improve_player_continuity as imp
import numpy as np


def matrix(rows):
    return np.array(
        [
            [
                r.frame_index,
                r.bbox.x1,
                r.bbox.y1,
                r.bbox.x2,
                r.bbox.y2,
                r.confidence,
                r.track_id if r.track_id is not None else -1,
            ]
            for r in rows
            if r.label == "player"
            and (
                r.track_id is None
                or (r.field_filter_accepted and r.participant_status != "off_field")
            )
        ],
        dtype=float,
    )


def prepare(m, out):
    if m not in ("118575", "132831"):
        raise ValueError(m)
    root = Path("outputs/player-tracking")
    p = json.loads((root / "camera-scale-player-training-20261113-v1/locked-plan.json").read_text())
    old = json.loads((root / "focused-player-detector-v1/evaluation-plan.json").read_text())
    prev = json.loads((root / "precision-recall-continuity-v1/locked-plan.json").read_text())
    raw = []
    original = imp.prepare_observations

    def capture(rows, config, **opts):
        raw.extend(rows)
        return original(rows, config, **opts)

    imp.prepare_observations = capture
    try:
        batches, config = imp.source_batches(m, prev, weak=True)
    finally:
        imp.prepare_observations = original
    field = e.field_filter(m, config, p, old)
    accepted = matrix(r for batch in batches.values() for r in field.partition(batch)[0])
    arms, _ = e.pipeline(m, batches, config, p, old)
    final = matrix(arms["complete-pipeline"])
    a = final[final[:, 6] >= 0]
    colors = np.zeros((len(a), 3))
    cap = cv2.VideoCapture(p["sources"][m]["video"])
    try:
        for f in range(3000):
            ok, img = cap.read()
            if not ok:
                raise RuntimeError("Missing development frame")
            for i in np.flatnonzero(a[:, 0] == f):
                x, y, r, b = a[i, 1:5]
                h = b - y
                dx = r - x
                patch = img[
                    round(y + 0.19 * h) : round(y + 0.48 * h),
                    round(x + 0.27 * dx) : round(x + 0.73 * dx),
                ]
                if patch.size:
                    colors[i] = np.median(patch.reshape(-1, 3), 0)
    finally:
        cap.release()
    truth = e.truth_for(p["sources"][m]["labels"], list(batches))
    gt = np.array([[f, *box, i] for f in batches for i, box in truth[f]])
    out.mkdir(exist_ok=True, parents=True)
    np.savez(out / f"{m}-base.npz", gt=gt, raw=matrix(raw), field=accepted, final=final)
    np.save(out / f"{m}-colors.npy", colors)


if __name__ == "__main__":
    prepare(sys.argv[2], Path(sys.argv[1]))
