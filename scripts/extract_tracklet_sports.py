"""Encode only observed endpoint crops from the two exposed clips."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from football_vision.tracking.observed_gap_trial import group
from football_vision.tracking.sportsreid import load_sports_backend


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    root = Path("outputs/player-tracking")
    item = json.loads((root / "sportsreid-player-comparison-v1/locked-plan.json").read_text())[
        "models"
    ]["sports"]
    model = load_sports_backend(
        weights=Path(item["weights"]),
        expected_sha256=item["sha256"],
        dependency_root=Path("outputs/dependencies").resolve(),
    )
    sources = json.loads(
        (root / "camera-scale-player-training-20261113-v1/locked-plan.json").read_text()
    )["sources"]
    out = root / "tracklet-sports-v1"
    out.mkdir(exist_ok=True)
    for m in ["118575", "132831"]:
        rows = np.load(root / "player-rescue-v1" / f"{m}-reid-pred.npy")
        keep = sorted(
            {i for ix in group(rows, 6).values() if len(ix) >= 5 for i in ix[:12] + ix[-12:]}
        )
        frames = group(rows[keep], 0)
        vec = np.zeros((len(keep), 512), np.float32)
        cap = cv2.VideoCapture(sources[m]["video"])
        print(m, len(keep), flush=True)
        try:
            for f in range(3000):
                if not cap.grab():
                    raise RuntimeError(f)
                if f not in frames:
                    continue
                ok, img = cap.retrieve()
                if not ok:
                    raise RuntimeError(f)
                ix = frames[f]
                boxes = rows[np.asarray(keep)[ix], 1:5].astype(np.float32)
                with torch.inference_mode():
                    vec[ix] = model.get_features(boxes, img)
                if f % 500 == 0:
                    print(m, f, flush=True)
        finally:
            cap.release()
        assert np.isfinite(vec).all() and (np.linalg.norm(vec, axis=1) > 0).all()
        np.savez(
            out / f"{m}-sports.npz",
            idx=keep,
            vec=vec,
            digest=hashlib.sha256(rows.tobytes()).hexdigest(),
            model=item["sha256"],
        )


if __name__ == "__main__":
    main()
