"""Sample observed v11 player crops only. Never read test annotations."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from train_sports_player_identity import backend_for

from football_vision.tracking.observed_gap_trial import group


def main():
    root = Path("outputs/player-tracking")
    out = root / "football-reid-v12"
    out.mkdir(exist_ok=True)
    plan = json.loads((root / "sportsreid-three-match-training-v1/locked-plan.json").read_text())
    video = json.loads(
        (root / "camera-scale-player-training-20261113-v1/locked-plan.json").read_text()
    )["sources"]
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    model = backend_for(plan)
    for m in ["118575", "132831"]:
        rows = np.load(root / "gap-assignment-v1" / f"{m}-moving-pred.npy")
        keep = set(np.flatnonzero(rows[:, 0] % 5 == 0))
        for ix in group(rows, 6).values():
            keep.update(ix[:6] + ix[-6:])
            for k in np.flatnonzero(np.diff(rows[ix, 0]) > 1):
                keep.update(ix[max(0, k - 1) : k + 3])
        idx = np.array(sorted(keep))
        frames = group(rows[idx], 0)
        vec = np.empty((len(idx), 512), np.float32)
        cap = cv2.VideoCapture(video[m]["video"])
        print(m, len(idx), flush=True)
        try:
            pending = []
            indexes = []
            with torch.inference_mode():
                for f in range(3000):
                    if not cap.grab():
                        raise ValueError(f)
                    if f in frames:
                        ok, img = cap.retrieve()
                        if not ok:
                            raise ValueError(f)
                        ids = frames[f]
                        pending.append(model.get_crops(rows[idx[ids], 1:5].astype(np.float32), img))
                        indexes.extend(ids)
                    if len(indexes) >= 96 or (indexes and f == 2999):
                        z = model.model(torch.cat(pending))
                        vec[indexes] = torch.nn.functional.normalize(z, dim=1).cpu().numpy()
                        pending.clear()
                        indexes.clear()
                    if f % 500 == 0:
                        print(m, f, flush=True)
        finally:
            cap.release()
        assert np.isfinite(vec).all() and np.allclose(np.linalg.norm(vec, axis=1), 1, atol=0.001)
        np.savez(
            out / f"{m}-features.npz",
            idx=idx,
            vec=vec,
            digest=hashlib.sha256(rows.tobytes()).hexdigest(),
            model=plan["weights_sha256"],
        )


if __name__ == "__main__":
    main()
