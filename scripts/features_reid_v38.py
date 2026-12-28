import json
from pathlib import Path

import cv2
import numpy as np
import torch
from broadcast_v31 import base, sha
from eval_pan_v36 import clips
from test_holdout_v37 import inputs
from train_sports_player_identity import backend_for

from football_vision.tracking.observed_gap_trial import group

root = base / "reid-v38"
out = root / "results"
names = ["v_1yHWGw8DH4A_c029", "v_HdiyOtliFiw_c010", "v_gQNyhv8y0QY_c012", "v_iIxMOsCGH58_c013"]


def tests():
    for v, seqs in [(36, ((d, p, c) for d, p, _, c in clips())), (37, inputs())]:
        folder = base / f"pan-v{v}"
        for d, p, c in seqs:
            file = folder / d.name / ("supported.npy" if v == 36 else "v36.npy")
            manifest = "selected.json" if v == 36 else "predictions.json"
            assert (
                sha(file)
                == json.loads((folder / manifest).read_text())[d.name][
                    "sha256" if v == 36 else "v36"
                ]
            )
            assert d.name[:-5] not in {n[:-5] for n in names}
            yield d, p, np.load(file), c


@torch.inference_mode()
def encode(model, p, x, dest):
    if dest.exists():
        return
    vec = np.zeros((len(x), 512), np.float32)
    frames = group(x, 0)
    pending = []
    ix = []
    for f, ids in sorted(frames.items()):
        img = cv2.imread(str(p / f"{int(f) + 1:06}.jpg"))
        assert img is not None, (p, f)
        boxes = (
            x[ids, 1:5]
            .astype(np.float32)
            .clip(0, [img.shape[1], img.shape[0]] * 2)
            .astype(np.float32)
        )
        assert (boxes[:, 2:] > boxes[:, :2]).all()
        pending.append(model.get_crops(boxes, img))
        ix.extend(ids)
        if len(ix) >= 96 or f == max(frames):
            vec[ix] = (
                torch.nn.functional.normalize(model.model(torch.cat(pending)), dim=1).cpu().numpy()
            )
            pending.clear()
            ix.clear()
    assert np.isfinite(vec).all() and (np.linalg.norm(vec, axis=1) > 0.99).all()
    np.savez(dest, x=x, z=vec)
    print(p, len(x), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    model = backend_for(
        json.loads(
            Path(
                "outputs/player-tracking/sportsreid-three-match-training-v1/locked-plan.json"
            ).read_text()
        )
    )
    for name in names:
        p = root / name
        if not (p / "seqinfo.ini").exists():
            continue
        n = int((p / "seqinfo.ini").read_text().split("seqLength=")[1].splitlines()[0])
        if len(list(p.glob("*.jpg"))) != n or not (p / "gt.txt").exists():
            continue
        a = np.loadtxt(p / "gt.txt", delimiter=",")
        a = a[(a[:, 6] > 0) & (a[:, 4] >= 10) & (a[:, 5] >= 28) & (a[:, 0] % 2 == 1)]
        x = a[:, [0, 2, 3, 4, 5, 6, 1]]
        x[:, 0] -= 1
        x[:, 3:5] += x[:, 1:3]
        encode(model, p, x, p / "features.npz")
    for d, p, x, c in tests():
        dest = out / d.name
        dest.mkdir(exist_ok=True, parents=True)
        encode(model, p, x, dest / "features.npz")
