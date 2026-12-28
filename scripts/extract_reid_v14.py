"""Extract frozen sequence observations on admitted training intervals only."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from train_reid_v12 import ROOT, SOURCE, TRAIN, backend_for

OUT = ROOT / "football-reid-v14"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    plan = json.loads((SOURCE / "locked-plan.json").read_text())
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    net = backend_for(plan)
    report = {}
    for m in TRAIN:
        s = plan["sources"][m]
        video = Path(s["video"])
        labels = Path(s["labels"])
        if not video.exists():
            video = labels.with_suffix(".mp4")
        assert (
            s["split"] == "train"
            and sha(video) == s["video_sha256"]
            and sha(labels) == s["labels_sha256"]
        )
        raw = np.loadtxt(labels, delimiter=",")
        cap = cv2.VideoCapture(str(video))
        features = []
        records = []
        pending = []

        def flush(features=features, pending=pending):
            with torch.inference_mode():
                features.append(
                    torch.nn.functional.normalize(net.model(torch.cat(pending)), dim=1)
                    .cpu()
                    .numpy()
                )
            pending.clear()

        for start, end in (
            [(0, min(6000, int(raw[:, 0].max()) + 1))]
            if m == "128058"
            else [(1000, 1500), (3500, 4000)]
        ):
            a = raw[(raw[:, 0] >= start) & (raw[:, 0] < end)]
            a = a[np.lexsort((a[:, 1], a[:, 0]))].reshape(end - start, 22, -1)
            assert np.all(a[:, :, 1] == np.arange(1, 23)) and np.all(
                a[:, :, 0] == np.arange(start, end)[:, None]
            )
            boxes = a[:, :, 2:6].copy()
            boxes[:, :, 2:] += boxes[:, :, :2]
            cap.set(1, start)
            for t in range(end - start):
                if not cap.grab():
                    raise RuntimeError(t)
                if t % 6:
                    continue

                ok, img = cap.retrieve()
                assert ok and round(cap.get(1)) == start + t + 1
                ids = np.flatnonzero(
                    (boxes[t, :, 3] - boxes[t, :, 1] >= 18) & (boxes[t, :, 2] - boxes[t, :, 0] >= 4)
                )
                pending.append(net.get_crops(boxes[t, ids], img))
                records.extend([[start + t, *boxes[t, i], 1, i + 1] for i in ids])
                if sum(len(v) for v in pending) >= 96:
                    flush()
        if pending:
            flush()
        cap.release()

        vectors = np.vstack(features)
        rows = np.array(records)
        assert vectors.shape == (len(rows), 512) and np.isfinite(vectors).all()
        path = OUT / f"{m}-seq.npz"
        np.savez(path, vectors=vectors, rows=rows)
        report[m] = {
            "rows": len(rows),
            "encoder": plan["weights_sha256"],
            "sha256": sha(path),
            "video": s["video_sha256"],
            "labels": s["labels_sha256"],
        }
        print(m, report[m], flush=True)
    (OUT / "sequences.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
