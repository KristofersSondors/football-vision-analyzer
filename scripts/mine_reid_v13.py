"""Mine actual annotated encounters on admitted training intervals only."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from train_reid_v12 import ROOT, SOURCE, TRAIN, backend_for

OUT = ROOT / "football-reid-v13"
# Visually grouped blue kits, other outfield kits white. IDs local to a match.
BLUE = {
    "117092": {2, 3, 4, 5, 7, 9, 11, 14, 15, 18},
    "118576": {1, 2, 4, 6, 8, 11, 12, 15, 16, 21},
    "128058": {3, 5, 7, 8, 12, 13, 15, 17, 20, 21},
}
KEEPERS = {"117092": {1, 22}, "118576": {5, 22}, "128058": {1, 22}}


def teammate(m, i, j):
    return i != j and not ({i, j} & KEEPERS[m]) and ((i in BLUE[m]) == (j in BLUE[m]))


def encounters(m, boxes, at):
    # axes are frames, players, xyxy. Require horizontal order reversal and proximity.
    r = boxes[at]
    wh = r[:, 2:] - r[:, :2]
    area = wh.prod(1)
    inter = np.maximum(
        0, np.minimum(r[:, None, 2:], r[None, :, 2:]) - np.maximum(r[:, None, :2], r[None, :, :2])
    ).prod(2)
    np.fill_diagonal(inter, 0)
    ioa = inter / area[:, None]
    center = (r[:, :2] + r[:, 2:]) / 2
    distance = np.linalg.norm(center[:, None] - center[None, :], axis=2) / np.maximum(
        wh[:, None, 1], wh[None, :, 1]
    )
    nearby = np.triu((distance < 1.1) | (inter > 0), 1)
    a = boxes[max(0, at - 12)][:, [0, 2]].mean(1)
    b = boxes[min(len(boxes) - 1, at + 12)][:, [0, 2]].mean(1)
    pairs = []
    for i, j in zip(*np.where(nearby)):
        overlap = bool(inter[i, j] > 0)
        cross = bool((a[i] - a[j]) * (b[i] - b[j]) < 0)
        same = teammate(m, i + 1, j + 1)
        if not (overlap or cross):
            continue
        if min(wh[i, 1], wh[j, 1]) < 20 or max(ioa[i].max(), ioa[j].max()) > 0.72:
            continue
        pairs.append((int(i), int(j), int(same), int(overlap), int(cross)))
    return pairs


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
                if t % 4:
                    continue
                pairs = encounters(m, boxes, t)
                if not pairs:
                    continue
                ok, img = cap.retrieve()
                assert ok and round(cap.get(1)) == start + t + 1
                ids = [i for p in pairs for i in p[:2]]
                pending.append(net.get_crops(boxes[t, ids], img))
                records.extend([[start + t, i + 1, j + 1, *flags] for i, j, *flags in pairs])
                if sum(len(v) for v in pending) >= 96:
                    flush()
        if pending:
            flush()
        cap.release()
        vectors = np.vstack(features).reshape(-1, 2, 512)
        pairs = np.array(records)
        assert np.isfinite(vectors).all() and len(vectors) == len(pairs)
        path = OUT / f"{m}-hard.npz"
        np.savez(path, vectors=vectors, pairs=pairs)
        report[m] = {
            "pairs": len(pairs),
            "same_kit": int(pairs[:, 3].sum()),
            "overlap": int(pairs[:, 4].sum()),
            "cross": int(pairs[:, 5].sum()),
            "same_overlap": int((pairs[:, 3] * pairs[:, 4]).sum()),
            "same_cross": int((pairs[:, 3] * pairs[:, 5]).sum()),
            "encoder": plan["weights_sha256"],
            "sha256": sha(path),
        }
        print(m, report[m], flush=True)
    (OUT / "mining.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
