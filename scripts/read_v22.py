"""High-resolution appearance features and PP-OCRv4 torso reads."""

import json
import sys

import cv2
import numpy as np
from crops_v22 import CACHE, CLIPS, OUT, ROOT


def recognize():
    sys.path.append(str(CACHE.parent / "ocr22"))
    import onnxruntime as rt

    cfg = rt.SessionOptions()
    cfg.intra_op_num_threads = 4
    s = rt.InferenceSession(
        str(CACHE.parent / "ocr22/rapidocr_onnxruntime/models/ch_PP-OCRv4_rec_infer.onnx"), cfg
    )
    chars = [""] + s.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]

    def run(imgs):
        inp = np.zeros((len(imgs), 48, 96, 3), np.float32)
        for i, img in enumerate(imgs):
            inp[i, :, :72] = cv2.resize(img, (72, 48), interpolation=cv2.INTER_AREA) / 127.5 - 1
        preds = s.run(None, {s.get_inputs()[0].name: inp.transpose(0, 3, 1, 2)})[0]
        for p in preds:
            ids = p.argmax(1)
            use = np.flatnonzero((ids != 0) & (ids != np.r_[-1, ids[:-1]]))
            word = "".join(chars[ids[t]] for t in use)
            yield (
                (int(word), float(p[use, ids[use]].min()))
                if word.isascii() and word.isdigit() and len(word) <= 2
                else (-1, 0.0)
            )

    for m in CLIPS:
        with np.load(CACHE / f"{m}.npz") as c:
            imgs = c["images"]
            idx = c["idx"]
        reads = []
        for i in range(0, len(imgs), 32):
            batch = imgs[i : i + 32]
            reads.extend(zip(run(batch[:, 45:123, 12:116]), run(batch[:, 53:110, 24:104])))
        reads = np.asarray(reads)
        np.savez(OUT / f"{m}-reads.npz", idx=idx, reads=reads)
        print(m, len(idx), np.sum(reads[:, :, 1] > 0.8), flush=True)


def appearance():
    import torch
    from train_sports_player_identity import backend_for

    torch.set_num_threads(3)
    model = backend_for(
        json.loads((ROOT / "sportsreid-three-match-training-v1/locked-plan.json").read_text())
    )
    for m in CLIPS:
        with np.load(CACHE / f"{m}.npz") as c:
            imgs = c["images"]
            idx = c["idx"]
        vec = []
        for i in range(0, len(imgs), 24):
            batch = imgs[i : i + 24]
            boxes = np.array(
                [[128 * j, 0, 128 * (j + 1), 256] for j in range(len(batch))], np.float32
            )
            with torch.inference_mode():
                vec.extend(model.get_features(boxes, np.hstack(batch)))
        vec = np.asarray(vec)
        assert np.isfinite(vec).all() and len(vec) == len(idx)
        np.savez(OUT / f"{m}-appearance.npz", idx=idx, vec=vec)
        print(m, vec.shape, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if "ocr" in sys.argv:
        recognize()
    else:
        appearance()
