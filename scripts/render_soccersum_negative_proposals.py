"""Magnify actual model observations on the 35 disputed publisher-negative frames."""

import json

import cv2
import numpy as np
from stage_soccersum_evaluation import DEST, OUT, ROOT

from football_vision.training.review import _write_json_atomic


def main():
    data = DEST / "coco/valid"
    coco = json.loads((data / "_annotations.coco.json").read_text())
    ims = {im["id"]: im for im in coco["images"]}
    evidence = json.loads((OUT / "negative-context-v1/evidence.json").read_text())
    ids = {im["image_id"] for im in evidence["frames"]}
    raw = json.loads((OUT / "candidate.predictions.json").read_text())
    guarded = json.loads(
        (
            ROOT
            / "outputs/training-experiments/approved-crop-verifier-paint-v2/soccersum2022-2023-evaluation500.guarded.json"
        ).read_text()
    )
    # 2021 is no longer an evaluation partition for the paint verifier. Retain
    # its old observations only as review proposals, never as a benchmark claim.
    proposals = [
        p for p in raw if ims[p["image_id"]]["source_sequence"].startswith("2021-")
    ] + guarded
    selected = [p for p in proposals if p["image_id"] in ids]
    folder = OUT / "negative-context-v1"
    cards = []
    for p in sorted(selected, key=lambda p: (p["image_id"], -p["score"])):
        im = ims[p["image_id"]]
        px = cv2.imread(str(data / im["file_name"]))
        x, y, w, h = p["bbox"]
        side = max(55, int(max(w, h) * 3))
        x0 = max(0, min(px.shape[1] - side, int(x + w / 2 - side / 2)))
        y0 = max(0, min(px.shape[0] - side, int(y + h / 2 - side / 2)))
        crop = cv2.resize(
            px[y0 : y0 + side, x0 : x0 + side], (240, 240), interpolation=cv2.INTER_NEAREST
        )
        scale = 240 / side
        cv2.rectangle(
            crop,
            (round((x - x0) * scale), round((y - y0) * scale)),
            (round((x + w - x0) * scale), round((y + h - y0) * scale)),
            (255, 40, 230),
            1,
        )
        card = np.full((270, 240, 3), 20, np.uint8)
        card[30:] = crop
        cv2.putText(
            card,
            f"id={im['id']} score={p['score']:.2f}",
            (4, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (240, 240, 240),
            1,
        )
        cards.append(card)
    for offset in range(0, len(cards), 16):
        sheet = np.full((4 * 270, 4 * 240, 3), 20, np.uint8)
        for j, card in enumerate(cards[offset : offset + 16]):
            sheet[j // 4 * 270 : (j // 4 + 1) * 270, j % 4 * 240 : (j % 4 + 1) * 240] = card
        cv2.imwrite(str(folder / f"proposals-{offset + 1:03}.jpg"), sheet)
    _write_json_atomic(
        folder / "model-proposals.json",
        {"human_reviewed": False, "training_admitted": False, "proposals": selected},
    )
    print(len(selected), "actual observations on disputed negative frames")


if __name__ == "__main__":
    main()
