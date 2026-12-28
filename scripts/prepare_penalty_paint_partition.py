"""Propose a YEAR-separated research-only paint-negative supplement.

2021 only for training; 2022/2023 stay outside this supplement. These are
publisher proposals until an explicit assistant/user audit manifest is present.
"""

import json
from collections import defaultdict

import cv2
import numpy as np
from probe_approved_crop_verifier import patch
from stage_soccersum_evaluation import DEST, OUT

from football_vision.detection.confirmed_recovery import box_iou
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


def main():
    coco = json.loads((DEST / "coco/valid/_annotations.coco.json").read_text())
    objects = json.loads((DEST / "all-objects.json").read_text())
    ims = {im["id"]: im for im in coco["images"]}
    balls = defaultdict(list)
    for a in coco["annotations"]:
        balls[a["image_id"]].append(a["bbox"])
    by_group = defaultdict(list)
    for index, o in enumerate(objects):
        im = ims[o["image_id"]]
        if o["source_class_id"] != 5 or not im["source_sequence"].startswith("2021-"):
            continue
        x, y, w, h = o["bbox"]
        expanded = [x - 16, y - 16, w + 32, h + 32]
        if any(box_iou(expanded, b) > 0 for b in balls[im["id"]]):
            continue
        by_group[im["source_sequence"]].append(dict(o, object_index=index))
    selected = []
    for group, items in sorted(by_group.items()):
        for idx in sorted({0, len(items) // 2, len(items) - 1}):
            selected.append(dict(items[idx], source_sequence=group))
    folder = OUT / "paint-training-proposals-2021"
    folder.mkdir(exist_ok=False)
    cards = []
    for index, o in enumerate(selected, 1):
        im = ims[o["image_id"]]
        path = DEST / "coco/valid" / im["file_name"]
        px = cv2.imread(str(path))
        crop = patch(px, o["bbox"])
        cv2.imwrite(str(folder / f"paint-{index:03}.png"), crop)
        o.update(
            proposal_id=index,
            image_sha256=sha256_file(path),
            file_name=im["file_name"],
            patch_sha256=sha256_file(folder / f"paint-{index:03}.png"),
        )
        card = np.full((215, 192, 3), 20, np.uint8)
        card[23:] = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_NEAREST)
        cv2.putText(
            card,
            f"paint {index} image {im['id']}",
            (5, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (240, 240, 240),
            1,
        )
        cards.append(card)
    for offset in range(0, len(cards), 20):
        sheet = np.full((4 * 215, 5 * 192, 3), 20, np.uint8)
        for j, card in enumerate(cards[offset : offset + 20]):
            sheet[j // 5 * 215 : (j // 5 + 1) * 215, j % 5 * 192 : (j % 5 + 1) * 192] = card
        cv2.imwrite(str(folder / f"proposals-{offset + 1:03}.jpg"), sheet)
    _write_json_atomic(
        folder / "proposals.json",
        {
            "research_only": True,
            "training_admitted": False,
            "evaluation_years": ["2022", "2023"],
            "proposals": selected,
        },
    )
    print(len(selected), "2021 paint-negative proposals; requires visual audit")


if __name__ == "__main__":
    main()
