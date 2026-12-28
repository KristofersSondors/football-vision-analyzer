"""Freeze a source/condition-balanced audit cohort before inspecting predictions."""

import hashlib
import json
from collections import defaultdict

import cv2
import numpy as np
from stage_soccersum_evaluation import DEST, OUT

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


def main():
    data = DEST / "coco/valid"
    coco = json.loads((data / "_annotations.coco.json").read_text())
    objects = json.loads((DEST / "all-objects.json").read_text())
    balls, marks = defaultdict(list), defaultdict(list)
    groups = defaultdict(list)
    for a in coco["annotations"]:
        balls[a["image_id"]].append(a)
    for a in objects:
        if a["source_class_id"] == 5:
            marks[a["image_id"]].append(a)
    for im in coco["images"]:
        groups[im["source_sequence"]].append(im)
    selected = {}

    def choose(items):
        return (
            min(
                items,
                key=lambda im: hashlib.sha256(
                    ("soccersum-audit-v1-" + im["file_name"]).encode()
                ).hexdigest(),
            )
            if items
            else None
        )

    for images in groups.values():
        for scenario, pool in [
            ("published_negative", [im for im in images if not balls[im["id"]]]),
            (
                "single_ball_with_penalty_mark",
                [im for im in images if len(balls[im["id"]]) == 1 and marks[im["id"]]],
            ),
            ("single_ball", [im for im in images if len(balls[im["id"]]) == 1]),
            ("multiple_published_balls", [im for im in images if len(balls[im["id"]]) > 1]),
        ]:
            im = choose(pool)
            if im:
                selected.setdefault(im["id"], {"image": im, "scenarios": []})["scenarios"].append(
                    scenario
                )
    output = OUT / "label-audit"
    output.mkdir(exist_ok=False)
    rows = list(selected.values())
    _write_json_atomic(
        output / "cohort.json",
        {
            "selection": "Per source, SHA-ranked sample of each condition; independent of predictions.",
            "source_annotations_sha256": sha256_file(data / "_annotations.coco.json"),
            "images": rows,
        },
    )
    positive = []
    negative = []
    for row in rows:
        im = row["image"]
        px = cv2.imread(str(data / im["file_name"]))
        if not balls[im["id"]]:
            card = np.full((385, 640, 3), 20, np.uint8)
            card[25:] = cv2.resize(px, (640, 360))
            cv2.putText(
                card,
                f"id={im['id']} {im['source_sequence']} published negative",
                (5, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (240, 240, 240),
                1,
            )
            negative.append(card)
        for ann in balls[im["id"]]:
            x, y, w, h = ann["bbox"]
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
                f"id={im['id']} a={ann['id']} n={len(balls[im['id']])}",
                (5, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (240, 240, 240),
                1,
            )
            positive.append(card)
    for prefix, cards, columns, per_page in [
        ("positive", positive, 4, 16),
        ("negative", negative, 2, 6),
    ]:
        for offset in range(0, len(cards), per_page):
            height, width = cards[0].shape[:2]
            sheet = np.full(((per_page // columns) * height, columns * width, 3), 20, np.uint8)
            for j, card in enumerate(cards[offset : offset + per_page]):
                sheet[
                    j // columns * height : (j // columns + 1) * height,
                    j % columns * width : (j % columns + 1) * width,
                ] = card
            cv2.imwrite(str(output / f"{prefix}-{offset + 1:03}.jpg"), sheet)
    print("cohort", len(rows), "positive boxes", len(positive), "negative frames", len(negative))


if __name__ == "__main__":
    main()
