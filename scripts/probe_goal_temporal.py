"""Screen two-sided observation-supported recovery; never emit interpolated boxes."""

import json
import math
from collections import defaultdict
from pathlib import Path

from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
DATA = (
    ROOT
    / "outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset/valid/_annotations.coco.json"
)
PRED = (
    ROOT
    / "outputs/training-experiments/infactory-reviewed-160-v1/external-896-sweep/predictions.coco.json"
)
OUT = ROOT / "outputs/training-experiments/ball-goal-v1"


def center(b):
    return b[0] + b[2] / 2, b[1] + b[3] / 2


def recover(coco, predictions, *, gap=6, floor=0.15, anchor_threshold=0.6):
    by_image = defaultdict(list)
    for p in predictions:
        by_image[p["image_id"]].append(p)
    groups = defaultdict(list)
    for im in coco["images"]:
        groups[im["file_name"].split("-")[2].split("_")[0]].append(im)
    primary = [p for p in predictions if p["score"] >= 0.5]
    recovered = []
    primary_ids = {p["image_id"] for p in primary}
    for images in groups.values():
        images.sort(key=lambda im: im["source_frame_index"])
        anchors = {
            idx: max(by_image[im["id"]], key=lambda p: p["score"])
            for idx, im in enumerate(images)
            if by_image[im["id"]]
            and max(p["score"] for p in by_image[im["id"]]) >= anchor_threshold
        }
        for idx, im in enumerate(images):
            if im["id"] in primary_ids:
                continue
            lefts = [a for a in anchors if 0 < idx - a <= gap]
            rights = [a for a in anchors if 0 < a - idx <= gap]
            if not lefts or not rights:
                continue
            li, ri = max(lefts), min(rights)
            a, b = anchors[li]["bbox"], anchors[ri]["bbox"]
            ac, bc = center(a), center(b)
            weight = (idx - li) / (ri - li)
            expected = (ac[0] + weight * (bc[0] - ac[0]), ac[1] + weight * (bc[1] - ac[1]))
            scale = max(a[2], a[3], b[2], b[3])
            if math.dist(ac, bc) > scale * 4 * (ri - li):
                continue
            choices = []
            for p in by_image[im["id"]]:
                if p["score"] < floor:
                    continue
                box = p["bbox"]
                ratio = box[2] * box[3] / max(1, a[2] * a[3])
                distance = math.dist(center(box), expected)
                if 0.4 <= ratio <= 2.5 and distance <= max(5, scale * 0.75):
                    choices.append((distance, p))
            choices.sort(key=lambda pair: pair[0])
            if choices and (len(choices) == 1 or choices[1][0] - choices[0][0] > 2):
                p = dict(choices[0][1])
                p["recovery_original_score"] = p["score"]
                p["recovery_anchors"] = [images[li]["id"], images[ri]["id"]]
                recovered.append(p)
    return primary, recovered


def main():
    coco = json.loads(DATA.read_text())
    pred = json.loads(PRED.read_text())
    rows = []
    for gap in [3, 6, 10]:
        primary, recovered = recover(coco, pred, gap=gap)
        # Score accepted observations at zero floor; original confidences stay intact.
        metrics = evaluate_ball_predictions(
            coco, primary + recovered, thresholds=[0.01], iou_threshold=0.5
        )["best"]
        rows.append(
            {
                "gap": gap,
                "primary_floor": 0.5,
                "recovery_floor": 0.15,
                "anchor_floor": 0.6,
                "added": len(recovered),
                "true_positives": metrics["true_positives"],
                "false_positives": metrics["false_positives"],
                "false_negatives": metrics["false_negatives"],
                "f1": metrics["f1"],
            }
        )
        _write_json_atomic(OUT / f"temporal-gap-{gap}.predictions.json", primary + recovered)
    _write_json_atomic(
        OUT / "temporal-screen.json",
        {
            "rows": rows,
            "offline_lookahead": True,
            "original_confidence_preserved": True,
            "no_interpolated_boxes": True,
            "development_only": True,
        },
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
