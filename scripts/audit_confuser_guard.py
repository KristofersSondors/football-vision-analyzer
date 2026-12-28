"""Score and render changes from a development-tuned guard; no promotion."""

import json

import cv2
import numpy as np
from stage_soccersum_evaluation import DEST, OUT, ROOT

from football_vision.detection.confirmed_recovery import box_iou
from football_vision.detection.confuser_guard import guard_ball_predictions
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.evaluation.ball_confusers import (
    audit_ball_confusers,
    summarize_published_box_matches,
)
from football_vision.training.review import _write_json_atomic

MODEL = ROOT / "outputs/training-experiments/approved-crop-verifier-paint-v2"


def main():
    results = {}
    for name, ann, full in [
        (
            "external243",
            ROOT
            / "outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset/valid/_annotations.coco.json",
            ROOT
            / "outputs/training-experiments/ball-goal-v1/focused-external-1280/predictions.coco.json",
        ),
        (
            "soccersum2022-2023-evaluation500",
            DEST / "coco/valid/_annotations.coco.json",
            OUT / "full.predictions.json",
        ),
    ]:
        original = json.loads((MODEL / f"{name}.selected.json").read_text()) + json.loads(
            (MODEL / f"{name}.rejected.json").read_text()
        )
        runtime = MODEL / f"{name}.runtime-scored.json"
        if runtime.exists():
            original = json.loads(runtime.read_text())
        people_path = OUT / "people-context-896.predictions.json"
        people = (
            json.loads(people_path.read_text())
            if name != "external243" and people_path.exists()
            else None
        )
        accepted, rejected = guard_ball_predictions(
            original, json.loads(full.read_text()), participants=people
        )
        _write_json_atomic(MODEL / f"{name}.guarded.json", accepted)
        _write_json_atomic(MODEL / f"{name}.guard-rejected.json", rejected)
        coco = json.loads(ann.read_text())
        if name == "external243":
            metrics = evaluate_ball_predictions(coco, accepted, thresholds=[0.01])["best"]
            results[name] = {
                key: metrics[key]
                for key in ["true_positives", "false_positives", "false_negatives", "recall"]
            }
        else:
            coco["images"] = [
                im for im in coco["images"] if not im["source_sequence"].startswith("2021-")
            ]
            ids = {im["id"] for im in coco["images"]}
            coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in ids]
            objects = json.loads((DEST / "all-objects.json").read_text())
            hazards = [dict(o, kind="penalty_mark") for o in objects if o["source_class_id"] == 5]
            before = audit_ball_confusers(coco, original, hazards)
            after = audit_ball_confusers(coco, accepted, hazards)
            results[name] = {
                "before": summarize_published_box_matches(coco, original),
                "after": summarize_published_box_matches(coco, accepted),
                "before_confusers": before["false_object_overlap_counts"],
                "after_confusers": after["false_object_overlap_counts"],
            }
            ims = {im["id"]: im for im in coco["images"]}
            truth = {}
            for a in coco["annotations"]:
                truth.setdefault(a["image_id"], []).append(a["bbox"])
            folder = MODEL / "visual-guard-audit-participant-v2"
            folder.mkdir(exist_ok=True)
            cards = []
            for p in rejected:
                im = ims[p["image_id"]]
                px = cv2.imread(str(DEST / "coco/valid" / im["file_name"]))
                x, y, w, h = p["bbox"]
                side = max(55, int(max(w, h) * 3))
                x0 = max(0, min(px.shape[1] - side, int(x + w / 2 - side / 2)))
                y0 = max(0, min(px.shape[0] - side, int(y + h / 2 - side / 2)))
                crop = cv2.resize(
                    px[y0 : y0 + side, x0 : x0 + side], (160, 160), interpolation=cv2.INTER_NEAREST
                )
                card = np.full((260, 320, 3), 20, np.uint8)
                card[20:200] = cv2.resize(px, (320, 180))
                card[100:260, 160:320] = crop
                matched = any(box_iou(p["bbox"], b) >= 0.5 for b in truth.get(im["id"], []))
                cv2.putText(
                    card,
                    f"id={im['id']} published_match={matched}",
                    (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (240, 240, 240),
                    1,
                )
                cards.append(card)
            for offset in range(0, len(cards), 16):
                sheet = np.full((4 * 260, 4 * 320, 3), 20, np.uint8)
                for j, card in enumerate(cards[offset : offset + 16]):
                    sheet[j // 4 * 260 : (j // 4 + 1) * 260, j % 4 * 320 : (j % 4 + 1) * 320] = card
                cv2.imwrite(str(folder / f"rejected-{offset + 1:03}.jpg"), sheet)
    _write_json_atomic(
        MODEL / "guard-report.json",
        {"development_tuned": True, "production_changed": False, "results": results},
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
