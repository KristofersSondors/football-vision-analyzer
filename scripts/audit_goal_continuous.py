"""Read-only scoring of existing reviewed diagnostics and visual change sheets."""

import json

import cv2
import numpy as np
from probe_goal_agreement import load
from validate_goal_continuous import DEST, ROOT, VIDEOS, frames

from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


def score_review():
    review = (
        ROOT / "data/annotations/ball-continuous-france-hard-33-v1/annotations.reviewed.coco.json"
    )
    correction = (
        ROOT / "data/annotations/ball-france-frame274-boundary-v2/annotations.reviewed.coco.json"
    )
    coco = json.loads(review.read_text())
    patch = json.loads(correction.read_text())
    replaced = {im["source_frame_index"] for im in patch["images"]}
    previous_ids = {im["id"] for im in coco["images"] if im["source_frame_index"] in replaced}
    coco["images"] = [im for im in coco["images"] if im["id"] not in previous_ids] + patch["images"]
    coco["annotations"] = [
        a for a in coco["annotations"] if a["image_id"] not in previous_ids
    ] + patch["annotations"]
    index = {im["source_frame_index"]: im["id"] for im in coco["images"]}
    results = {}
    for name in ["baseline", "candidate"]:
        path = DEST / (VIDEOS[0][:-4]) / f"{name}.tracks.json"
        preds = json.loads(path.read_text())
        selected = [dict(p, image_id=index[p["image_id"]]) for p in preds if p["image_id"] in index]
        results[name] = evaluate_ball_predictions(
            coco, selected, thresholds=[0.01], iou_threshold=0.5
        )["best"]
    report = {
        "review_sha256": sha256_file(review),
        "correction_sha256": sha256_file(correction),
        "diagnostic_only": True,
        "images": len(coco["images"]),
        "results": results,
        "limitations": [
            "Selected disagreement frames, not complete or blind ground truth.",
            "France match source was previously used for training.",
            "Most original labels accepted machine drafts; not an independent accuracy estimate.",
        ],
    }
    _write_json_atomic(DEST / "reviewed-diagnostic-report.json", report)
    print(
        json.dumps(
            {
                name: {
                    key: value
                    for key, value in row.items()
                    if key in ["true_positives", "false_positives", "false_negatives", "recall"]
                }
                for name, row in results.items()
            },
            indent=2,
        )
    )


def visual_sheets():
    for filename in VIDEOS:
        video = ROOT / "data/samples" / filename
        folder = DEST / video.stem
        baseline = load(folder / "baseline.tracks.json")
        candidate = load(folder / "candidate.tracks.json")
        cards = []
        audit = folder / "visual-audit"
        audit.mkdir(exist_ok=True)
        changes = []
        for index, px, fps in frames(video):
            old, new = baseline[index], candidate[index]
            if old == new or not new:
                continue
            if old and old[0]["bbox"] == new[0]["bbox"]:
                continue
            changes.append(index)
            card = np.full((260, 320, 3), 24, np.uint8)
            overview = cv2.resize(px, (320, 180))
            p = new[0]
            x, y, w, h = p["bbox"]
            cx, cy = x + w / 2, y + h / 2
            cv2.circle(
                overview,
                (round(cx * 320 / px.shape[1]), round(cy * 180 / px.shape[0])),
                5,
                (255, 40, 230),
                1,
            )
            card[20:200] = overview
            side = 40
            x0 = max(0, min(px.shape[1] - side, int(cx - side / 2)))
            y0 = max(0, min(px.shape[0] - side, int(cy - side / 2)))
            crop = cv2.resize(
                px[y0 : y0 + side, x0 : x0 + side], (160, 160), interpolation=cv2.INTER_NEAREST
            )
            cv2.rectangle(
                crop,
                (round((x - x0) * 4), round((y - y0) * 4)),
                (round((x + w - x0) * 4), round((y + h - y0) * 4)),
                (255, 40, 230),
                1,
            )
            card[100:260, 160:320] = crop
            cv2.putText(
                card,
                f"frame {index} {index / fps:.2f}s old={bool(old)}",
                (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (240, 240, 240),
                1,
            )
            cards.append(card)
        for offset in range(0, len(cards), 16):
            sheet = np.full((4 * 260, 4 * 320, 3), 20, np.uint8)
            for j, card in enumerate(cards[offset : offset + 16]):
                sheet[(j // 4) * 260 : (j // 4 + 1) * 260, (j % 4) * 320 : (j % 4 + 1) * 320] = card
            cv2.imwrite(str(audit / f"changes-{offset + 1:03}.jpg"), sheet)
        _write_json_atomic(audit / "frames.json", {"changed_tracked_frames": changes})
        print(video.stem, len(changes), "changed tracked frames")


if __name__ == "__main__":
    score_review()
    visual_sheets()
    paths = [p for p in DEST.rglob("*") if p.is_file() and p.name != "evidence-manifest.json"]
    paths.extend(
        [
            ROOT / "src/football_vision/detection/confirmed_recovery.py",
            ROOT / "scripts/validate_goal_continuous.py",
            ROOT / "scripts/audit_goal_continuous.py",
            ROOT / "docs/ball-recovery-goal-2026-10-22.md",
        ]
    )
    _write_json_atomic(
        DEST / "evidence-manifest.json",
        {
            "development_only": True,
            "training_changed": False,
            "production_defaults_changed": False,
            "files": {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(paths)},
        },
    )
