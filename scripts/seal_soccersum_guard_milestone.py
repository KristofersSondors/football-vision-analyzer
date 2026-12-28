"""Seal assistant-screened controls and evidence, without fabricating human review."""

import json

from audit_confuser_guard import MODEL
from stage_soccersum_evaluation import DEST, OUT, ROOT

from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


def main():
    original = json.loads((DEST / "coco/valid/_annotations.coco.json").read_text())
    # Physical-ball control crops inspected in positive audit sheets. Uncertain
    # crops and all purported full-frame negatives remain excluded, not guessed.
    controls = {
        263,
        302,
        333,
        438,
        484,
        516,
        522,
        551,
        557,
        579,
        603,
        606,
        632,
        642,
        659,
        693,
        698,
        713,
        720,
    }
    images = [
        dict(
            im,
            ball_visibility="visible_unspecified",
            review_status="assistant_visual_audited",
            review_source="assistant_reference_crop_and_source_context_audit",
        )
        for im in original["images"]
        if im["id"] in controls
    ]
    coco = {
        "info": {
            "description": "19 source-separated physical-ball regression controls; assistant-audited, not human-approved",
            "human_reviewed": False,
            "training_admitted": False,
        },
        "images": images,
        "annotations": [a for a in original["annotations"] if a["image_id"] in controls],
        "categories": original["categories"],
    }
    _write_json_atomic(OUT / "assistant-screened-19-controls.coco.json", coco)
    before = [
        p
        for p in json.loads((OUT / "candidate.predictions.json").read_text())
        if p["image_id"] in controls
    ]
    after = [
        p
        for p in json.loads((MODEL / "soccersum2022-2023-evaluation500.guarded.json").read_text())
        if p["image_id"] in controls
    ]
    report = {
        "assistant_audited_not_human_reviewed": True,
        "development_tuned": True,
        "images": 19,
        "results": {
            name: evaluate_ball_predictions(coco, predictions, thresholds=[0.01])["best"]
            for name, predictions in [("before", before), ("after", after)]
        },
        "confirmed_removed_paint_images": [410, 608, 725],
        "removed_watermark_images": [580, 581, 583, 585, 705],
        "other_removed_object_images": [334, 497, 504, 623],
        "uncertain_removed_object_images": [653],
        "full_frame_negatives_pending_review": 35,
        "limitations": [
            "The 19 controls are assistant-screened published boxes, not a blind human test.",
            "35 sampled publisher-negative frames were visually inspected but not certified absent; some visibly contain unlabelled balls.",
            "Do not train on 2022/2023 evaluation frames or interpret all unmatched outputs as false balls.",
            "The negative-evidence guard is development-tuned and not enabled in production.",
        ],
    }
    _write_json_atomic(MODEL / "screened-controls-report.json", report)
    paths = [
        OUT / "assistant-screened-19-controls.coco.json",
        MODEL / "linear-head.pt",
        MODEL / "training-provenance.json",
        MODEL / "guard-report.json",
        MODEL / "screened-controls-report.json",
        OUT / "people-context-896.predictions.json",
        OUT / "people-context-896.manifest.json",
        ROOT / "src/football_vision/detection/confuser_guard.py",
        ROOT / "src/football_vision/evaluation/ball_confusers.py",
        ROOT / "src/football_vision/detection/ball_crop_verifier.py",
        ROOT / "models/checkpoints/ball-paint-verifier-research-v2/linear-head.pt",
        ROOT / "models/checkpoints/ball-paint-verifier-research-v2/model-card.md",
        ROOT / "docs/experiments/2026-10-22-penalty-mark-guard.md",
        MODEL / "external243.runtime-validation.json",
        MODEL / "soccersum2022-2023-evaluation500.runtime-validation.json",
    ]
    _write_json_atomic(
        MODEL / "evidence-manifest.json",
        {
            "research_only": True,
            "production_defaults_changed": False,
            "files": {str(p.relative_to(ROOT)): sha256_file(p) for p in paths},
        },
    )
    print(
        json.dumps(
            {
                name: {k: row[k] for k in ["true_positives", "false_positives", "false_negatives"]}
                for name, row in report["results"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
