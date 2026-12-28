"""Freeze conservative recovery and evaluate cached observations, never train/deploy."""
import json
from collections import defaultdict
from pathlib import Path

import cv2

from football_vision.detection.ball_crop_verifier import BallCropVerifier
from football_vision.detection.detail_fallback import DetailFallbackPolicy, select_detail_fallback
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/detail-fallback-v1"
DIAG = ROOT / "outputs/diagnostics/partial-misses-20261026-v1"
EXTERNAL = ROOT / "outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset/valid"
HEAD = ROOT / "models/checkpoints/ball-paint-verifier-research-v2/linear-head.pt"
BACKBONE = ROOT / "models/pretrained/resnet18-f37072fd.pth"
HEAD_SHA = "7067c88fff53d72550721f1582b5fe277f289afc0a2e27dd53b81e2ea1361a54"
BACKBONE_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def read(path):
    return json.loads(path.read_text())


def group(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["image_id"]].append(row)
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    # Written before reading labels or evaluating either source. Uses established
    # primary/tile/confirmation/crop thresholds, no threshold grid search.
    policy = DetailFallbackPolicy()
    from dataclasses import asdict
    _write_json_atomic(OUT/"frozen-policy.json",{
        "thresholds":asdict(policy),"code_sha256":sha256_file(ROOT/"src/football_vision/detection/detail_fallback.py"),
        "production_changed":False,"training_started":False,"test_opened":False,
        "safety_note":"Initial screen has no pitch gate; a runtime integration must supply image-derived field eligibility. No active/spare identity claim."})
    verifier = BallCropVerifier(HEAD,BACKBONE,expected_head_sha256=HEAD_SHA,expected_backbone_sha256=BACKBONE_SHA)
    sources = [
        ("chelsea140",ROOT/"data/processed/football-ball-partial-identity-approved-v1/valid",
         DIAG/"full-896/predictions.coco.json", DIAG/"tiles-896/predictions.coco.json", DIAG/"full-1280/predictions.coco.json"),
        ("external243",EXTERNAL,
         ROOT/"outputs/training-experiments/post-infactory-focused-v1/external-896-sweep/predictions.coco.json",
         ROOT/"outputs/training-experiments/ball-goal-v1/focused-external-tiled-896/predictions.coco.json",
         ROOT/"outputs/training-experiments/ball-goal-v1/focused-external-1280/predictions.coco.json"),
    ]
    results = {}
    for name,directory,primary_file,detail_file,support_file in sources:
        annotation_file = directory/"_annotations.coco.json"
        protected = {str(p):sha256_file(p) for p in (annotation_file,primary_file,detail_file,support_file)}
        coco = read(annotation_file)
        primary,detail,support = [group(read(p)) for p in (primary_file,detail_file,support_file)]
        before,after,scored = [],[],[]
        for image in coco["images"]:
            idx = image["id"]
            first = primary[idx]
            before.extend(p for p in first if p["score"] >= policy.primary_floor)
            proposals = [p for p in detail[idx] if p["score"] >= policy.detail_floor]
            if not any(p["score"] >= policy.primary_floor for p in first) and proposals:
                frame = cv2.imread(str(directory/image["file_name"]))
                scores = verifier.score_boxes(frame,[p["bbox"] for p in proposals])
                proposals = [dict(p,crop_verifier_ball_score=s) for p,s in zip(proposals,scores,strict=True)]
                scored.extend(proposals)
            after.extend(select_detail_fallback(first,proposals,support[idx],allow_detail=True,policy=policy))
        _write_json_atomic(OUT/f"{name}.baseline.json",before)
        _write_json_atomic(OUT/f"{name}.candidate.json",after)
        _write_json_atomic(OUT/f"{name}.scored-detail.json",scored)
        results[name] = {"inputs":protected,
            "baseline":evaluate_ball_predictions(coco,before,thresholds=[.01])["best"],
            "candidate":evaluate_ball_predictions(coco,after,thresholds=[.01])["best"],
            "gains_are_development_only":True,"labels_not_used_for_selection":True}
        assert all(sha256_file(Path(p))==digest for p,digest in protected.items())
        _write_json_atomic(OUT/"report.json",results)
        print(name,{s:{k:results[name][s][k] for k in ("true_positives","false_positives","false_negatives")} for s in ("baseline","candidate")},flush=True)


if __name__ == "__main__":
    main()
