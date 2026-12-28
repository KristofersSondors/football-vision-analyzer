"""Frozen second-checkpoint corroboration screen on existing development sources."""
import subprocess
import sys
from dataclasses import asdict

from probe_detail_fallback_v1 import DIAG, EXTERNAL, ROOT, group, read

from football_vision.detection.detail_fallback import (
    DetailFallbackPolicy,
    select_corroborated_detail,
)
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

OUT = ROOT/"outputs/experiments/detail-fallback-v2"
V1 = ROOT/"outputs/experiments/detail-fallback-v1"
OLD = ROOT/"models/checkpoints/rfdetr-small-hf-clip-group-v1/checkpoint_best_total.pth"


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    policy = DetailFallbackPolicy()
    _write_json_atomic(OUT/"frozen-policy.json",{
        "thresholds":asdict(policy),"requires_second_checkpoint":True,
        "code_sha256":sha256_file(ROOT/"src/football_vision/detection/detail_fallback.py"),
        "witness_checkpoint_sha256":sha256_file(OLD),
        "production_changed":False,"test_opened":False,"training_started":False,
        "selection_context":"V2 motivated by five V1 external additions. Both sources are development, not an untouched final test."})
    sources = [
        ("chelsea140",ROOT/"data/processed/football-ball-partial-identity-approved-v1",
         DIAG/"full-896/predictions.coco.json", DIAG/"full-1280/predictions.coco.json"),
        ("external243",EXTERNAL.parent,
         ROOT/"outputs/training-experiments/post-infactory-focused-v1/external-896-sweep/predictions.coco.json",
         ROOT/"outputs/training-experiments/ball-goal-v1/focused-external-1280/predictions.coco.json"),
    ]
    report = {}
    for name,dataset,first,full in sources:
        subprocess.run([sys.executable,"scripts/evaluate_ball_detector.py","--config",
            "configs/ball-hf-full-1280-experimental.json","--dataset-dir",str(dataset),
            "--checkpoint",str(OLD),"--resolution","896","--thresholds","0.05",
            "--output-dir",str(OUT/name/"witness")],cwd=ROOT,check=True)
        coco = read(dataset/"valid/_annotations.coco.json")
        primary,detail,support,witness = [group(read(p)) for p in
            (first,V1/f"{name}.scored-detail.json",full,OUT/name/"witness/predictions.coco.json")]
        before,after = [],[]
        for image in coco["images"]:
            idx = image["id"]
            before.extend(p for p in primary[idx] if p["score"] >= policy.primary_floor)
            after.extend(select_corroborated_detail(primary[idx],detail[idx],support[idx],witness[idx],
                                                   allow_detail=True,policy=policy))
        _write_json_atomic(OUT/f"{name}.baseline.json",before)
        _write_json_atomic(OUT/f"{name}.candidate.json",after)
        report[name] = {"baseline":evaluate_ball_predictions(coco,before,thresholds=[.01])["best"],
            "candidate":evaluate_ball_predictions(coco,after,thresholds=[.01])["best"],
            "annotation_sha256":sha256_file(dataset/"valid/_annotations.coco.json")}
        _write_json_atomic(OUT/"report.json",report)
        print(name,{s:{k:report[name][s][k] for k in ("true_positives","false_positives","false_negatives")} for s in ("baseline","candidate")},flush=True)


if __name__ == "__main__":
    main()
