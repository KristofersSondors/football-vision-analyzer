"""Precision-first profile; fixed .30 witness floor, no threshold sweep or training."""
from dataclasses import asdict

from probe_detail_fallback_v1 import DIAG, EXTERNAL, ROOT, group, read

from football_vision.detection.detail_fallback import (
    DetailFallbackPolicy,
    select_corroborated_detail,
)
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

OUT = ROOT/"outputs/experiments/detail-precision-profile-v1"
V1 = ROOT/"outputs/experiments/detail-fallback-v1"
V2 = ROOT/"outputs/experiments/detail-fallback-v2"
WITNESS_FLOOR = .30


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    policy = DetailFallbackPolicy()
    _write_json_atomic(OUT/"frozen-policy.json",{
        "thresholds":asdict(policy),"witness_floor":WITNESS_FLOOR,
        "development_tuned":True,"code_sha256":sha256_file(ROOT/"src/football_vision/detection/detail_fallback.py"),
        "rationale":"Prefer fewer recovered balls to boot/head/off-pitch additions; require the older detector's established .30 operating floor.",
        "test_opened":False,"production_changed":False,"training_started":False})
    sources = [
        ("chelsea140",ROOT/"data/processed/football-ball-partial-identity-approved-v1/valid",
         DIAG/"full-896/predictions.coco.json", DIAG/"full-1280/predictions.coco.json"),
        ("external243",EXTERNAL,
         ROOT/"outputs/training-experiments/post-infactory-focused-v1/external-896-sweep/predictions.coco.json",
         ROOT/"outputs/training-experiments/ball-goal-v1/focused-external-1280/predictions.coco.json"),
    ]
    results = {}
    for name,directory,first,full in sources:
        coco = read(directory/"_annotations.coco.json")
        primary,detail,support = [group(read(p)) for p in
            (first,V1/f"{name}.scored-detail.json",full)]
        witness = group([p for p in read(V2/name/"witness/predictions.coco.json") if p["score"] >= WITNESS_FLOOR])
        before,after = [],[]
        for image in coco["images"]:
            idx = image["id"]
            before.extend(p for p in primary[idx] if p["score"] >= policy.primary_floor)
            after.extend(select_corroborated_detail(primary[idx],detail[idx],support[idx],witness[idx],
                                                   allow_detail=True,policy=policy))
        _write_json_atomic(OUT/f"{name}.baseline.json",before)
        _write_json_atomic(OUT/f"{name}.candidate.json",after)
        results[name] = {"baseline":evaluate_ball_predictions(coco,before,thresholds=[.01])["best"],
            "candidate":evaluate_ball_predictions(coco,after,thresholds=[.01])["best"],
            "annotation_sha256":sha256_file(directory/"_annotations.coco.json")}
        _write_json_atomic(OUT/"report.json",results)
        print(name,{s:{k:results[name][s][k] for k in ("true_positives","false_positives","false_negatives")} for s in ("baseline","candidate")},flush=True)


if __name__ == "__main__":
    main()
