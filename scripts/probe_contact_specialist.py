"""CPU-only fixed-threshold specialist screen; keep clean primary observations."""
import os

os.environ["CUDA_VISIBLE_DEVICES"]="-1"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"]="0"

from pathlib import Path

import cv2
import torch
from probe_precision_plus_detail import grouped

from football_vision.detection.ball_crop_verifier import BallCropVerifier
from football_vision.detection.confirmed_recovery import box_iou
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/experiments/contact-specialist-20261026-v1"
TRIAL=ROOT/"outputs/training-experiments/contact-focus-20261026-v1"


def main():
    OUT.mkdir(exist_ok=False,parents=True)
    _write_json_atomic(OUT/"frozen-policy.json",{"primary_floor":.5,"specialist_floor":.5,
        "crop_verifier_floor":.5,"ambiguity_iou":.25,"selection":"Keep primary >=.5 unchanged. Only in empty frames accept one classifier-supported specialist observation. Abstain on distinct supported objects.",
        "context":"Development hypothesis motivated by standalone recall/false-alarm tradeoff. Existing thresholds, no threshold search. No labels used to select proposals.",
        "test_opened":False,"default_changed":False,"field_filter_in_this_screen":False})
    torch.set_num_threads(2)
    verifier=BallCropVerifier(ROOT/"models/checkpoints/ball-paint-verifier-research-v2/linear-head.pt",
        ROOT/"models/pretrained/resnet18-f37072fd.pth",device="cpu",
        expected_head_sha256="7067c88fff53d72550721f1582b5fe277f289afc0a2e27dd53b81e2ea1361a54",
        expected_backbone_sha256="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec")
    reports={}
    for epoch in (1,2,3):
        rows={}
        for name in ("chelsea140","external243"):
            primary_report=read_json(ROOT/f"outputs/training-experiments/reviewed-duration-3ep-20261026-v1/{name}/report.json")
            specialist_report=read_json(TRIAL/f"epoch-{epoch}/{name}/report.json")
            if specialist_report["annotation_sha256"]!=primary_report["annotation_sha256"]:
                raise ValueError("Label identity differs")
            for report in (primary_report,specialist_report):
                if sha256_file(Path(report["prediction_file"]))!=report["prediction_sha256"]:
                    raise ValueError("Predictions changed")
            labels=Path(primary_report["annotation_file"])
            coco=read_json(labels)
            primary,specialist=[grouped(read_json(Path(r["prediction_file"]))) for r in (primary_report,specialist_report)]
            selected,scored=[],[]
            for im in coco["images"]:
                iid=im["id"]
                first=[p for p in primary[iid] if p["score"]>=.5]
                if first:
                    selected.extend(first)
                    continue
                props=[p for p in specialist[iid] if p["score"]>=.5]
                frame=cv2.imread(str(labels.parent/im["file_name"]))
                scores=verifier.score_boxes(frame,[p["bbox"] for p in props])
                choices=[dict(p,crop_verifier_ball_score=s) for p,s in zip(props,scores,strict=True) if s>=.5]
                scored.extend(dict(p,crop_verifier_ball_score=s) for p,s in zip(props,scores,strict=True))
                if choices:
                    chosen=max(choices,key=lambda p:p["score"])
                    if all(box_iou(chosen["bbox"],p["bbox"])>=.25 for p in choices):
                        selected.append(dict(chosen,contact_specialist=True))
            _write_json_atomic(OUT/f"epoch-{epoch}-{name}.candidate.json",selected)
            _write_json_atomic(OUT/f"epoch-{epoch}-{name}.scored.json",scored)
            rows[name]=evaluate_ball_predictions(coco,selected,thresholds=[.5])["best"]
            print(epoch,name,{k:rows[name][k] for k in ("true_positives","false_positives","false_negatives")},flush=True)
        reports[f"epoch-{epoch}"]=rows
        _write_json_atomic(OUT/"report.json",reports)


if __name__=="__main__":
    main()
