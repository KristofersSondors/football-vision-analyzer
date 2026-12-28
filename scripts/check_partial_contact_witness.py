"""Require trained contact-detector agreement with independently located detail boxes."""

import time
from dataclasses import replace
from pathlib import Path

import cv2
import torch
from check_partial_corroborated_recovery import datasets

from football_vision.common.config import load_config
from football_vision.detection.detail_fallback import select_unambiguous_corroborated_detail
from football_vision.detection.factory import create_detector
from football_vision.detection.partial_ball_verifier import (
    PartialBallFeatures,
    crop_pair,
    score_partial_features,
)
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.evaluation.ball_confusers import (
    audit_ball_confusers,
    summarize_published_box_matches,
)
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/experiments/partial-corroborated-20261026-v1"
OUT = ROOT / "outputs/experiments/partial-contact-witness-20261026-v1"


def wait_for(path):
    deadline = time.monotonic() + 3600
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Observation source did not finish")
        time.sleep(15)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    prior_index = ROOT / "outputs/experiments/precision-detail-evidence-20261026.json"
    if sha256_file(prior_index) != "ed49f10ddd0e210485238fe45b332ebdc6b893fc1cb0a33abd817867dcbd23f4":
        raise ValueError("Prior experiment evidence changed")
    epoch = read_json(prior_index)["contact_training"]["epoch-2"]
    checkpoint = ROOT / epoch["checkpoint"]
    if sha256_file(checkpoint) != epoch["checkpoint_sha256"]:
        raise ValueError("Fixed contact witness weights changed")
    trained = ROOT / "outputs/training-experiments/partial-verifier-20261026-v1"
    fine = ROOT / "outputs/training-experiments/partial-verifier-stage4-20261026-v1"
    backbone = ROOT / "models/pretrained/resnet18-f37072fd.pth"
    official_sha = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
    specs = {"context": (trained / "context_balanced.pt", backbone, official_sha),
             "dual": (trained / "dual_balanced.pt", backbone, official_sha),
             "stage4": (fine / "dual-head.pt", fine / "resnet18-stage4.pt", read_json(fine / "status.json")["backbone_sha256"])}
    _write_json_atomic(OUT / "policy.json", {"selection": "Existing precision+detail output wins unchanged. Only empty frames: detail >=.60, full1280 support>=.05, contact-trained full896 witness>=.50, every spatial agreement IoU>=.25, new verifier>=.50. Competing distinct supported objects abstain.",
        "motivation": "Development inspection found old tiles locate the actual partial ball while the contact full-frame model can choose kit elsewhere. Require spatial agreement instead of trusting confidence alone.",
        "contact_witness_checkpoint_sha256": epoch["checkpoint_sha256"], "test_opened": False,
        "arms": {name: {"head_sha256": sha256_file(paths[0]), "backbone_sha256": paths[2]} for name, paths in specs.items()},
        "gate": "PartialTP>1, Chelsea TP>=114 FP=0; external TP>=125 FP<=7; no additional penalty overlaps or unmatched publisher predictions on paint500. Further runtime/video checks required. Reused development data; no generalization claim."})
    heads = {name: torch.load(paths[0], map_location="cpu", weights_only=True) for name, paths in specs.items()}
    encoders = {name: PartialBallFeatures(paths[1], expected_sha256=paths[2], device="cpu") for name, paths in specs.items()}
    report, witness_model = {"results": {}}, None
    for name, labels, coco, reviewed in datasets():
        path = SOURCE / f"{name}-observations.json"
        _write_json_atomic(OUT / "status.json", {"status": "running", "stage": "wait_then_score", "source": name})
        wait_for(path)
        observed = read_json(path)
        if observed["annotation_sha256"] != sha256_file(labels):
            raise ValueError("Observation labels changed")
        images = {im["id"]: im for im in coco["images"]}
        primary = [p for row in observed["rows"] for p in row["baseline"]]
        selected, scored = {arm: list(primary) for arm in specs}, {arm: [] for arm in specs}
        if reviewed:
            reference = read_json(ROOT / f"outputs/training-experiments/contact-focus-20261026-v1/epoch-2/{name}/report.json")
            if reference["annotation_sha256"] != sha256_file(labels) or sha256_file(Path(reference["prediction_file"])) != reference["prediction_sha256"]:
                raise ValueError("Contact witness cache changed")
            witness_cache = {}
            for p in read_json(Path(reference["prediction_file"])):
                witness_cache.setdefault(p["image_id"], []).append(p)
        else:
            # Do not overlap the four-detector collection's GPU work.
            while read_json(SOURCE / "status.json").get("stage") == "fresh_detector_inference":
                time.sleep(15)
            config = load_config(ROOT / "configs/ball-precision-detail-research-v1.json").ball_detector
            witness_model = create_detector(replace(config, checkpoint_path=str(checkpoint)))
            witness_cache = {}
        for row in observed["rows"]:
            if row["baseline"] or not row.get("detail"):
                continue
            props = [p for p in row["detail"] if p["score"] >= .6]
            if not props:
                continue
            frame = cv2.imread(str(labels.parent / images[row["image_id"]]["file_name"]))
            pairs = [crop_pair(frame, p["bbox"]) for p in props]
            frozen_x = encoders["dual"].encode(pairs)
            proposals = {}
            for arm in specs:
                x = encoders[arm].encode(pairs) if arm == "stage4" else frozen_x
                proposals[arm] = [dict(p, crop_verifier_ball_score=s) for p, s in
                                  zip(props, score_partial_features(heads[arm], x), strict=True)]
                scored[arm].extend(proposals[arm])
            if not reviewed and any(p["crop_verifier_ball_score"] >= .5 for ps in proposals.values() for p in ps):
                ds = witness_model.detect(frame, frame_index=row["image_id"], timestamp_seconds=0.)
                witness_cache[row["image_id"]] = [{"image_id": row["image_id"], "category_id": 1, "score": d.confidence,
                    "bbox": [d.bbox.x1, d.bbox.y1, d.bbox.width, d.bbox.height]} for d in ds if d.label == "ball"]
            witnesses = [p for p in witness_cache.get(row["image_id"], []) if p["score"] >= .5]
            for arm, ps in proposals.items():
                selected[arm].extend(select_unambiguous_corroborated_detail([], ps, row["support"], witnesses, allow_detail=True))
        if reviewed:
            result = {"baseline": evaluate_ball_predictions(coco, primary, thresholds=[.5])["best"],
                      "arms": {arm: evaluate_ball_predictions(coco, ps, thresholds=[.5])["best"] for arm, ps in selected.items()}}
            for arm, m in result["arms"].items():
                print(name, arm, {key: m[key] for key in ("true_positives", "false_positives", "false_negatives")},
                      "partial", m["recall_by_ball_visibility"]["visible_partial"]["true_positives"], flush=True)
        else:
            hazards = [dict(o, kind="penalty_mark") for o in read_json(ROOT / "data/external/soccersum-research-evaluation-v1/all-objects.json") if o["source_class_id"] == 5]
            result = {"baseline": {"matches": summarize_published_box_matches(coco, primary), "confusers": audit_ball_confusers(coco, primary, hazards)},
                "arms": {arm: {"matches": summarize_published_box_matches(coco, ps), "confusers": audit_ball_confusers(coco, ps, hazards)} for arm, ps in selected.items()}}
            for arm, m in result["arms"].items():
                print(name, arm, m["confusers"]["false_object_overlap_counts"], flush=True)
        report["results"][name] = result
        _write_json_atomic(OUT / f"{name}-witness-cache.json", witness_cache)
        for arm in specs:
            _write_json_atomic(OUT / f"{arm}-{name}-predictions.json", selected[arm])
            _write_json_atomic(OUT / f"{arm}-{name}-scored.json", scored[arm])
        _write_json_atomic(OUT / "report.json", report)
    _write_json_atomic(OUT / "status.json", {"status": "completed", "stage": "fixed_spatial_witness_checks_complete", "default_changed": False})


if __name__ == "__main__":
    main()
