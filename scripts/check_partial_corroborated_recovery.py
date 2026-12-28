"""Fresh frozen-detector observations; partial verifier overrides need all old witnesses."""

from dataclasses import asdict
from pathlib import Path

import cv2
import torch

from football_vision.common.config import load_config
from football_vision.detection.corroborated_detail_detector import CorroboratedDetailDetector
from football_vision.detection.detail_fallback import (
    DetailFallbackPolicy,
    select_unambiguous_corroborated_detail,
)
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
OUT = ROOT / "outputs/experiments/partial-corroborated-20261026-v1"
BACKBONE = ROOT / "models/pretrained/resnet18-f37072fd.pth"
BACKBONE_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


class RecordingDetector:
    def __init__(self, detector):
        self.detector = detector
        self.last = None

    def detect(self, frame, **kwargs):
        detections = self.detector.detect(frame, **kwargs)
        self.last = detections
        return detections


def datasets():
    runtime = ROOT / "outputs/experiments/precision-detail-runtime-20261026-v2"
    result = []
    for name in ("chelsea140", "external243"):
        report = read_json(runtime / name / "report.json")
        labels = Path(report["annotation_file"])
        if sha256_file(labels) != report["annotation_sha256"]:
            raise ValueError("Reviewed evaluation labels changed")
        result.append((name, labels, read_json(labels), True))
    labels = ROOT / "data/external/soccersum-research-evaluation-v1/coco/valid/_annotations.coco.json"
    coco = read_json(labels)
    coco["images"] = [im for im in coco["images"] if not im["source_sequence"].startswith("2021-")]
    ids = {im["id"] for im in coco["images"]}
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in ids]
    result.append(("paint500", labels, coco, False))
    return result


def collect():
    config_path = ROOT / "configs/ball-precision-detail-research-v1.json"
    config = load_config(config_path)
    baseline = CorroboratedDetailDetector.from_config(config.ball_detector, config.corroborated_detail)
    baseline.factories = tuple((lambda factory=factory: RecordingDetector(factory())) for factory in baseline.factories)
    for name, labels, coco, reviewed in datasets():
        cache = []
        for index, im in enumerate(coco["images"]):
            frame = cv2.imread(str(labels.parent / im["file_name"]))
            if baseline.secondary:
                for model in baseline.secondary:
                    model.last = None
            detections = baseline.detect(frame, frame_index=im["id"], timestamp_seconds=index / 25)
            row = {"image_id": im["id"], "baseline": baseline._rows(detections, im["id"])}
            if not detections and baseline.secondary and all(model.last is not None for model in baseline.secondary):
                for key, model in zip(("detail", "support", "witness"), baseline.secondary, strict=True):
                    row[key] = baseline._rows(model.last, im["id"])
            cache.append(row)
            if index % 100 == 0:
                print("inference", name, index, flush=True)
                _write_json_atomic(OUT / "status.json", {"status": "running", "stage": "fresh_detector_inference", "source": name, "processed": index})
        _write_json_atomic(OUT / f"{name}-observations.json", {
            "annotation_sha256": sha256_file(labels), "rows": cache, "reviewed": reviewed,
            "config_sha256": sha256_file(config_path), "checkpoint_bindings": asdict(config.corroborated_detail)})
        print("Collected", name, len(cache), flush=True)


def score():
    trained = ROOT / "outputs/training-experiments/partial-verifier-20261026-v1"
    fine = ROOT / "outputs/training-experiments/partial-verifier-stage4-20261026-v1"
    specs = {"context": (trained / "context_balanced.pt", BACKBONE, BACKBONE_SHA),
             "dual": (trained / "dual_balanced.pt", BACKBONE, BACKBONE_SHA),
             "stage4": (fine / "dual-head.pt", fine / "resnet18-stage4.pt", read_json(fine / "status.json")["backbone_sha256"])}
    heads = {name: torch.load(paths[0], map_location="cpu", weights_only=True) for name, paths in specs.items()}
    encoders = {name: PartialBallFeatures(paths[1], expected_sha256=paths[2], device="cpu") for name, paths in specs.items()}
    report = {"results": {}, "arms": {name: {"head_sha256": sha256_file(paths[0]), "backbone_sha256": paths[2]}
              for name, paths in specs.items()}}
    hazards = [dict(o, kind="penalty_mark") for o in read_json(ROOT / "data/external/soccersum-research-evaluation-v1/all-objects.json")
               if o["source_class_id"] == 5]
    for name, labels, coco, reviewed in datasets():
        observed = read_json(OUT / f"{name}-observations.json")
        if observed["annotation_sha256"] != sha256_file(labels):
            raise ValueError("Labels changed after observation")
        images = {im["id"]: im for im in coco["images"]}
        base = [p for row in observed["rows"] for p in row["baseline"]]
        selected = {arm: list(base) for arm in specs}
        scored = {arm: [] for arm in specs}
        for row in observed["rows"]:
            if row["baseline"] or not row.get("detail"):
                continue
            props = [p for p in row["detail"] if p["score"] >= .6]
            if not props:
                continue
            frame = cv2.imread(str(labels.parent / images[row["image_id"]]["file_name"]))
            pairs = [crop_pair(frame, p["bbox"]) for p in props]
            frozen_features = encoders["dual"].encode(pairs)
            for arm in specs:
                x = encoders[arm].encode(pairs) if arm == "stage4" else frozen_features
                candidates = [dict(p, crop_verifier_ball_score=s) for p, s in
                              zip(props, score_partial_features(heads[arm], x), strict=True)]
                scored[arm].extend(candidates)
                selected[arm].extend(select_unambiguous_corroborated_detail([], candidates,
                    row["support"], [p for p in row["witness"] if p["score"] >= .3], allow_detail=True))
        if reviewed:
            metrics = {"baseline": evaluate_ball_predictions(coco, base, thresholds=[.5])["best"],
                "arms": {arm: evaluate_ball_predictions(coco, rows, thresholds=[.5])["best"] for arm, rows in selected.items()}}
            for arm, scores in metrics["arms"].items():
                print(name, arm, {k: scores[k] for k in ("true_positives", "false_positives", "false_negatives")},
                      "partial", scores["recall_by_ball_visibility"]["visible_partial"]["true_positives"], flush=True)
        else:
            metrics = {"baseline": {"matches": summarize_published_box_matches(coco, base),
                "confusers": audit_ball_confusers(coco, base, hazards)},
                "arms": {arm: {"matches": summarize_published_box_matches(coco, rows),
                    "confusers": audit_ball_confusers(coco, rows, hazards)} for arm, rows in selected.items()}}
            for arm, scores in metrics["arms"].items():
                print(name, arm, scores["confusers"]["false_object_overlap_counts"], flush=True)
        report["results"][name] = metrics
        for arm, rows in selected.items():
            _write_json_atomic(OUT / f"{arm}-{name}-predictions.json", rows)
            _write_json_atomic(OUT / f"{arm}-{name}-scored-detail.json", scored[arm])
    _write_json_atomic(OUT / "report.json", report)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    _write_json_atomic(OUT / "policy.json", {"mode": "Keep baseline unchanged, only empty frames can add observations",
        "thresholds": asdict(DetailFallbackPolicy()), "witness_floor": .3, "field_gate_in_image_screen": False,
        "train_validation_overlap": False, "test_opened": False, "default_changed": False,
        "limits": "Three already-trained arms, reused development sets; penalty500 publisher labels not human truth. No threshold search. Further runtime/video checks required before enabling."})
    collect()
    torch.cuda.empty_cache()
    _write_json_atomic(OUT / "status.json", {"status": "running", "stage": "score_partial_heads_with_frozen_witnesses"})
    score()
    _write_json_atomic(OUT / "status.json", {"status": "completed", "stage": "fresh_observation_and_development_checks_complete", "default_changed": False})


if __name__ == "__main__":
    main()
