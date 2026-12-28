"""Diagnose JPEG/native gate differences; ground truth tags diagnostics, never selection."""

from dataclasses import replace
from pathlib import Path

import cv2
import torch

from football_vision.common.config import load_config
from football_vision.detection.confirmed_recovery import box_iou
from football_vision.detection.corroborated_detail_detector import CorroboratedDetailDetector
from football_vision.detection.factory import create_detector
from football_vision.training.dashboard import read_json
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/diagnostics/partial-decoded-gap-20261026-v1"


def main():
    OUT.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(3)
    config = load_config(ROOT / "configs/ball-partial-contact-research-v1.json")
    detector = CorroboratedDetailDetector.from_config(config.ball_detector, config.corroborated_detail)
    # The adapter still explicitly requires .50; lower-floor observations only
    # reveal why a candidate was rejected, without accepting it.
    low_config = replace(config.ball_detector, checkpoint_path=config.corroborated_detail.partial_contact_witness_path,
                         threshold=.02, class_thresholds={0: .02})
    detector.witness_factory = lambda: create_detector(low_config)
    labels = ROOT / "data/processed/football-ball-balanced-100-crops-v1/valid/_annotations.coco.json"
    coco = read_json(labels)
    im = next(im for im in coco["images"] if im["id"] == 47)
    truth = next(a["bbox"] for a in coco["annotations"] if a["image_id"] == 47)
    cap = cv2.VideoCapture(str(ROOT / "data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, im["source_frame_index"])
    ok, decoded = cap.read()
    cap.release()
    if not ok:
        raise ValueError("Source frame missing")
    report = {}
    for mode, frame in (("review_jpeg", cv2.imread(str(labels.parent / im["file_name"]))), ("native_decoded", decoded)):
        selected = detector.detect(frame, frame_index=im["source_frame_index"], timestamp_seconds=im["source_frame_index"] / 25)
        if detector.witness is None:
            detector.witness = detector.witness_factory()
        witness = detector.baseline._rows(detector.witness.detect(frame, frame_index=im["source_frame_index"],
            timestamp_seconds=im["source_frame_index"] / 25), im["source_frame_index"])
        rows = {name: detector.baseline._rows(model.last, im["source_frame_index"])
                for name, model in zip(("detail", "support", "older_witness"), detector.baseline.secondary, strict=True)}
        props = rows["detail"]
        scores = detector.verifier.score_boxes(frame, [p["bbox"] for p in props])
        enriched = []
        for p, score in zip(props, scores, strict=True):
            enriched.append({**p, "new_verifier": score, "ground_truth_iou_diagnostic_only": box_iou(p["bbox"], truth),
                "contact_witness_best_agreeing_score": max((w["score"] for w in witness if box_iou(w["bbox"], p["bbox"]) >= .25), default=None),
                "support_best_agreeing_score": max((w["score"] for w in rows["support"] if box_iou(w["bbox"], p["bbox"]) >= .25), default=None)})
        report[mode] = {"selected": detector.baseline._rows(selected, im["source_frame_index"]), "detail_candidates": enriched,
                        "contact_witness_observations": witness, "frame_shape": list(frame.shape)}
        print(mode, enriched, flush=True)
    _write_json_atomic(OUT / "report.json", report)


if __name__ == "__main__":
    main()
