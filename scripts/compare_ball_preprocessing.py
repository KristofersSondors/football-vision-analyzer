"""Fixed-model raw/gamma/CLAHE development comparison; never deploy or train."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from football_vision.common.config import load_config
from football_vision.detection import create_detector
from football_vision.evaluation.ball import _predict_split, evaluate_reviewed_ball_split
from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import sha256_file


def transform(frame, mode):
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected uint8 BGR frame")
    if mode == "raw":
        return frame.copy()
    if mode == "gamma":
        lut = np.rint((np.arange(256)/255.0)**0.8*255).astype(np.uint8)
        return cv2.LUT(frame, lut)
    if mode == "clahe":
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:,:,0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(lab[:,:,0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    raise ValueError("Unknown preprocessing mode")


class EnhancedDetector:
    def __init__(self, detector, mode):
        self.detector, self.mode = detector, mode

    @property
    def name(self):
        return f"{self.detector.name}-{self.mode}-experiment"

    def detect(self, frame, **kwargs):
        return self.detector.detect(transform(frame, self.mode), **kwargs)


def run(args):
    config = load_config(args.config).ball_detector
    if config is None or config.threshold != .74 or config.inference_resolution != 896:
        raise ValueError("Use established 896 / 0.74 validation detector")
    negative_path = args.negatives / "annotations.reviewed.coco.json"
    validate_coco_file(negative_path, task="ball", allow_negative_only=True)
    negatives = json.loads(negative_path.read_text(encoding="utf-8"))
    files = [Path(config.checkpoint_path), args.config, negative_path,
             args.dataset / "valid/_annotations.coco.json"]
    valid = json.loads(files[-1].read_text(encoding="utf-8"))
    files += [args.dataset / "valid" / i["file_name"] for i in valid["images"]]
    files += [args.negatives / "images" / i["file_name"] for i in negatives["images"]]
    hashes = {str(p.resolve()): sha256_file(p) for p in files}
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"status":"running", "input_sha256": hashes,
               "script_sha256":sha256_file(Path(__file__)),
               "settings":{"gamma_exponent":.8,"clahe_clip_limit":2.0,"clahe_grid":[8,8],
                           "confidence":.74,"resolution":896,"iou":.5},
               "limitations":["Chelsea is reused development validation, not a fresh test.",
                              "Boot crops are assistant-reviewed training samples, not held-out data.",
                              "This evaluates filters, not training, temporal association or poor-quality generalization."],
               "results":{}}
    try:
        detector = create_detector(config)
        for mode in ("raw","gamma","clahe"):
            wrapper = EnhancedDetector(detector,mode)
            print(f"Evaluating {mode}", flush=True)
            report = evaluate_reviewed_ball_split(args.dataset,args.output/mode,
                        detector_config=config,detector=wrapper,thresholds=(.74,),iou_threshold=.5)
            predictions = _predict_split(negatives,image_dir=args.negatives/"images",
                        detector=wrapper,nms_iou_threshold=config.nms_iou_threshold)
            boot_predictions = [p for p in predictions if p["score"] >= .74]
            (args.output/mode/"boot-training-crop-predictions.json").write_text(
                json.dumps(boot_predictions,indent=2)+"\n",encoding="utf-8")
            summary["results"][mode] = {"validation":report["best"],
                "boot_training_crop_false_boxes":len(boot_predictions),
                "boot_training_crops_with_false_boxes":len({p["image_id"] for p in boot_predictions}),
                "boot_training_crop_count":len(negatives["images"])}
            print(json.dumps(summary["results"][mode]),flush=True)
        if any(sha256_file(Path(p)) != h for p,h in hashes.items()):
            raise ValueError("Experiment inputs changed during comparison")
        summary["status"] = "completed"
    except BaseException as exc:
        summary.update(status="failed",error=str(exc))
        raise
    finally:
        (args.output/"comparison.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--negatives",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args())
