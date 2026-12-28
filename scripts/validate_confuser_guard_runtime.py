"""Verify the exported model using actual per-frame inference, not training batches."""

import json
from collections import defaultdict

import cv2
import torch
from audit_confuser_guard import MODEL
from stage_soccersum_evaluation import DEST, ROOT

from football_vision.detection.ball_crop_verifier import BallCropVerifier
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


def main():
    torch.set_num_threads(4)
    head = ROOT / "models/checkpoints/ball-paint-verifier-research-v2/linear-head.pt"
    backbone = ROOT / "models/pretrained/resnet18-f37072fd.pth"
    verifier = BallCropVerifier(
        head,
        backbone,
        expected_head_sha256="7067c88fff53d72550721f1582b5fe277f289afc0a2e27dd53b81e2ea1361a54",
        expected_backbone_sha256="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
    )
    for name, data in [
        (
            "external243",
            ROOT / "outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset/valid",
        ),
        ("soccersum2022-2023-evaluation500", DEST / "coco/valid"),
    ]:
        coco = json.loads((data / "_annotations.coco.json").read_text())
        ims = {im["id"]: im for im in coco["images"]}
        originals = json.loads((MODEL / f"{name}.selected.json").read_text()) + json.loads(
            (MODEL / f"{name}.rejected.json").read_text()
        )
        groups = defaultdict(list)
        for p in originals:
            groups[p["image_id"]].append(p)
        results = []
        max_difference = 0
        for iid, predictions in sorted(groups.items()):
            px = cv2.imread(str(data / ims[iid]["file_name"]))
            scores = verifier.score_boxes(px, [p["bbox"] for p in predictions])
            for prediction, score in zip(predictions, scores):
                max_difference = max(
                    max_difference, abs(score - prediction["crop_verifier_ball_score"])
                )
                results.append(dict(prediction, crop_verifier_ball_score=score))
        _write_json_atomic(MODEL / f"{name}.runtime-scored.json", results)
        _write_json_atomic(
            MODEL / f"{name}.runtime-validation.json",
            {
                "per_frame_inference": True,
                "head_sha256": sha256_file(head),
                "backbone_sha256": sha256_file(backbone),
                "device": verifier.device,
                "max_batch_vs_frame_score_difference": max_difference,
                "predictions": len(results),
            },
        )
        print(name, len(results), "maximum score difference", max_difference, flush=True)


if __name__ == "__main__":
    main()
