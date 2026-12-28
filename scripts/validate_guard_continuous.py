"""Matched continuous replay of the exported paint verifier and real person context."""

import gc
import json
from collections import defaultdict

import torch
from validate_goal_continuous import DEST as SOURCE
from validate_goal_continuous import ROOT, VIDEOS, frames, render

from football_vision.common.config import DetectorConfig
from football_vision.detection import create_detector
from football_vision.detection.ball_crop_verifier import BallCropVerifier
from football_vision.detection.confuser_guard import guard_ball_predictions
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

DEST = ROOT / "outputs/ball-guard-continuous-v1"


def main():
    DEST.mkdir(exist_ok=False)
    source_report = json.loads((SOURCE / "report.json").read_text())
    detector = create_detector(
        DetectorConfig(
            backend="rfdetr",
            model_size="small",
            inference_resolution=896,
            threshold=0.35,
            class_map={1: "player"},
        )
    )
    for filename in VIDEOS:
        video = ROOT / "data/samples" / filename
        folder = DEST / video.stem
        folder.mkdir()
        people = []
        for index, px, fps in frames(video):
            for d in detector.detect(px, frame_index=index, timestamp_seconds=index / fps):
                b = d.bbox
                people.append(
                    {
                        "image_id": index,
                        "score": d.confidence,
                        "bbox": [b.x1, b.y1, b.width, b.height],
                    }
                )
        _write_json_atomic(folder / "people.predictions.json", people)
        print("Person pass complete", video.stem, flush=True)
    del detector
    gc.collect()
    torch.cuda.empty_cache()
    torch.set_num_threads(4)
    verifier = BallCropVerifier(
        ROOT / "models/checkpoints/ball-paint-verifier-research-v2/linear-head.pt",
        ROOT / "models/pretrained/resnet18-f37072fd.pth",
        expected_head_sha256="7067c88fff53d72550721f1582b5fe277f289afc0a2e27dd53b81e2ea1361a54",
        expected_backbone_sha256="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
    )
    results = {}
    for filename in VIDEOS:
        video = ROOT / "data/samples" / filename
        folder = DEST / video.stem
        original = json.loads((SOURCE / video.stem / "recovered.predictions.json").read_text())
        grouped = defaultdict(list)
        for p in original:
            grouped[p["image_id"]].append(p)
        scored = []
        for index, px, fps in frames(video):
            predictions = grouped[index]
            scores = verifier.score_boxes(px, [p["bbox"] for p in predictions])
            scored.extend(dict(p, crop_verifier_ball_score=s) for p, s in zip(predictions, scores))
        full = json.loads((SOURCE / video.stem / "full.predictions.json").read_text())
        people = json.loads((folder / "people.predictions.json").read_text())
        accepted, rejected = guard_ball_predictions(scored, full, participants=people)
        _write_json_atomic(folder / "guarded.predictions.json", accepted)
        _write_json_atomic(folder / "rejected.predictions.json", rejected)
        _write_json_atomic(folder / "scored.predictions.json", scored)
        summary = render(
            video,
            folder,
            [original, accepted],
            set(source_report["results"][video.stem]["cuts"]),
            panel_names=["CONFIRMED RECOVERY", "RECOVERY + CONFUSER GUARD"],
        )
        results[video.stem] = {
            "source_sha256": sha256_file(video),
            "source_predictions_sha256": sha256_file(
                SOURCE / video.stem / "recovered.predictions.json"
            ),
            "before_observations": len(original),
            "after_observations": len(accepted),
            "rejected_observations": len(rejected),
            "tracking": summary,
        }
        print(video.stem, json.dumps(results[video.stem]), flush=True)
    _write_json_atomic(
        DEST / "report.json",
        {
            "development_only": True,
            "training_changed": False,
            "production_defaults_changed": False,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
