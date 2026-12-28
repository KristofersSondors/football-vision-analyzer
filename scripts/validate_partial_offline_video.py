"""Evaluate offline confirmation on the actual normalized native model observations."""

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from check_partial_contact_with_people import PEOPLE, RecordedBall, RecordedPeople

from football_vision.common.config import load_config
from football_vision.detection.corroborated_detail_detector import CorroboratedDetailDetector
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.pipeline import run_analysis
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/partial-offline-video-20261026-v1"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    reference = read_json(ROOT / "outputs/experiments/partial-normalized-video-20261026-v1/report.json")
    source_job = Path(reference["candidate_job"])
    if sha256_file(source_job / "manifest.json") != reference["candidate_manifest_sha256"]:
        raise ValueError("Actual model observations changed")
    source = ROOT / "data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4"
    if sha256_file(source) != reference["source_sha256"] or sha256_file(PEOPLE / "detections.jsonl") != "00f5a14fabc7b6f9a5e99823bbca7b802d109c0b75b2a808b2273b99782659c9":
        raise ValueError("Source or participant observations changed")
    config_path = ROOT / "configs/ball-partial-offline-research-v1.json"
    config = load_config(config_path)
    settings = replace(config, output_root=str(OUT / "jobs"), processing=replace(config.processing, max_frames=700),
        tracking=replace(config.tracking, enabled=False), classification=replace(config.classification, enabled=False),
        global_analysis=replace(config.global_analysis, enabled=False),
        render=replace(config.render, show_untracked=False, show_player_trails=False))
    _write_json_atomic(OUT / "status.json", {"status": "running", "stage": "current_offline_pipeline_on_actual_observations"})
    with patch.object(CorroboratedDetailDetector, "from_config", return_value=RecordedBall(source_job)):
        job = run_analysis(source, settings, detector=RecordedPeople(PEOPLE / "detections.jsonl"))
    coco = read_json(ROOT / "data/annotations/ball-v1-valid-chelsea/annotations.reviewed.coco.json")
    mapping = {im["source_frame_index"]: im["id"] for im in coco["images"]}
    predictions = []
    for line in (job / "detections.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["label"] == "ball" and row.get("track_id") is not None and row["frame_index"] in mapping:
            b = row["bbox"]
            predictions.append({"image_id": mapping[row["frame_index"]], "category_id": 1, "score": row["confidence"],
                "bbox": [b["x1"], b["y1"], b["x2"] - b["x1"], b["y2"] - b["y1"]]})
    metrics = evaluate_ball_predictions(coco, predictions, thresholds=[.01])["best"]
    manifest = read_json(job / "manifest.json")
    _write_json_atomic(OUT / "report.json", {"baseline": reference["candidate"], "candidate": metrics,
        "candidate_job": str(job), "candidate_manifest_sha256": sha256_file(job / "manifest.json"),
        "source_job": str(source_job), "source_manifest_sha256": reference["candidate_manifest_sha256"],
        "source_sha256": sha256_file(source), "preset_sha256": sha256_file(config_path),
        "offline_confirmation": manifest["summaries"]["partial_offline_confirmation"],
        "method": "Same actual native model observations and recorded person boxes; only current offline association differs. No new object detector inference in this final replay, no truth coordinates used for association.",
        "limits": "Reused development clip. 140 of 700 frames reviewed. Not a fresh person-model or generalization benchmark; future observations used."})
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-i", manifest["outputs"]["annotated_video"],
            "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / "candidate-browser.mp4")], check=True)
    print({key: metrics[key] for key in ("true_positives", "false_positives", "false_negatives")},
          "partial", metrics["recall_by_ball_visibility"]["visible_partial"]["true_positives"],
          "offline", manifest["summaries"]["partial_offline_confirmation"], flush=True)
    _write_json_atomic(OUT / "status.json", {"status": "completed", "stage": "offline_confirmation_video_complete"})


if __name__ == "__main__":
    main()
