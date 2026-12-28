"""Verify the actual trained partial-contact adapter and matched field-gated video runs."""

import gc
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from football_vision.common.config import load_config
from football_vision.detection.confirmed_recovery import box_iou
from football_vision.detection.corroborated_detail_detector import CorroboratedDetailDetector
from football_vision.evaluation.ball import evaluate_ball_predictions, evaluate_reviewed_ball_split
from football_vision.pipeline import run_analysis
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/partial-contact-runtime-20261026-v1"


class NoPeople:
    name = "person-pass-disabled-for-matched-ball-only-check"

    def detect(self, frame, **kwargs):
        return []


def audit_images(source, changes):
    cap = cv2.VideoCapture(str(source))
    folder = OUT / "temporal-audit"
    folder.mkdir()
    for row in changes:
        x, y, w, h = row["bbox"]
        panels = []
        for offset in (-4, -2, 0, 2, 4):
            index = row["image_id"] + offset
            if index < 0 or index >= 700:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Missing audit frame")
            panel = np.full((660, 320, 3), 22, np.uint8)
            for region, size in enumerate((320, 96)):
                left = max(0, min(frame.shape[1] - size, round(x + w / 2 - size / 2)))
                top = max(0, min(frame.shape[0] - size, round(y + h / 2 - size / 2)))
                crop = frame[top:top + size, left:left + size].copy()
                if offset == 0:
                    cv2.rectangle(crop, (round(x - left), round(y - top)),
                        (round(x + w - left), round(y + h - top)), (255, 0, 255), 1)
                panel[30 + region * 315:330 + region * 315, :300] = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_NEAREST)
            cv2.putText(panel, f"frame {index}", (3, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
            panels.append(panel)
        cv2.imwrite(str(folder / f"frame-{row['image_id']:03}.png"), np.hstack(panels))
    cap.release()


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    status = {"status": "running", "stage": "fresh_actual_adapter_image_inference",
              "default_changed": False, "test_opened": False}
    _write_json_atomic(OUT / "status.json", status)
    try:
        config_path = ROOT / "configs/ball-partial-contact-research-v1.json"
        config = load_config(config_path)
        detector = CorroboratedDetailDetector.from_config(config.ball_detector, config.corroborated_detail)
        reports = {}
        for name, dataset in (("chelsea140", ROOT / "data/processed/football-ball-balanced-100-crops-v1"),
                              ("external243", ROOT / "outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset")):
            reports[name] = evaluate_reviewed_ball_split(dataset, OUT / name,
                detector_config=config.ball_detector, detector=detector, thresholds=[.5], iou_threshold=.5)
            print("fresh actual adapter", name, {key: reports[name]["best"][key] for key in
                  ("true_positives", "false_positives", "false_negatives")}, flush=True)
        _write_json_atomic(OUT / "image-reports.json", {"reports": reports, "config_sha256": sha256_file(config_path),
            "artifact_bindings": config.to_dict()["corroborated_detail"], "field_filter_in_image_test": False})
        del detector
        gc.collect()
        torch.cuda.empty_cache()
        source = ROOT / "data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4"
        coco = read_json(ROOT / "data/annotations/ball-v1-valid-chelsea/annotations.reviewed.coco.json")
        if sha256_file(source) != coco["info"]["source_sha256"]:
            raise ValueError("Video source changed")
        mapping = {im["source_frame_index"]: im["id"] for im in coco["images"]}
        streams, jobs = {}, {}
        for mode in ("baseline", "candidate"):
            status.update(stage="field_gated_video", mode=mode)
            _write_json_atomic(OUT / "status.json", status)
            settings = replace(config, output_root=str(OUT / mode / "jobs"),
                corroborated_detail=replace(config.corroborated_detail, partial_contact_enabled=mode == "candidate"),
                processing=replace(config.processing, max_frames=700), tracking=replace(config.tracking, enabled=False),
                classification=replace(config.classification, enabled=False), global_analysis=replace(config.global_analysis, enabled=False),
                render=replace(config.render, show_untracked=False, show_player_trails=False))
            job = run_analysis(source, settings, detector=NoPeople())
            manifest = read_json(job / "manifest.json")
            if manifest["status"] != "succeeded":
                raise ValueError("Video pipeline did not complete")
            rows = [json.loads(line) for line in (job / "detections.jsonl").read_text().splitlines()]
            stream = []
            for row in rows:
                if row["label"] == "ball" and row.get("track_id") is not None:
                    b = row["bbox"]
                    stream.append({"image_id": row["frame_index"], "category_id": 1, "score": row["confidence"],
                        "bbox": [b["x1"], b["y1"], b["x2"] - b["x1"], b["y2"] - b["y1"]]})
            streams[mode] = stream
            jobs[mode] = {"job": str(job), "manifest_sha256": sha256_file(job / "manifest.json"),
                "observed_frames": len(stream), "sampled_metrics": evaluate_ball_predictions(coco,
                    [dict(p, image_id=mapping[p["image_id"]]) for p in stream if p["image_id"] in mapping], thresholds=[.01])["best"]}
            _write_json_atomic(OUT / "video-report.json", {"jobs": jobs, "source_sha256": sha256_file(source),
                "field_filter_enabled": True, "on_field_start_required": True, "reviewed_frames": 140,
                "limits": "Matched ball-only pipeline; person pass disabled. 560 other frames have no human ground truth."})
            print("video", mode, {key: jobs[mode]["sampled_metrics"][key] for key in
                  ("true_positives", "false_positives", "false_negatives")}, "observed", len(stream), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        previous = {p["image_id"]: p for p in streams["baseline"]}
        current = {p["image_id"]: p for p in streams["candidate"]}
        changes = [dict(p, change="new" if p["image_id"] not in previous else "moved") for p in streams["candidate"]
                   if p["image_id"] not in previous or box_iou(p["bbox"], previous[p["image_id"]]["bbox"]) < .95]
        removed = sorted(set(previous) - set(current))
        _write_json_atomic(OUT / "changed-tracked-observations.json", {"changes": changes, "removed_frame_indices": removed})
        audit_images(source, changes)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            manifest = read_json(Path(jobs["candidate"]["job"]) / "manifest.json")
            subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-i", manifest["outputs"]["annotated_video"],
                "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / "candidate-browser.mp4")], check=True)
        status.update(status="completed", stage="actual_adapter_and_field_gated_video_complete",
            changed_tracked_frames=len(changes), removed_tracked_frames=len(removed))
    except BaseException as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        _write_json_atomic(OUT / "status.json", status)


if __name__ == "__main__":
    main()
