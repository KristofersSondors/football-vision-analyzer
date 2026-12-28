"""Verified baseline replay + fresh partial observations + recorded participant contact gates."""

import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from check_partial_contact_with_people import PEOPLE, RecordedBall, RecordedPeople
from validate_partial_contact_runtime import audit_images

from football_vision.common.config import load_config
from football_vision.detection.confirmed_recovery import box_iou
from football_vision.detection.corroborated_detail_detector import CorroboratedDetailDetector
from football_vision.detection.factory import create_detector
from football_vision.detection.partial_contact_detector import PartialContactDetector
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.pipeline import run_analysis
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/partial-normalized-video-20261026-v1"
PREFIX = ROOT / "outputs/experiments/partial-contact-runtime-20261026-v1"


class Empty:
    def detect(self, frame, **kwargs):
        return []


class VerifiedPrefix:
    name = "verified-recorded-precision-detail-prefix"
    _rows = staticmethod(CorroboratedDetailDetector._rows)

    def __init__(self, recorded, factories):
        self.recorded = recorded
        self.factories = factories
        self.secondary = None
        self.last_recovered_detection_ids = set()
        self.statistics = {"frames": 0, "detail_search_frames": 0, "recovered_frames": 0}

    def reset(self):
        self.last_recovered_detection_ids.clear()

    def detect(self, frame, *, frame_index, timestamp_seconds):
        self.statistics["frames"] += 1
        rows = self.recorded.detect(frame, frame_index=frame_index, timestamp_seconds=timestamp_seconds)
        self.last_recovered_detection_ids = set(self.recorded.last_recovered_detection_ids)
        if rows:
            self.statistics["recovered_frames"] += bool(self.last_recovered_detection_ids)
            return rows
        self.statistics["detail_search_frames"] += 1
        if self.secondary is None:
            self.secondary = tuple(factory() for factory in self.factories)
        for detector in self.secondary:
            detector.detect(frame, frame_index=frame_index, timestamp_seconds=timestamp_seconds)
        # Prefix absence is an actual recorded model result, not a GT decision.
        # The older witness was already evaluated in that frozen prefix; the
        # new partial path uses a different trained witness freshly below.
        return []


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    config_path = ROOT / "configs/ball-partial-contact-research-v2.json"
    config = load_config(config_path)
    report = read_json(PREFIX / "video-report.json")
    prefix_job = Path(report["jobs"]["baseline"]["job"])
    if sha256_file(prefix_job / "manifest.json") != report["jobs"]["baseline"]["manifest_sha256"]:
        raise ValueError("Verified prefix changed")
    if sha256_file(PEOPLE / "detections.jsonl") != "00f5a14fabc7b6f9a5e99823bbca7b802d109c0b75b2a808b2273b99782659c9":
        raise ValueError("Recorded participant observations changed")
    source = ROOT / "data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4"
    if sha256_file(source) != report["source_sha256"]:
        raise ValueError("Source changed")
    recovery = config.corroborated_detail
    for path, digest in ((config.ball_detector.checkpoint_path, recovery.primary_sha256),
        (recovery.detail_checkpoint_path, recovery.detail_checkpoint_sha256),
        (recovery.witness_checkpoint_path, recovery.witness_checkpoint_sha256),
        (recovery.head_path, recovery.head_sha256), (recovery.backbone_path, recovery.backbone_sha256)):
        if sha256_file(ROOT / path) != digest:
            raise ValueError("Prefix model binding differs")
    detail = replace(config.ball_detector, checkpoint_path=recovery.detail_checkpoint_path,
        threshold=.6, class_thresholds={0: .6}, tiled_class_ids=[0], tile_rows=2, tile_columns=2,
        tile_overlap_ratio=.2, tiled_fallback_threshold=None)
    support = replace(detail, inference_resolution=1280, threshold=.05, class_thresholds={0: .05}, tiled_class_ids=[])
    prefix = VerifiedPrefix(RecordedBall(prefix_job), (lambda: create_detector(detail), lambda: create_detector(support), Empty))
    detector = PartialContactDetector.from_config(prefix, config.ball_detector, recovery)
    _write_json_atomic(OUT / "status.json", {"status": "running", "stage": "fresh_normalized_partial_branch_with_recorded_people"})
    settings = replace(config, output_root=str(OUT / "jobs"), processing=replace(config.processing, max_frames=700),
        tracking=replace(config.tracking, enabled=False), classification=replace(config.classification, enabled=False),
        global_analysis=replace(config.global_analysis, enabled=False), render=replace(config.render, show_untracked=False, show_player_trails=False))
    with patch.object(CorroboratedDetailDetector, "from_config", return_value=detector):
        job = run_analysis(source, settings, detector=RecordedPeople(PEOPLE / "detections.jsonl"))
    coco = read_json(ROOT / "data/annotations/ball-v1-valid-chelsea/annotations.reviewed.coco.json")
    mapping = {im["source_frame_index"]: im["id"] for im in coco["images"]}
    def stream(path):
        result = []
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["label"] == "ball" and row.get("track_id") is not None:
                b = row["bbox"]
                result.append({"image_id": row["frame_index"], "category_id": 1, "score": row["confidence"],
                    "bbox": [b["x1"], b["y1"], b["x2"] - b["x1"], b["y2"] - b["y1"]]})
        return result
    candidate = stream(job / "detections.jsonl")
    baseline_report = read_json(ROOT / "outputs/experiments/partial-contact-people-replay-20261026-v1/report.json")
    baseline_job = Path(baseline_report["results"]["baseline"]["job"])
    baseline = stream(baseline_job / "detections.jsonl")
    previous = {p["image_id"]: p for p in baseline}
    changes = [dict(p, change="new" if p["image_id"] not in previous else "moved") for p in candidate
        if p["image_id"] not in previous or box_iou(p["bbox"], previous[p["image_id"]]["bbox"]) < .95]
    _write_json_atomic(OUT / "changes.json", {"changes": changes,
        "removed_frame_indices": sorted(set(previous) - {p["image_id"] for p in candidate})})
    import validate_partial_contact_runtime as renderer

    renderer.OUT = OUT
    audit_images(source, changes)
    candidate_metrics = evaluate_ball_predictions(coco, [dict(p, image_id=mapping[p["image_id"]])
        for p in candidate if p["image_id"] in mapping], thresholds=[.01])["best"]
    manifest = read_json(job / "manifest.json")
    _write_json_atomic(OUT / "report.json", {"baseline": baseline_report["results"]["baseline"]["metrics"],
        "candidate": candidate_metrics, "candidate_job": str(job), "candidate_manifest_sha256": sha256_file(job / "manifest.json"),
        "baseline_job": str(baseline_job), "baseline_manifest_sha256": sha256_file(baseline_job / "manifest.json"),
        "preset_sha256": sha256_file(config_path), "source_sha256": sha256_file(source),
        "prefix_raw_sha256": sha256_file(prefix_job / "raw-detections.jsonl"),
        "observed_candidate_frames": len(candidate), "observed_baseline_frames": len(baseline),
        "method": "Verified previous raw baseline model outputs replayed; partial tile, full1280 and trained contact-witness observations freshly inferred from native video. Recorded real person boxes exercise current contact and field gates. No truth coordinates used by detector.",
        "limits": "Not fresh person inference or a player benchmark. Only 140/700 frames have reviewed truth. Development source reused."})
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-i", manifest["outputs"]["annotated_video"],
            "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / "candidate-browser.mp4")], check=True)
    print({key: candidate_metrics[key] for key in ("true_positives", "false_positives", "false_negatives")},
        "partial", candidate_metrics["recall_by_ball_visibility"]["visible_partial"]["true_positives"], "changed", len(changes), flush=True)
    _write_json_atomic(OUT / "status.json", {"status": "completed", "stage": "normalized_partial_and_contact_gate_video_complete"})


if __name__ == "__main__":
    main()
