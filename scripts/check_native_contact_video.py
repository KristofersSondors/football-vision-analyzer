"""Fresh bounded native crop evidence around verified existing ball observations.

Research only: cached accepted baseline and person detections, fresh crop models
and frame-aware field gates. No labels used to search, select or associate.
"""

import json
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import torch
from check_partial_contact_with_people import PEOPLE, RecordedPeople
from run_motion_detail_replay import rows

from football_vision.calibration import DynamicPitchRegionFilter, fit_pitch_color_profile
from football_vision.common.config import load_config
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.ball_crop_verifier import BallCropVerifier
from football_vision.detection.motion_detail import MotionDetailPolicy, MotionDetailRecovery
from football_vision.detection.native_contact import (
    confirm_native_track_candidates,
    filter_native_view,
)
from football_vision.detection.partial_contact_detector import normalize_partial_verifier_frame
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.ingestion import probe_video
from football_vision.tracking import BallTracker
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/native-contact-video-20261026-v1"
SOURCE = ROOT / "data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4"
ANN = ROOT / "data/annotations/ball-v1-valid-chelsea/annotations.reviewed.coco.json"


def as_row(d):
    return {"image_id": d.frame_index, "category_id": 1, "score": d.confidence,
        "bbox": [d.bbox.x1, d.bbox.y1, d.bbox.width, d.bbox.height], "role": d.role}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    config_path = ROOT / "configs/ball-partial-offline-research-v1.json"
    config = load_config(config_path)
    reference = read_json(ROOT / "outputs/experiments/partial-offline-video-20261026-v1/report.json")
    baseline_job = Path(reference["candidate_job"])
    if sha256_file(baseline_job / "manifest.json") != reference["candidate_manifest_sha256"]:
        raise ValueError("Baseline provenance changed")
    manifest = read_json(baseline_job / "manifest.json")
    if sha256_file(SOURCE) != reference["source_sha256"]:
        raise ValueError("Source changed")
    seal = read_json(ROOT / "outputs/experiments/partial-offline-evidence-20261026.json")
    relative = str((baseline_job / "detections.jsonl").relative_to(ROOT))
    if sha256_file(baseline_job / "detections.jsonl") != seal["artifacts_sha256"][relative]:
        raise ValueError("Accepted baseline observations changed")
    if sha256_file(PEOPLE / "detections.jsonl") != "00f5a14fabc7b6f9a5e99823bbca7b802d109c0b75b2a808b2273b99782659c9":
        raise ValueError("Actual participant observations changed")
    binding = config.corroborated_detail
    protected = {str(p): sha256_file(p) for p in (SOURCE, ANN, config_path, baseline_job / "manifest.json",
        baseline_job / "detections.jsonl", PEOPLE / "detections.jsonl", Path(__file__),
        ROOT / "src/football_vision/detection/native_contact.py", ROOT / "src/football_vision/detection/motion_detail.py")}
    for path, digest in ((binding.detail_checkpoint_path, binding.detail_checkpoint_sha256),
        (binding.partial_contact_witness_path, binding.partial_contact_witness_sha256),
        (binding.head_path, binding.head_sha256), (binding.partial_contact_head_path, binding.partial_contact_head_sha256),
        (binding.backbone_path, binding.backbone_sha256)):
        if sha256_file(ROOT / path) != digest:
            raise ValueError(f"Frozen model changed: {path}")
        protected[str(ROOT / path)] = digest
    baseline_all = [Detection.from_dict(json.loads(line)) for line in (baseline_job / "detections.jsonl").read_text().splitlines()]
    baseline = [d for d in baseline_all if d.label == "ball" and d.track_id is not None]
    by_frame = defaultdict(list)
    for d in baseline:
        by_frame[d.frame_index].append(d)
    metadata = probe_video(SOURCE)
    policy = MotionDetailPolicy(primary_floor=.74)
    _write_json_atomic(OUT / "frozen-policy.json", {"policy": asdict(policy), "protected_inputs": protected,
        "two_sided_anchor_gap_seconds": .2, "foot_floor": .74, "native_area_ratio": [.2, 2.],
        "native_windows": [320, 640], "new_identity_started": False, "training_started": False,
        "labels_used_for_search": False, "production_changed": False, "final_test_opened": False})
    status = {"status": "running", "stage": "native_crop_inference", "frames": 0}
    _write_json_atomic(OUT / "status.json", status)
    detector_config = replace(config.ball_detector, inference_resolution=896, threshold=.05,
        class_thresholds={0: .05}, tiled_class_ids=[])
    detail = RFDETRDetector(replace(detector_config, checkpoint_path=binding.detail_checkpoint_path))
    witness = RFDETRDetector(replace(detector_config, checkpoint_path=binding.partial_contact_witness_path))
    def verifier(head, digest):
        return BallCropVerifier(ROOT / head, ROOT / binding.backbone_path,
            expected_head_sha256=digest, expected_backbone_sha256=binding.backbone_sha256)
    old = verifier(binding.head_path, binding.head_sha256)
    partial = verifier(binding.partial_contact_head_path, binding.partial_contact_head_sha256)
    recovery = MotionDetailRecovery(metadata.width, metadata.height, policy=policy)
    people = RecordedPeople(PEOPLE / "detections.jsonl")
    profile = fit_pitch_color_profile(SOURCE, metadata, config.field_filter)
    pitch = DynamicPitchRegionFilter(config.field_filter, profile, width=metadata.width,
        height=metadata.height, fps=metadata.fps)
    tracker = BallTracker(config.ball_tracking, frame_width=metadata.width, frame_height=metadata.height)
    cuts = set(manifest["summaries"]["scene_cut_frames"])
    candidates, view_evidence = [], []
    capture = cv2.VideoCapture(str(SOURCE))
    started = time.monotonic()
    index, searches = 0, 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = index / metadata.fps
            if index in cuts:
                recovery.reset()
                pitch.reset()
            fresh_people = people.detect(frame, frame_index=index, timestamp_seconds=timestamp)
            existing = by_frame[index]
            reliable = [as_row(d) for d in existing if d.confidence >= .74]
            def observe(predicted, frame=frame, index=index, timestamp=timestamp):
                nonlocal searches
                searches += 1
                views = []
                normalized = normalize_partial_verifier_frame(frame)
                for size in (320, 640):
                    width, height = min(size, metadata.width), min(size, metadata.height)
                    left = max(0, min(metadata.width - width, round(predicted[0] - width / 2)))
                    top = max(0, min(metadata.height - height, round(predicted[1] - height / 2)))
                    crop = frame[top:top + height, left:left + width]
                    proposals = [p for p in rows(detail, crop, index, timestamp, left, top) if p["score"] >= .35]
                    support = rows(witness, crop, index, timestamp, left, top)
                    old_scores = old.score_boxes(frame, [p["bbox"] for p in proposals])
                    partial_scores = partial.score_boxes(normalized, [p["bbox"] for p in proposals])
                    filtered = filter_native_view(proposals, support, last_box=recovery.history[-1][1],
                        old_scores=old_scores, partial_scores=partial_scores)
                    view_evidence.append({"frame_index": index, "size": size, "origin": [left, top],
                        "proposals": proposals, "support": support, "old_scores": old_scores,
                        "partial_scores": partial_scores, "filtered": filtered})
                    views.append(filtered)
                return views
            # A weak baseline observation is preserved, but cannot refresh the
            # high-confidence search history or be replaced by this experiment.
            recovered = recovery.update(reliable, timestamp=timestamp, observe_crops=observe) if reliable or not existing else []
            observed = [p for p in recovered if "motion_detail" in p]
            detections = []
            for j, p in enumerate(observed):
                x, y, w, h = p["bbox"]
                detections.append(Detection(f"native-probe-{index}-{j}", index, timestamp, "ball", p["score"],
                    BoundingBox(x, y, x + w, y + h), role="ball"))
            accepted, _ = pitch.partition(fresh_people + detections, frame=frame, timestamp_seconds=timestamp)
            accepted_by_id = {d.detection_id: d for d in accepted}
            accepted_people = [d for d in accepted if d.label != "ball"]
            for p, detection in zip(observed, detections, strict=True):
                filtered = accepted_by_id.get(detection.detection_id)
                candidates.append(dict(p, frame_index=index, timestamp_seconds=timestamp,
                    on_field=filtered is not None and filtered.participant_status == "on_field",
                    foot_zone=tracker._is_in_player_foot_zone(detection, accepted_people)))
            index += 1
            if index % 100 == 0:
                status.update(frames=index, searches=searches, candidates=len(candidates))
                _write_json_atomic(OUT / "status.json", status)
                print(status, flush=True)
    finally:
        capture.release()
    if index != metadata.frame_count:
        raise ValueError("Source was not fully decoded")
    additions, evidence = confirm_native_track_candidates(baseline, candidates, cut_frames=cuts)
    candidate_all = sorted(baseline_all + additions, key=lambda d: (d.frame_index, d.detection_id))
    (OUT / "detections.jsonl").write_text("".join(json.dumps(d.to_dict(), sort_keys=True) + "\n" for d in candidate_all), encoding="utf-8")
    _write_json_atomic(OUT / "crop-evidence.json", view_evidence)
    _write_json_atomic(OUT / "candidates.json", candidates)
    _write_json_atomic(OUT / "association-evidence.json", evidence)
    # Truth is first opened here, AFTER native search and association are over.
    coco = read_json(ANN)
    mapping = {im["source_frame_index"]: im["id"] for im in coco["images"]}
    metrics = {}
    for name, stream in (("baseline", baseline), ("candidate", baseline + additions)):
        predictions = [dict(as_row(d), image_id=mapping[d.frame_index]) for d in stream if d.frame_index in mapping]
        metrics[name] = evaluate_ball_predictions(coco, predictions, thresholds=[.01])["best"]
    _write_json_atomic(OUT / "report.json", {"results": metrics, "decoded_frames": index,
        "crop_search_frames": searches, "new_observations": len(additions), "candidate_observations": len(candidates),
        "added_frame_indices": [d.frame_index for d in additions], "elapsed_seconds": time.monotonic() - started,
        "baseline_observed_frames": len(baseline), "candidate_observed_frames": len(baseline) + len(additions),
        "method": "Replayed checksum-bound accepted baseline/person observations. Fresh two-checkpoint native320/640 crop observations, two classifier gates and frame-aware pitch status. Offline same-track anchors required. No synthetic positions or truth search coordinates.",
        "limits": "Reused development video. Only140/700 frames reviewed; other additions need visual audit. Not fresh person inference. No independent generalization or end-to-end speed claim."})
    import validate_partial_contact_runtime as renderer

    renderer.OUT = OUT
    renderer.audit_images(SOURCE, [dict(as_row(d)) for d in additions])
    if not all(sha256_file(Path(p)) == digest for p, digest in protected.items()):
        raise ValueError("Protected input changed")
    _write_json_atomic(OUT / "status.json", dict(status, status="completed", stage="scored_awaiting_visual_audit"))
    print({name: {k: m[k] for k in ("true_positives", "false_positives", "false_negatives")}
        for name, m in metrics.items()}, "new", len(additions), flush=True)


if __name__ == "__main__":
    main()
