"""Offline native-window evidence from both ends of existing ball-track gaps.

Uses separate GPU model passes, bounded observed anchors, actual detections only.
No reviewed coordinates participate in planning, inference or association.
"""

import gc
import json
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import torch
from check_native_contact_video import ANN, ROOT, SOURCE, as_row
from check_partial_contact_with_people import PEOPLE, RecordedPeople
from run_motion_detail_replay import rows

from football_vision.calibration import DynamicPitchRegionFilter, fit_pitch_color_profile
from football_vision.common.config import load_config
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.ball_crop_verifier import BallCropVerifier
from football_vision.detection.motion_detail import MotionDetailPolicy, MotionDetailRecovery
from football_vision.detection.native_contact import filter_native_view
from football_vision.detection.partial_contact_detector import normalize_partial_verifier_frame
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.ingestion import probe_video
from football_vision.tracking import BallTracker
from football_vision.tracking.native_contact_offline import (
    confirm_bidirectional_native_candidates,
    merge_directional_candidates,
)
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

OUT = ROOT / "outputs/experiments/bidirectional-contact-video-20261026-v1"
FORWARD = ROOT / "outputs/experiments/native-contact-video-20261026-v1"


def run():
    torch.set_num_threads(4)
    if read_json(FORWARD / "status.json")["status"] != "completed":
        raise ValueError("Completed, frozen forward search required")
    config_path = ROOT / "configs/ball-partial-offline-research-v1.json"
    config = load_config(config_path)
    reference = read_json(ROOT / "outputs/experiments/partial-offline-video-20261026-v1/report.json")
    baseline_job = Path(reference["candidate_job"])
    protected = read_json(FORWARD / "frozen-policy.json")["protected_inputs"]
    for path, digest in protected.items():
        if sha256_file(Path(path)) != digest:
            raise ValueError(f"Forward input changed: {path}")
    for p in (Path(__file__), ROOT / "src/football_vision/tracking/native_contact_offline.py",
        FORWARD / "candidates.json", FORWARD / "crop-evidence.json", FORWARD / "report.json"):
        protected[str(p)] = sha256_file(p)
    manifest = read_json(baseline_job / "manifest.json")
    cuts = set(manifest["summaries"]["scene_cut_frames"])
    baseline_all = [Detection.from_dict(json.loads(line)) for line in (baseline_job / "detections.jsonl").read_text().splitlines()]
    baseline = [d for d in baseline_all if d.label == "ball" and d.track_id is not None]
    by_frame = defaultdict(list)
    for d in baseline:
        by_frame[d.frame_index].append(d)
    metadata = probe_video(SOURCE)
    policy = MotionDetailPolicy(primary_floor=.74)
    recovery = MotionDetailRecovery(metadata.width, metadata.height, policy=policy)
    requests = {}
    def plan(predicted, index, elapsed):
        requests[index] = {"frame_index": index, "center": list(predicted), "views": [],
            "last_box": list(recovery.history[-1][1]), "elapsed_reverse_seconds": elapsed}
        for size in (320, 640):
            width, height = min(size, metadata.width), min(size, metadata.height)
            left = max(0, min(metadata.width - width, round(predicted[0] - width / 2)))
            top = max(0, min(metadata.height - height, round(predicted[1] - height / 2)))
            requests[index]["views"].append({"size": size, "origin": [left, top], "extent": [width, height]})
        return [[], []]
    for index in reversed(range(metadata.frame_count)):
        elapsed = (metadata.frame_count - 1 - index) / metadata.fps
        if index + 1 in cuts:
            recovery.reset()
        existing = by_frame[index]
        reliable = [as_row(d) for d in existing if d.confidence >= .74]
        if reliable or not existing:
            recovery.update(reliable, timestamp=elapsed,
                observe_crops=lambda center, index=index, elapsed=elapsed: plan(center, index, elapsed))
    _write_json_atomic(OUT / "frozen-policy.json", {"protected_inputs": protected, "search_requests": list(requests.values()),
        "maximum_anchor_gap_seconds": .4, "maximum_anchor_span_seconds": .6,
        "extended_span_requires_both_search_directions": True, "foot_floor": .74,
        "native_area_ratio": [.2, 2.], "per_direction_search_age_seconds": .2,
        "no_interpolation": True, "final_test_opened": False, "production_changed": False, "training_started": False})
    status = {"status": "running", "stage": "reverse_native_detail_pass", "frames": 0}
    _write_json_atomic(OUT / "status.json", status)
    started = time.monotonic()
    binding = config.corroborated_detail
    detector_config = replace(config.ball_detector, inference_resolution=896, threshold=.05,
        class_thresholds={0: .05}, tiled_class_ids=[])
    for stage, checkpoint, key in (("detail", binding.detail_checkpoint_path, "proposals"),
                                   ("contact_witness", binding.partial_contact_witness_path, "support")):
        detector = RFDETRDetector(replace(detector_config, checkpoint_path=checkpoint))
        capture = cv2.VideoCapture(str(SOURCE))
        index = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                request = requests.get(index)
                if request is not None:
                    for view in request["views"]:
                        # Witness needs only windows where the first checkpoint
                        # found a plausible actual ball observation.
                        if stage == "contact_witness" and not view["proposals"]:
                            view[key] = []
                            continue
                        left, top = view["origin"]
                        width, height = view["extent"]
                        observations = rows(detector, frame[top:top + height, left:left + width],
                            index, index / metadata.fps, left, top)
                        view[key] = [p for p in observations if p["score"] >= (.35 if stage == "detail" else .5)]
                index += 1
                if index % 100 == 0:
                    status.update(stage=f"reverse_{stage}_pass", frames=index)
                    _write_json_atomic(OUT / "status.json", status)
                    print(status, flush=True)
        finally:
            capture.release()
        if index != metadata.frame_count:
            raise ValueError("Incomplete native video pass")
        _write_json_atomic(OUT / f"reverse-{stage}-cache.json", list(requests.values()))
        del detector
        gc.collect()
        torch.cuda.empty_cache()
    def verifier(head, digest):
        return BallCropVerifier(ROOT / head, ROOT / binding.backbone_path,
            expected_head_sha256=digest, expected_backbone_sha256=binding.backbone_sha256, device="cpu")
    old = verifier(binding.head_path, binding.head_sha256)
    partial = verifier(binding.partial_contact_head_path, binding.partial_contact_head_sha256)
    capture = cv2.VideoCapture(str(SOURCE))
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            request = requests.get(index)
            if request:
                normalized = normalize_partial_verifier_frame(frame)
                for view in request["views"]:
                    proposals = view["proposals"]
                    old_scores = old.score_boxes(frame, [p["bbox"] for p in proposals])
                    partial_scores = partial.score_boxes(normalized, [p["bbox"] for p in proposals])
                    view.update(old_scores=old_scores, partial_scores=partial_scores,
                        filtered=filter_native_view(proposals, view["support"], last_box=request["last_box"],
                            old_scores=old_scores, partial_scores=partial_scores))
            index += 1
    finally:
        capture.release()
    _write_json_atomic(OUT / "reverse-crop-evidence.json", list(requests.values()))
    recovery = MotionDetailRecovery(metadata.width, metadata.height, policy=policy)
    candidates = [dict(p, directions=["forward"]) for p in read_json(FORWARD / "candidates.json")]
    for index in reversed(range(metadata.frame_count)):
        elapsed = (metadata.frame_count - 1 - index) / metadata.fps
        if index + 1 in cuts:
            recovery.reset()
        existing = by_frame[index]
        reliable = [as_row(d) for d in existing if d.confidence >= .74]
        if reliable or not existing:
            observed = recovery.update(reliable, timestamp=elapsed,
                observe_crops=lambda center, index=index: [v["filtered"] for v in requests[index]["views"]])
            candidates.extend(dict(p, frame_index=index, timestamp_seconds=index / metadata.fps, directions=["reverse"])
                for p in observed if "motion_detail" in p)
    candidates = merge_directional_candidates(candidates)
    grouped = {p["frame_index"]: p for p in candidates}
    people = RecordedPeople(PEOPLE / "detections.jsonl")
    profile = fit_pitch_color_profile(SOURCE, metadata, config.field_filter)
    pitch = DynamicPitchRegionFilter(config.field_filter, profile, width=metadata.width, height=metadata.height, fps=metadata.fps)
    tracker = BallTracker(config.ball_tracking, frame_width=metadata.width, frame_height=metadata.height)
    capture = cv2.VideoCapture(str(SOURCE))
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index in cuts:
                pitch.reset()
            timestamp = index / metadata.fps
            participants = people.detect(frame, frame_index=index, timestamp_seconds=timestamp)
            row = grouped.get(index)
            native = []
            if row:
                x, y, w, h = row["bbox"]
                native = [Detection(f"native-{index}", index, timestamp, "ball", row["score"],
                    BoundingBox(x, y, x + w, y + h), role="ball")]
            accepted, _ = pitch.partition(participants + native, frame=frame, timestamp_seconds=timestamp)
            if row:
                row["on_field"] = any(d.detection_id == native[0].detection_id and d.participant_status == "on_field" for d in accepted)
                row["foot_zone"] = tracker._is_in_player_foot_zone(native[0], [d for d in accepted if d.label != "ball"])
            index += 1
    finally:
        capture.release()
    _write_json_atomic(OUT / "candidates.json", candidates)
    additions, evidence = confirm_bidirectional_native_candidates(baseline, candidates, cut_frames=cuts)
    candidate_all = sorted(baseline_all + additions, key=lambda d: (d.frame_index, d.detection_id))
    (OUT / "detections.jsonl").write_text("".join(json.dumps(d.to_dict(), sort_keys=True) + "\n" for d in candidate_all), encoding="utf-8")
    _write_json_atomic(OUT / "association-evidence.json", evidence)
    # First reviewed-label read, only after association is finalized.
    coco = read_json(ANN)
    mapping = {im["source_frame_index"]: im["id"] for im in coco["images"]}
    metrics = {}
    for name, stream in (("baseline", baseline), ("candidate", baseline + additions)):
        predictions = [dict(as_row(d), image_id=mapping[d.frame_index]) for d in stream if d.frame_index in mapping]
        metrics[name] = evaluate_ball_predictions(coco, predictions, thresholds=[.01])["best"]
    _write_json_atomic(OUT / "report.json", {"results": metrics, "new_observations": len(additions),
        "added_frame_indices": [d.frame_index for d in additions], "candidate_observations": len(candidates),
        "reverse_search_frames": len(requests), "elapsed_seconds": time.monotonic() - started,
        "baseline_observed_frames": len(baseline), "candidate_observed_frames": len(baseline) + len(additions),
        "method": "Frozen baseline, completed forward search replay; fresh reverse native crop detections and per-frame pitch gates. Checkpoints run in separate GPU passes. Actual two-scale two-checkpoint observations plus two classifier gates, same-track offline confirmation. No synthetic positions or truth coordinates.",
        "limits": "Only140/700 reviewed frames on reused development clip. Not an independent match or player test. All additions require visual audit. Future observations used; not live tracking."})
    import validate_partial_contact_runtime as renderer

    renderer.OUT = OUT
    renderer.audit_images(SOURCE, [as_row(d) for d in additions])
    if not all(sha256_file(Path(p)) == digest for p, digest in protected.items()):
        raise ValueError("Protected input changed")
    _write_json_atomic(OUT / "status.json", dict(status, status="completed", stage="scored_awaiting_visual_audit"))
    print({name: {k: m[k] for k in ("true_positives", "false_positives", "false_negatives")}
        for name, m in metrics.items()}, "new", len(additions), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    try:
        run()
    except BaseException as exc:
        _write_json_atomic(OUT / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    main()
