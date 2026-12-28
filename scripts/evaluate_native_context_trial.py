"""Evaluate the trained native specialist without replacing any current output.

Fresh trained-model pixels, immutable contact-checkpoint native witnesses,
fresh classifier/field checks, same conservative motion/association policy.
"""

import gc
import json
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import torch
from check_native_contact_confusers import frame_for
from check_native_contact_video import ANN, ROOT, SOURCE, as_row
from check_partial_contact_with_people import PEOPLE, RecordedPeople
from prepare_native_context_trial import OUT as TRAINED
from run_motion_detail_replay import rows

from football_vision.calibration import fit_pitch_color_profile
from football_vision.calibration.boundary_contrast import ContrastGuardPitchFilter
from football_vision.common.config import load_config
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.ball_crop_verifier import BallCropVerifier
from football_vision.detection.confirmed_recovery import box_iou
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

OUT = ROOT / "outputs/experiments/trained-native-context-20261027-v1"
BEST = ROOT / "outputs/experiments/native-boundary-guard-20261027-v2"
NEGATIVE = ROOT / "outputs/experiments/native-contact-confusers-20261027-v1"


def load_detections(path):
    return [Detection.from_dict(json.loads(line)) for line in path.read_text().splitlines()]


def plan_windows(anchor_frames, metadata, cuts, direction, witnesses):
    recovery = MotionDetailRecovery(metadata.width, metadata.height, policy=MotionDetailPolicy(primary_floor=.74))
    requests = {}
    indices = range(metadata.frame_count) if direction == "forward" else reversed(range(metadata.frame_count))
    for index in indices:
        timestamp = index / metadata.fps if direction == "forward" else (metadata.frame_count - 1 - index) / metadata.fps
        if (index if direction == "forward" else index + 1) in cuts:
            recovery.reset()
        existing = anchor_frames.get(index, [])
        reliable = [as_row(d) for d in existing if d.confidence >= .74]
        def capture(center, index=index, timestamp=timestamp):
            request = {"frame_index": index, "direction": direction, "search_time": timestamp,
                "center": list(center), "last_box": list(recovery.history[-1][1]), "views": []}
            for size in (320, 640):
                width, height = min(size, metadata.width), min(size, metadata.height)
                left = max(0, min(metadata.width - width, round(center[0] - width / 2)))
                top = max(0, min(metadata.height - height, round(center[1] - height / 2)))
                old = witnesses[(index, size)]
                if old["origin"] != [left, top]:
                    raise ValueError("Frozen old witness comes from another native window")
                request["views"].append({"size": size, "origin": [left, top], "extent": [width, height],
                    "old_support": old["support"]})
            requests[index] = request
            return [[], []]
        if reliable or not existing:
            recovery.update(reliable, timestamp=timestamp, observe_crops=capture)
    return requests


def replay_observations(anchor_frames, metadata, cuts, direction, requests):
    recovery = MotionDetailRecovery(metadata.width, metadata.height, policy=MotionDetailPolicy(primary_floor=.74))
    candidates = []
    indices = range(metadata.frame_count) if direction == "forward" else reversed(range(metadata.frame_count))
    for index in indices:
        timestamp = index / metadata.fps if direction == "forward" else (metadata.frame_count - 1 - index) / metadata.fps
        if (index if direction == "forward" else index + 1) in cuts:
            recovery.reset()
        existing = anchor_frames.get(index, [])
        reliable = [as_row(d) for d in existing if d.confidence >= .74]
        if reliable or not existing:
            observations = recovery.update(reliable, timestamp=timestamp,
                observe_crops=lambda center, index=index: [v["filtered"] for v in requests[index]["views"]])
            candidates.extend(dict(p, frame_index=index, timestamp_seconds=index / metadata.fps, directions=[direction])
                for p in observations if "motion_detail" in p)
    return candidates


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    trained = read_json(TRAINED / "status.json")
    if trained.get("status") != "completed":
        raise ValueError("Training must complete before GPU evaluation")
    checkpoint = Path(trained["final_checkpoint"])
    if sha256_file(checkpoint) != trained["final_checkpoint_sha256"]:
        raise ValueError("Fixed final training epoch changed")
    config_file = ROOT / "configs/ball-partial-offline-research-v1.json"
    config = load_config(config_file)
    binding = config.corroborated_detail
    anchor_job = Path(read_json(ROOT / "outputs/experiments/partial-offline-video-20261026-v1/report.json")["candidate_job"])
    anchor_rows = [d for d in load_detections(anchor_job / "detections.jsonl") if d.label == "ball" and d.track_id is not None]
    best_all = load_detections(BEST / "detections.jsonl")
    best_balls = [d for d in best_all if d.label == "ball" and d.track_id is not None]
    existing = {d.frame_index: d for d in best_balls}
    anchors = defaultdict(list)
    for d in anchor_rows:
        anchors[d.frame_index].append(d)
    metadata = probe_video(SOURCE)
    cuts = set(read_json(anchor_job / "manifest.json")["summaries"]["scene_cut_frames"])
    forward_cache = ROOT / "outputs/experiments/native-contact-video-20261026-v1/crop-evidence.json"
    reverse_cache = ROOT / "outputs/experiments/bidirectional-contact-video-20261027-resumed-v1/reverse-crop-evidence.json"
    sealed = read_json(ROOT / "outputs/experiments/native-contact-evidence-20261027.json")
    for path in (BEST / "report.json", BEST / "detections.jsonl", reverse_cache, NEGATIVE / "scored-cases.json"):
        if sha256_file(path) != sealed["artifacts_sha256"][str(path.relative_to(ROOT))]:
            raise ValueError(f"Previously sealed observations changed: {path}")
    previous_bindings = read_json(reverse_cache.parent / "frozen-policy.json")["protected_inputs"]
    if sha256_file(forward_cache) != previous_bindings[str(forward_cache)]:
        raise ValueError("Frozen forward-window observations changed")
    witnesses = {("forward", p["frame_index"], p["size"]): p for p in read_json(forward_cache)}
    for request in read_json(reverse_cache):
        for view in request["views"]:
            witnesses[("reverse", request["frame_index"], view["size"])] = view
    requests = {direction: plan_windows(anchors, metadata, cuts, direction,
        {(f, size): row for (d, f, size), row in witnesses.items() if d == direction}) for direction in ("forward", "reverse")}
    negatives = read_json(NEGATIVE / "scored-cases.json")
    for case in negatives:
        for view in case["views"]:
            view["old_support"] = view["support"]
    protected = {str(p): sha256_file(p) for p in (checkpoint, config_file, ANN, SOURCE, Path(__file__),
        BEST / "report.json", BEST / "detections.jsonl", anchor_job / "detections.jsonl",
        forward_cache, reverse_cache, NEGATIVE / "scored-cases.json", PEOPLE / "detections.jsonl",
        ROOT / "src/football_vision/detection/native_contact.py", ROOT / "src/football_vision/detection/motion_detail.py",
        ROOT / "src/football_vision/tracking/native_contact_offline.py", ROOT / "src/football_vision/calibration/boundary_contrast.py")}
    for case in negatives:
        assert sha256_file(Path(case["path"])) == case["image_sha256"]
        protected[case["path"]] = case["image_sha256"]
    _write_json_atomic(OUT / "frozen-policy.json", {"protected_inputs": protected,
        "checkpoint_sha256": trained["final_checkpoint_sha256"], "foot_confidence_floor": .74,
        "detector_recovery_floor": .6, "both_verifier_floors": .5, "old_checkpoint_witness_floor": .5,
        "unchanged_contact_witness_sha256": binding.partial_contact_witness_sha256, "new_identity_started": False,
        "current_528_observations_preserved": True, "recovered_positions_do_not_extend_search_budget": True,
        "search_anchors": "Original506 baseline only; current recovered22 never renew the search budget.",
        "evaluation": "Fixed final epoch, identical bounded windows. No reviewed coordinates choose video crops. Targeted negative windows are evaluation-only.",
        "production_changed": False, "final_test_opened": False})
    _write_json_atomic(OUT / "status.json", {"status": "running", "stage": "fresh_trained_native_inference"})
    started = time.monotonic()
    detector = RFDETRDetector(replace(config.ball_detector, checkpoint_path=str(checkpoint), threshold=.35,
        class_thresholds={0: .35}, inference_resolution=896, tiled_class_ids=[]))
    capture = cv2.VideoCapture(str(SOURCE))
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            for direction_requests in requests.values():
                request = direction_requests.get(index)
                if request:
                    for view in request["views"]:
                        left, top = view["origin"]
                        width, height = view["extent"]
                        view["proposals"] = rows(detector, frame[top:top + height, left:left + width], index, index / metadata.fps, left, top)
            index += 1
            if index % 100 == 0:
                print("trained native frames", index, flush=True)
    finally:
        capture.release()
    assert index == metadata.frame_count
    _write_json_atomic(OUT / "native-model-cache.json", requests)
    for i, case in enumerate(negatives):
        frame = frame_for(case)
        for view in case["views"]:
            left, top = view["origin"]
            width, height = view["extent"]
            view["proposals"] = rows(detector, frame[top:top + height, left:left + width], i, 0., left, top)
    _write_json_atomic(OUT / "negative-model-cache.json", negatives)
    del detector
    gc.collect()
    torch.cuda.empty_cache()
    def verifier(head, digest):
        return BallCropVerifier(ROOT / head, ROOT / binding.backbone_path,
            expected_head_sha256=digest, expected_backbone_sha256=binding.backbone_sha256, device="cpu")
    old = verifier(binding.head_path, binding.head_sha256)
    partial = verifier(binding.partial_contact_head_path, binding.partial_contact_head_sha256)
    def score_view(frame, normalized, view, last_box):
        proposed = view["proposals"]
        a = old.score_boxes(frame, [p["bbox"] for p in proposed])
        b = partial.score_boxes(normalized, [p["bbox"] for p in proposed])
        view.update(old_scores=a, partial_scores=b,
            filtered=filter_native_view(proposed, view["old_support"], last_box=last_box, old_scores=a, partial_scores=b))
    capture = cv2.VideoCapture(str(SOURCE))
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if any(index in request for request in requests.values()):
                normalized = normalize_partial_verifier_frame(frame)
                for direction_requests in requests.values():
                    if index in direction_requests:
                        request = direction_requests[index]
                        for view in request["views"]:
                            score_view(frame, normalized, view, request["last_box"])
            index += 1
    finally:
        capture.release()
    _write_json_atomic(OUT / "native-scored-cache.json", requests)
    candidates = merge_directional_candidates([p for direction in requests for p in replay_observations(anchors, metadata, cuts, direction, requests[direction])])
    conflicts = [p["frame_index"] for p in candidates if p["frame_index"] in existing
        and box_iou(p["bbox"], as_row(existing[p["frame_index"]])["bbox"]) < .5]
    candidates = [p for p in candidates if p["frame_index"] not in conflicts]
    people = RecordedPeople(PEOPLE / "detections.jsonl")
    profile = fit_pitch_color_profile(SOURCE, metadata, config.field_filter)
    pitch = ContrastGuardPitchFilter(config.field_filter, profile, width=metadata.width, height=metadata.height, fps=metadata.fps)
    tracker = BallTracker(config.ball_tracking, frame_width=metadata.width, frame_height=metadata.height)
    by_frame = {p["frame_index"]: p for p in candidates}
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
            row, observed = by_frame.get(index), []
            if row:
                x, y, w, h = row["bbox"]
                observed = [Detection(f"new-native-{index}", index, timestamp, "ball", row["score"], BoundingBox(x, y, x + w, y + h), role="ball")]
            accepted, _ = pitch.partition(people.detect(frame, frame_index=index, timestamp_seconds=timestamp) + observed,
                frame=frame, timestamp_seconds=timestamp)
            if row:
                row["on_field"] = any(d.detection_id == observed[0].detection_id and d.participant_status == "on_field" for d in accepted)
                row["foot_zone"] = tracker._is_in_player_foot_zone(observed[0], [d for d in accepted if d.label != "ball"])
            index += 1
    finally:
        capture.release()
    _write_json_atomic(OUT / "candidates.json", candidates)
    confirmed, association = confirm_bidirectional_native_candidates(anchor_rows, candidates, cut_frames=cuts)
    added = [d for d in confirmed if d.frame_index not in existing]
    complete = sorted(best_all + added, key=lambda d: (d.frame_index, d.detection_id))
    (OUT / "detections.jsonl").write_text("".join(json.dumps(d.to_dict(), sort_keys=True) + "\n" for d in complete), encoding="utf-8")
    _write_json_atomic(OUT / "association-evidence.json", association)
    false_cases = []
    for case in negatives:
        frame = frame_for(case)
        normalized = normalize_partial_verifier_frame(frame)
        for view in case["views"]:
            filtered = []
            a = old.score_boxes(frame, [p["bbox"] for p in view["proposals"]])
            b = partial.score_boxes(normalized, [p["bbox"] for p in view["proposals"]])
            for p, old_score, partial_score in zip(view["proposals"], a, b, strict=True):
                filtered.extend(filter_native_view([p], view["old_support"], last_box=p["bbox"], old_scores=[old_score], partial_scores=[partial_score]))
            view.update(old_scores=a, partial_scores=b, filtered=filtered)
        surviving = [p for i, view in enumerate(case["views"]) for p in view["filtered"]
            if p["score"] >= .6 and box_iou(p["bbox"], case["hazard"]) >= .1 and any(q["score"] >= .35
                and box_iou(p["bbox"], q["bbox"]) >= .25 for q in case["views"][1 - i]["filtered"])]
        if surviving:
            false_cases.append({"case_id": case["case_id"], "survivors": surviving})
    _write_json_atomic(OUT / "negative-scored-cache.json", negatives)
    # Evaluation truth is read only after all video outputs and selections exist.
    coco = read_json(ANN)
    mapping = {im["source_frame_index"]: im["id"] for im in coco["images"]}
    metrics = {}
    for name, stream in (("baseline", best_balls), ("candidate", best_balls + added)):
        predictions = [dict(as_row(d), image_id=mapping[d.frame_index]) for d in stream if d.frame_index in mapping]
        metrics[name] = evaluate_ball_predictions(coco, predictions, thresholds=[.01])["best"]
    a, b = metrics["baseline"], metrics["candidate"]
    passed = (b["true_positives"] > a["true_positives"] and b["false_positives"] <= a["false_positives"]
        and b["recall_by_ball_visibility"]["visible_partial"]["true_positives"] > a["recall_by_ball_visibility"]["visible_partial"]["true_positives"]
        and not false_cases)
    _write_json_atomic(OUT / "report.json", {"results": metrics, "new_observations": len(added),
        "added_frame_indices": [d.frame_index for d in added], "baseline_observed_frames": len(best_balls),
        "candidate_observed_frames": len(best_balls) + len(added), "conflicting_existing_frame_candidates_removed": conflicts,
        "negative_spatial_false_cases": false_cases, "negative_case_count": len(negatives),
        "development_gate_passed": passed, "elapsed_seconds": time.monotonic() - started,
        "method": "Fresh final-epoch native detail detector replaces the old detail expert; contact-checkpoint native witness, verifiers and pitch gates stay unchanged. Identical original506 search-anchor budget. Current528 observations preserved; only new observed positions may be added.",
        "limits": "Reused development clip and targeted21-case spatial negative screen, not a new-match benchmark. Assistant audit still required. No automatic default promotion or primary detector replacement."})
    import validate_partial_contact_runtime as renderer

    renderer.OUT = OUT
    renderer.audit_images(SOURCE, [as_row(d) for d in added])
    assert all(sha256_file(Path(p)) == digest for p, digest in protected.items())
    _write_json_atomic(OUT / "status.json", {"status": "completed", "stage": "trained_candidate_scored_awaiting_visual_audit", "development_gate_passed": passed})
    print({name: {k: m[k] for k in ("true_positives", "false_positives", "false_negatives")}
        for name, m in metrics.items()}, "partial", b["recall_by_ball_visibility"]["visible_partial"],
        "new", len(added), "negative cases accepted", len(false_cases), "gate", passed, flush=True)


if __name__ == "__main__":
    main()
