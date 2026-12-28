"""Controlled offline role swap; actual contact-model boxes, unchanged guards.

Cached detections are hash-bound genuine same-window inference, not new model
inference. Contact boxes get FRESH classifier scores. Truth is opened only after
all candidate streams exist. No score averaging, confidence uplift or new track.
"""

import copy
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import torch
from check_native_contact_confusers import frame_for
from check_native_contact_video import ANN, ROOT, SOURCE, as_row
from check_partial_contact_with_people import PEOPLE, RecordedPeople
from evaluate_native_context_trial import BEST, NEGATIVE, load_detections, replay_observations

from football_vision.calibration import fit_pitch_color_profile
from football_vision.calibration.boundary_contrast import ContrastGuardPitchFilter
from football_vision.common.config import load_config
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.ball_crop_verifier import BallCropVerifier
from football_vision.detection.confirmed_recovery import box_iou
from football_vision.detection.native_contact import filter_native_view
from football_vision.detection.partial_contact_detector import normalize_partial_verifier_frame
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

OUT = ROOT / "outputs/experiments/contact-output-native-20261027-v1"
TRAINED = ROOT / "outputs/experiments/trained-native-context-epoch-aware-20261027-v2"
VARIANTS = ("old_detail_witness", "trained_detail_witness")
HISTORICAL_MOTION_SOURCE = None
BASELINE_SEAL = ROOT / "outputs/experiments/native-contact-evidence-20261027.json"
OUTPUT_CACHE = None
CONSENSUS = False


def apply_scores(view, last_box, variant):
    witness = view[variant]
    return filter_native_view(view["proposals"], witness, last_box=last_box,
        old_scores=view["old_scores"], partial_scores=view["partial_scores"])


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.set_num_threads(4)
    config_path = ROOT / "configs/ball-partial-offline-research-v1.json"
    config = load_config(config_path)
    binding = config.corroborated_detail
    forward_path = ROOT / "outputs/experiments/native-contact-video-20261026-v1/crop-evidence.json"
    reverse_path = ROOT / "outputs/experiments/bidirectional-contact-video-20261027-resumed-v1/reverse-crop-evidence.json"
    anchor_job = Path(read_json(ROOT / "outputs/experiments/partial-offline-video-20261026-v1/report.json")["candidate_job"])
    old_seal = read_json(ROOT / "outputs/experiments/native-contact-evidence-20261027.json")
    trained_policy = read_json(TRAINED / "frozen-policy.json")
    baseline_seal = read_json(BASELINE_SEAL)
    for p in (BEST / "report.json", BEST / "detections.jsonl"):
        assert sha256_file(p) == baseline_seal["artifacts_sha256"][str(p.relative_to(ROOT))]
    for p in (reverse_path, NEGATIVE / "scored-cases.json"):
        assert sha256_file(p) == old_seal["artifacts_sha256"][str(p.relative_to(ROOT))]
    old_binding = read_json(reverse_path.parent / "frozen-policy.json")["protected_inputs"]
    assert sha256_file(forward_path) == old_binding[str(forward_path)]
    for path, digest in trained_policy["protected_inputs"].items():
        if sha256_file(Path(path)) != digest:
            # Detector caches were made with the original motion code. Only
            # permit a separately preserved, digest-matching historical file;
            # data, models and every other historical input must still match.
            assert Path(path) == ROOT / "src/football_vision/detection/motion_detail.py", path
            assert HISTORICAL_MOTION_SOURCE and sha256_file(HISTORICAL_MOTION_SOURCE) == digest, path
    code = [Path(__file__), ROOT / "scripts/evaluate_native_context_trial.py",
        ROOT / "src/football_vision/detection/native_contact.py",
        ROOT / "src/football_vision/detection/motion_detail.py",
        ROOT / "src/football_vision/tracking/native_contact_offline.py",
        ROOT / "src/football_vision/calibration/boundary_contrast.py"]
    inputs = code + [SOURCE, ANN, config_path, forward_path, reverse_path, BEST / "detections.jsonl",
        anchor_job / "detections.jsonl", NEGATIVE / "scored-cases.json",
        TRAINED / "native-model-cache.json", TRAINED / "negative-model-cache.json", PEOPLE / "detections.jsonl"]
    protected = {str(p): sha256_file(p) for p in inputs}
    if CONSENSUS:
        path = ROOT / "src/football_vision/detection/native_consensus.py"
        protected[str(path)] = sha256_file(path)
    output_digest = binding.partial_contact_witness_sha256
    fresh_requests = fresh_negatives = None
    if OUTPUT_CACHE:
        metadata = read_json(OUTPUT_CACHE / "provenance.json")
        assert metadata["status"] == "completed"
        for path, digest in metadata["protected_inputs"].items():
            assert sha256_file(Path(path)) == digest, path
        for filename, digest in metadata["cache_sha256"].items():
            assert sha256_file(OUTPUT_CACHE / filename) == digest
            protected[str(OUTPUT_CACHE / filename)] = digest
        output_digest = metadata["checkpoint_sha256"]
        protected.update(metadata["protected_inputs"])
        protected[str(OUTPUT_CACHE / "provenance.json")] = sha256_file(OUTPUT_CACHE / "provenance.json")
        fresh_requests = read_json(OUTPUT_CACHE / "native-model-cache.json")
        fresh_negatives = {c["case_id"]: c for c in read_json(OUTPUT_CACHE / "negative-model-cache.json")}
    if HISTORICAL_MOTION_SOURCE:
        protected[str(HISTORICAL_MOTION_SOURCE)] = sha256_file(HISTORICAL_MOTION_SOURCE)
    for path, digest in ((binding.detail_checkpoint_path, binding.detail_checkpoint_sha256),
        (binding.partial_contact_witness_path, binding.partial_contact_witness_sha256),
        (binding.head_path, binding.head_sha256), (binding.partial_contact_head_path, binding.partial_contact_head_sha256),
        (binding.backbone_path, binding.backbone_sha256)):
        assert sha256_file(ROOT / path) == digest
        protected[str(ROOT / path)] = digest
    trained_status = read_json(ROOT / "outputs/training-experiments/native-context-epoch-aware-20261027-v2/status.json")
    protected[trained_status["final_checkpoint"]] = trained_status["final_checkpoint_sha256"]
    for case in read_json(NEGATIVE / "scored-cases.json"):
        protected[case["path"]] = case["image_sha256"]
    assert all(sha256_file(Path(p)) == digest for p, digest in protected.items())
    _write_json_atomic(OUT / "frozen-policy.json", {"protected_inputs": protected, "variants": list(VARIANTS),
        "output_checkpoint": output_digest,
        "comparison": "Actual contact-model boxes, fresh paint/context scores; fixed corroborator for a new output model, or two corroborator controls on the original output model.",
        "confidence_changed": False, "foot_floor": .74, "recovery_floor": .6, "witness_floor": .5,
        "classifiers_floor": .5, "scale_floor": .35, "original_search_anchors": 506,
        "all_baseline_positions_preserved": True, "production_changed": False, "final_test_opened": False,
        "baseline_seal_sha256": sha256_file(BASELINE_SEAL),
        "extra_three_observation_route": CONSENSUS,
        "three_observation_policy": "Both output scales >=.74, IoU>=.5, both classifiers >=.5 on each output AND actual witness box; distinct checkpoint witness >=.5 in either same-frame scale at IoU>=.5. Field, size, short-anchor identity and adjacency guards remain unchanged." if CONSENSUS else None,
        "truth_used_for_search": False, "cached_model_boxes_not_fresh_inference": True})
    _write_json_atomic(OUT / "status.json", {"status": "running", "stage": "fresh_classifier_scores_on_contact_boxes"})
    old_views = {("forward", v["frame_index"], v["size"]): v for v in read_json(forward_path)}
    old_views.update({("reverse", r["frame_index"], v["size"]): v for r in read_json(reverse_path) for v in r["views"]})
    requests = read_json(TRAINED / "native-model-cache.json")
    for direction, planned in requests.items():
        for frame, request in planned.items():
            for view in request["views"]:
                old = old_views[(direction, int(frame), view["size"])]
                assert old["origin"] == view["origin"]
                view["trained_detail_witness"] = copy.deepcopy(view["proposals"])
                view["old_detail_witness"] = copy.deepcopy(old["proposals"])
                output_rows = view["old_support"]
                if fresh_requests:
                    fresh = fresh_requests[direction][frame]
                    fresh_view = next(v for v in fresh["views"] if v["size"] == view["size"])
                    assert fresh_view["origin"] == view["origin"] and fresh_view["extent"] == view["extent"]
                    output_rows = fresh_view["proposals"]
                view["proposals"] = [dict(p, output_checkpoint=output_digest) for p in output_rows if p["score"] >= .35]
                view.pop("old_support")
    negatives = read_json(TRAINED / "negative-model-cache.json")
    old_negative = {c["case_id"]: c for c in read_json(NEGATIVE / "scored-cases.json")}
    for case in negatives:
        assert sha256_file(Path(case["path"])) == case["image_sha256"]
        protected[case["path"]] = case["image_sha256"]
        for view, old in zip(case["views"], old_negative[case["case_id"]]["views"], strict=True):
            assert view["origin"] == old["origin"]
            view["trained_detail_witness"] = copy.deepcopy(view["proposals"])
            view["old_detail_witness"] = copy.deepcopy(old["proposals"])
            output_rows = old["support"]
            if fresh_negatives:
                fresh_view = next(v for v in fresh_negatives[case["case_id"]]["views"] if v["size"] == view["size"])
                assert fresh_view["origin"] == view["origin"] and fresh_view["extent"] == view["extent"]
                output_rows = fresh_view["proposals"]
            view["proposals"] = [dict(p, output_checkpoint=output_digest) for p in output_rows if p["score"] >= .35]
    def verifier(head, digest):
        return BallCropVerifier(ROOT / head, ROOT / binding.backbone_path,
            expected_head_sha256=digest, expected_backbone_sha256=binding.backbone_sha256, device="cpu")
    paint = verifier(binding.head_path, binding.head_sha256)
    partial = verifier(binding.partial_contact_head_path, binding.partial_contact_head_sha256)
    def score(frame, normalized, view):
        boxes = [p["bbox"] for p in view["proposals"]]
        view["old_scores"] = paint.score_boxes(frame, boxes)
        view["partial_scores"] = partial.score_boxes(normalized, boxes)
        if CONSENSUS:
            boxes = [p["bbox"] for p in view["trained_detail_witness"]]
            view["witness_old_scores"] = paint.score_boxes(frame, boxes)
            view["witness_partial_scores"] = partial.score_boxes(normalized, boxes)
    capture = cv2.VideoCapture(str(SOURCE))
    index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if any(str(index) in plans for plans in requests.values()):
                normalized = normalize_partial_verifier_frame(frame)
                for plans in requests.values():
                    if str(index) in plans:
                        for view in plans[str(index)]["views"]:
                            score(frame, normalized, view)
            index += 1
    finally:
        capture.release()
    metadata = probe_video(SOURCE)
    assert index == metadata.frame_count
    for case in negatives:
        frame = frame_for(case)
        normalized = normalize_partial_verifier_frame(frame)
        for view in case["views"]:
            score(frame, normalized, view)
    _write_json_atomic(OUT / "contact-box-scores.json", requests)
    _write_json_atomic(OUT / "negative-contact-box-scores.json", negatives)
    best_all = load_detections(BEST / "detections.jsonl")
    best_balls = [d for d in best_all if d.label == "ball" and d.track_id is not None]
    existing = {d.frame_index: d for d in best_balls}
    anchor_rows = [d for d in load_detections(anchor_job / "detections.jsonl") if d.label == "ball" and d.track_id is not None]
    anchors = defaultdict(list)
    for d in anchor_rows:
        anchors[d.frame_index].append(d)
    cuts = set(read_json(anchor_job / "manifest.json")["summaries"]["scene_cut_frames"])
    all_candidates = {}
    for variant in VARIANTS:
        data = copy.deepcopy(requests)
        for plans in data.values():
            for request in plans.values():
                for view in request["views"]:
                    view["filtered"] = apply_scores(view, request["last_box"], variant)
                if CONSENSUS:
                    from football_vision.detection.native_consensus import three_observation_views

                    extras = three_observation_views(request["views"], last_box=request["last_box"],
                        output_checkpoint=output_digest, witness_checkpoint=trained_status["final_checkpoint_sha256"])
                    for view, extra in zip(request["views"], extras, strict=True):
                        view["filtered"] += [p for p in extra if not any(q["bbox"] == p["bbox"] and q["score"] == p["score"] for q in view["filtered"])]
        candidates = merge_directional_candidates([p for direction in data
            for p in replay_observations(anchors, metadata, cuts, direction, {int(k): v for k, v in data[direction].items()})])
        conflicts = {p["frame_index"] for p in candidates if p["frame_index"] in existing
            and box_iou(p["bbox"], as_row(existing[p["frame_index"]])["bbox"]) < .5}
        all_candidates[variant] = [p for p in candidates if p["frame_index"] not in conflicts]
        print(variant, "motion candidates", len(all_candidates[variant]), "conflicts", sorted(conflicts), flush=True)
    people = RecordedPeople(PEOPLE / "detections.jsonl")
    profile = fit_pitch_color_profile(SOURCE, metadata, config.field_filter)
    pitch = ContrastGuardPitchFilter(config.field_filter, profile, width=metadata.width, height=metadata.height, fps=metadata.fps)
    tracker = BallTracker(config.ball_tracking, frame_width=metadata.width, frame_height=metadata.height)
    by_frame = defaultdict(list)
    for variant, candidates in all_candidates.items():
        for row in candidates:
            by_frame[row["frame_index"]].append((variant, row))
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
            observations = []
            for variant, row in by_frame[index]:
                x, y, w, h = row["bbox"]
                observations.append(Detection(f"contact-output-{variant}-{index}", index, timestamp,
                    "ball", row["score"], BoundingBox(x, y, x + w, y + h), role="ball"))
            accepted, _ = pitch.partition(people.detect(frame, frame_index=index, timestamp_seconds=timestamp) + observations,
                frame=frame, timestamp_seconds=timestamp)
            accepted_ids = {d.detection_id for d in accepted if d.participant_status == "on_field"}
            for (_, row), observed in zip(by_frame[index], observations, strict=True):
                row["on_field"] = observed.detection_id in accepted_ids
                row["foot_zone"] = tracker._is_in_player_foot_zone(observed, [d for d in accepted if d.label != "ball"])
            index += 1
    finally:
        capture.release()
    assert index == metadata.frame_count
    streams, reports = {}, {}
    for variant, candidates in all_candidates.items():
        destination = OUT / variant
        destination.mkdir()
        confirmed, evidence = confirm_bidirectional_native_candidates(anchor_rows, candidates, cut_frames=cuts)
        added = [d for d in confirmed if d.frame_index not in existing]
        streams[variant] = best_balls + added
        complete = sorted(best_all + added, key=lambda d: (d.frame_index, d.detection_id))
        (destination / "detections.jsonl").write_text("".join(json.dumps(d.to_dict(), sort_keys=True) + "\n" for d in complete), encoding="utf-8")
        _write_json_atomic(destination / "candidates.json", candidates)
        _write_json_atomic(destination / "association-evidence.json", evidence)
        false_cases = []
        for case in negatives:
            accepted_views = []
            for view in case["views"]:
                passed = []
                for p, a, b in zip(view["proposals"], view["old_scores"], view["partial_scores"], strict=True):
                    passed.extend(filter_native_view([p], view[variant], last_box=p["bbox"], old_scores=[a], partial_scores=[b]))
                accepted_views.append(passed)
            if CONSENSUS:
                from football_vision.detection.native_consensus import three_observation_views

                extra = three_observation_views(case["views"], last_box=None,
                    output_checkpoint=output_digest, witness_checkpoint=trained_status["final_checkpoint_sha256"])
                for accepted, added_rows in zip(accepted_views, extra, strict=True):
                    accepted += added_rows
            survivors = [p for i, view in enumerate(accepted_views) for p in view if p["score"] >= .6
                and box_iou(p["bbox"], case["hazard"]) >= .1 and any(q["score"] >= .35
                    and box_iou(p["bbox"], q["bbox"]) >= .25 for q in accepted_views[1 - i])]
            if survivors:
                false_cases.append({"case_id": case["case_id"], "survivors": survivors})
        reports[variant] = {"new_observations": len(added), "added_frame_indices": [d.frame_index for d in added],
            "observed_frames": len(streams[variant]), "negative_spatial_false_cases": false_cases,
            "negative_case_count": len(negatives)}
        import validate_partial_contact_runtime as renderer

        renderer.OUT = destination
        renderer.audit_images(SOURCE, [as_row(d) for d in added])
    # No ground-truth coordinates are available to the search/selection above.
    coco = read_json(ANN)
    mapping = {im["source_frame_index"]: im["id"] for im in coco["images"]}
    metrics = {name: evaluate_ball_predictions(coco, [dict(as_row(d), image_id=mapping[d.frame_index])
        for d in stream if d.frame_index in mapping], thresholds=[.01])["best"]
        for name, stream in {"baseline": best_balls, **streams}.items()}
    a = metrics["baseline"]
    for variant, r in reports.items():
        b = metrics[variant]
        r["metrics"] = b
        r["development_gate_passed"] = (b["true_positives"] > a["true_positives"] and b["false_positives"] <= a["false_positives"]
            and b["recall_by_ball_visibility"]["visible_partial"]["true_positives"] > a["recall_by_ball_visibility"]["visible_partial"]["true_positives"]
            and not r["negative_spatial_false_cases"])
        _write_json_atomic(OUT / variant / "report.json", r)
    report = {"baseline": a, "variants": reports, "elapsed_seconds": time.monotonic() - started,
        "limits": "Cached actual model boxes with fresh classifier and field checks. Reused development video; targeted21 spatial negatives are not a universal safety test. Default unchanged; all new observations require visual audit. Correlated detectors are not independent probabilities."}
    _write_json_atomic(OUT / "report.json", report)
    assert all(sha256_file(Path(p)) == digest for p, digest in protected.items())
    _write_json_atomic(OUT / "status.json", {"status": "completed", "stage": "awaiting_visual_audit"})
    for variant, r in reports.items():
        print(variant, {k: r["metrics"][k] for k in ("true_positives", "false_positives", "false_negatives")},
            "partial", r["metrics"]["recall_by_ball_visibility"]["visible_partial"], "new", r["new_observations"],
            "negative", len(r["negative_spatial_false_cases"]), "gate", r["development_gate_passed"], flush=True)


if __name__ == "__main__":
    main()
