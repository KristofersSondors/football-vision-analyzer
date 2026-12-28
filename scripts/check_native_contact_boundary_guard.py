"""Matched frame-aware boundary-guard replay on frozen actual native observations."""

import json
from pathlib import Path

import cv2
from check_native_contact_video import ANN, ROOT, SOURCE, as_row
from check_partial_contact_with_people import PEOPLE, RecordedPeople

from football_vision.calibration import fit_pitch_color_profile
from football_vision.calibration.boundary_contrast import ContrastGuardPitchFilter
from football_vision.common.config import load_config
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.ingestion import probe_video
from football_vision.tracking import BallTracker
from football_vision.tracking.native_contact_offline import confirm_bidirectional_native_candidates
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

INFERRED = ROOT / "outputs/experiments/bidirectional-contact-video-20261027-resumed-v1"
OUT = ROOT / "outputs/experiments/native-boundary-guard-20261027-v2"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    config = load_config(ROOT / "configs/ball-partial-offline-research-v1.json")
    reference = read_json(ROOT / "outputs/experiments/partial-offline-video-20261026-v1/report.json")
    baseline_job = Path(reference["candidate_job"])
    candidates = read_json(INFERRED / "candidates.json")
    baseline_all = [Detection.from_dict(json.loads(line)) for line in (baseline_job / "detections.jsonl").read_text().splitlines()]
    baseline = [d for d in baseline_all if d.label == "ball" and d.track_id is not None]
    cuts = set(read_json(baseline_job / "manifest.json")["summaries"]["scene_cut_frames"])
    metadata = probe_video(SOURCE)
    protected = {str(p): sha256_file(p) for p in (SOURCE, ANN, INFERRED / "candidates.json", Path(__file__),
        ROOT / "src/football_vision/calibration/boundary_contrast.py", PEOPLE / "detections.jsonl",
        ROOT / "src/football_vision/tracking/native_contact_offline.py", baseline_job / "detections.jsonl")}
    _write_json_atomic(OUT / "frozen-policy.json", {"protected_inputs": protected,
        "change": "Reject far-boundary hypotheses with grass >=.85 on both sides of actual observed paint, or no local observed paint support. Near boundary and turf hull remain unchanged.",
        "new_detector_inference": False, "training_started": False, "default_model_changed": False,
        "final_test_opened": False, "confidence_thresholds_changed": False})
    people = RecordedPeople(PEOPLE / "detections.jsonl")
    profile = fit_pitch_color_profile(SOURCE, metadata, config.field_filter)
    pitch = ContrastGuardPitchFilter(config.field_filter, profile, width=metadata.width, height=metadata.height, fps=metadata.fps)
    tracker = BallTracker(config.ball_tracking, frame_width=metadata.width, frame_height=metadata.height)
    grouped = {p["frame_index"]: p for p in candidates}
    changes = []
    cap = cv2.VideoCapture(str(SOURCE))
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index in cuts:
                pitch.reset()
            timestamp = index / metadata.fps
            row, observed = grouped.get(index), []
            if row:
                x, y, w, h = row["bbox"]
                observed = [Detection(f"candidate-{index}", index, timestamp, "ball", row["score"],
                    BoundingBox(x, y, x + w, y + h), role="ball")]
            accepted, rejected = pitch.partition(people.detect(frame, frame_index=index, timestamp_seconds=timestamp) + observed,
                frame=frame, timestamp_seconds=timestamp)
            if row:
                status = next(d.participant_status for d in accepted + rejected if d.detection_id == observed[0].detection_id)
                new_on_field = status == "on_field"
                if new_on_field != row["on_field"]:
                    changes.append({"frame_index": index, "old_on_field": row["on_field"], "new_status": status,
                        "geometry": pitch.diagnostics()})
                row["on_field"] = new_on_field
                row["foot_zone"] = tracker._is_in_player_foot_zone(observed[0], [d for d in accepted if d.label != "ball"])
            index += 1
    finally:
        cap.release()
    if index != metadata.frame_count:
        raise ValueError("Incomplete field replay")
    added, evidence = confirm_bidirectional_native_candidates(baseline, candidates, cut_frames=cuts)
    complete = sorted(baseline_all + added, key=lambda d: (d.frame_index, d.detection_id))
    (OUT / "detections.jsonl").write_text("".join(json.dumps(d.to_dict(), sort_keys=True) + "\n" for d in complete), encoding="utf-8")
    _write_json_atomic(OUT / "candidates.json", candidates)
    _write_json_atomic(OUT / "association-evidence.json", evidence)
    _write_json_atomic(OUT / "field-changes.json", changes)
    # Read evaluation truth only after field gates and association are finalized.
    coco = read_json(ANN)
    mapping = {im["source_frame_index"]: im["id"] for im in coco["images"]}
    metrics = {}
    for name, stream in (("baseline", baseline), ("candidate", baseline + added)):
        predictions = [dict(as_row(d), image_id=mapping[d.frame_index]) for d in stream if d.frame_index in mapping]
        metrics[name] = evaluate_ball_predictions(coco, predictions, thresholds=[.01])["best"]
    _write_json_atomic(OUT / "report.json", {"results": metrics, "decoded_frames": index, "new_observations": len(added),
        "added_frame_indices": [d.frame_index for d in added], "baseline_observed_frames": len(baseline),
        "candidate_observed_frames": len(baseline) + len(added), "field_status_changes": len(changes),
        "field_filter_diagnostics": pitch.diagnostics(), "source_inference_report_sha256": sha256_file(INFERRED / "report.json"),
        "method": "Frozen actual two-checkpoint native observations and recorded people; no new model inference. Sequential field contrast guard and existing conservative association replay. Baseline observations preserved.",
        "limits": "Reused development source, only140 reviewed frames; all additions need visual audit. Not a fresh primary or people pass. No independent match claim."})
    import validate_partial_contact_runtime as renderer

    renderer.OUT = OUT
    renderer.audit_images(SOURCE, [as_row(d) for d in added])
    assert all(sha256_file(Path(p)) == digest for p, digest in protected.items())
    print({name: {k: m[k] for k in ("true_positives", "false_positives", "false_negatives")}
        for name, m in metrics.items()}, "partial", metrics["candidate"]["recall_by_ball_visibility"]["visible_partial"],
        "added", [d.frame_index for d in added], flush=True)
    _write_json_atomic(OUT / "status.json", {"status": "completed", "stage": "field_guard_replay_scored"})


if __name__ == "__main__":
    main()
