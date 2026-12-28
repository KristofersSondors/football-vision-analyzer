"""Seal failed training trials, repaired sampling and the modest ranking gain."""

import json
import shutil
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import cv2

from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/native-context-ranking-evidence-20261027.json"
SNAPSHOT = ROOT / "outputs/experiments/native-context-ranking-source-20261027-v1"
RANKED = ROOT / "outputs/experiments/contact-output-ranked-20261027-v2"
SELECTED = RANKED / "trained_detail_witness"
FEET = ROOT / "outputs/experiments/contact-output-feet40-20261027-v1"
BEFORE = ROOT / "outputs/experiments/native-boundary-guard-20261027-v2"


def main():
    if OUT.exists() or SNAPSHOT.exists():
        raise ValueError("Sealed evidence and source snapshot must be new")
    report = read_json(SELECTED / "report.json")
    assert report["development_gate_passed"] and report["added_frame_indices"] == [320, 324]
    assert not report["negative_spatial_false_cases"]
    assert read_json(FEET / "report.json")["flagged_count"] == 0
    suites = ET.parse(RANKED / "tests.xml").getroot().findall(".//testsuite")
    tests = {key: sum(int(s.attrib.get(key, 0)) for s in suites) for key in ("tests", "errors", "failures", "skipped")}
    assert tests["tests"] == 677 and tests["errors"] == tests["failures"] == 0
    assert read_json(RANKED / "lint.json") == []
    original = [json.loads(line) for line in (BEFORE / "detections.jsonl").read_text().splitlines()]
    final = [json.loads(line) for line in (SELECTED / "detections.jsonl").read_text().splitlines()]
    mapped = {r["detection_id"]: r for r in final}
    assert len(mapped) == len(final) and all(mapped[r["detection_id"]] == r for r in original)
    actual_new = [r for r in final if r["detection_id"] not in {d["detection_id"] for d in original}]
    assert [r["frame_index"] for r in actual_new] == [320, 324]
    scored = read_json(RANKED / "contact-box-scores.json")
    for row in actual_new:
        b = row["bbox"]
        box = [b["x1"], b["y1"], b["x2"] - b["x1"], b["y2"] - b["y1"]]
        actual = [p for plans in scored.values() for request in plans.values() if request["frame_index"] == row["frame_index"]
            for view in request["views"] for p in view["proposals"]]
        assert any(p["bbox"] == box and p["score"] == row["confidence"] for p in actual)
    association = read_json(SELECTED / "association-evidence.json")
    assert all(not e["position_interpolated"] and not e["confidence_changed"] for e in association)
    visual = {"reviewer": "assistant visual inspection, not human approval",
        "observations": [{"frame_index": frame, "accepted": True,
            "note": "Actual visible patterned ball beside/behind right leg; neighboring frames show the same ball emerging. Box does not mark the boot.",
            "image_sha256": sha256_file(SELECTED / f"temporal-audit/frame-{frame}.png")} for frame in (320, 324)],
        "foot_region_pages": {str(p.name): sha256_file(p) for p in sorted(FEET.glob("foot-audit-*.png"))},
        "foot_region_review": "All40 targets visually inspected. No obvious visible ball in target. Most are boots/lower legs; foot321,257,726 include occluded feet or other-player head/body, not isolated boot truth.",
        "penalty_and_known_leg_targets_visually_inspected": 21,
        "new_human_training_truth": False, "training_admission": False}
    _write_json_atomic(SELECTED / "assistant-visual-audit.json", visual)
    video = SELECTED / "comparison-browser.mp4"
    capture = cv2.VideoCapture(str(video))
    assert capture.isOpened() and capture.get(cv2.CAP_PROP_FRAME_COUNT) == 700
    assert capture.get(cv2.CAP_PROP_FPS) == 25
    assert capture.get(cv2.CAP_PROP_FRAME_WIDTH) == 1920 and capture.get(cv2.CAP_PROP_FRAME_HEIGHT) == 600
    capture.release()
    training = {}
    weights = {}
    for name in ("native-context-20261027-v1", "native-context-epoch-aware-20261027-v2"):
        folder = ROOT / "outputs/training-experiments" / name
        status = read_json(folder / "status.json")
        assert status["status"] == "completed"
        weights[status["final_checkpoint"]] = status["final_checkpoint_sha256"]
        training[name] = {"run_id": status["run_id"], "checkpoint_sha256": status["final_checkpoint_sha256"],
            "draw_audit": read_json(folder / "native-crop-integrity-audit.json"),
            "measured_incremental_tracking_gain": False}
    for policy_file in (RANKED / "frozen-policy.json", FEET / "frozen-policy.json"):
        for path, digest in read_json(policy_file)["protected_inputs"].items():
            assert sha256_file(Path(path)) == digest, path
            if path.endswith((".pth", ".pt")):
                weights[path] = digest
    assert all(sha256_file(Path(path)) == digest for path, digest in weights.items())
    source_files = ["README.md", "docs/experiments/2026-10-27-native-context-training.md",
        "src/football_vision/training/balanced_sampling.py", "src/football_vision/training/native_context.py",
        "src/football_vision/detection/motion_detail.py", "src/football_vision/detection/native_contact.py",
        "src/football_vision/tracking/native_contact_offline.py", "src/football_vision/calibration/boundary_contrast.py",
        "scripts/train_rfdetr.py", "scripts/prepare_native_context_trial.py", "scripts/run_native_context_training.py",
        "scripts/audit_native_context_training.py", "scripts/evaluate_native_context_trial.py",
        "scripts/run_epoch_aware_native_trial.py", "scripts/evaluate_epoch_aware_native_trial.py",
        "scripts/audit_remaining_native_partials.py", "scripts/inspect_trained_native_partial_gates.py",
        "scripts/evaluate_contact_output_native.py", "scripts/evaluate_contact_output_ranked.py",
        "scripts/screen_native_contact_feet.py", "scripts/render_native_contact_comparison.py",
        "scripts/seal_native_context_ranking_evidence.py", "tests/unit/test_balanced_sampling.py",
        "tests/unit/test_native_context_training.py", "tests/unit/test_motion_detail.py",
        "configs/training/rfdetr-small-native-context-2ep-v1.json",
        "configs/training/rfdetr-small-native-context-epoch-aware-2ep-v2.json"]
    SNAPSHOT.mkdir(parents=True, exist_ok=False)
    for relative in source_files:
        destination = SNAPSHOT / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    folders = [RANKED, FEET, ROOT / "outputs/experiments/contact-output-native-20261027-v1",
        ROOT / "outputs/experiments/trained-native-context-20261027-v1",
        ROOT / "outputs/experiments/trained-native-context-epoch-aware-20261027-v2",
        ROOT / "outputs/training-experiments/native-context-20261027-v1",
        ROOT / "outputs/training-experiments/native-context-epoch-aware-20261027-v2",
        ROOT / "outputs/diagnostics/remaining-native-partials-20261027-v1",
        ROOT / "outputs/diagnostics/trained-native-partial-gates-20261027-v1"]
    artifacts = {str(p.relative_to(ROOT)): sha256_file(p) for folder in folders for p in sorted(folder.rglob("*"))
        if p.is_file() and p.suffix not in (".pth", ".pt") and "__pycache__" not in p.parts}
    a = read_json(RANKED / "report.json")["baseline"]
    b = report["metrics"]
    _write_json_atomic(OUT, {"created_at": datetime.now(UTC).isoformat(),
        "decision": "Retain a separate offline research checkpoint; default unchanged. Architecture gain, not demonstrated gain from the new training weights.",
        "metrics": {name: {"true_positives": m["true_positives"], "false_positives": m["false_positives"],
            "false_negatives": m["false_negatives"], "partial_true_positives": m["recall_by_ball_visibility"]["visible_partial"]["true_positives"]}
            for name, m in (("previous_best", a), ("candidate", b))},
        "reviewed_frames": 140, "decoded_frames": 700, "partial_balls": 17,
        "previous_observed_frames": 528, "candidate_observed_frames": 530, "added_frames": [320, 324],
        "all_previous_positions_scores_preserved": True, "confidence_uplift_or_interpolation": False,
        "all_additions_assistant_visually_inspected": True, "new_human_training_truth": False,
        "training_trials": training, "verification": tests, "targeted_penalty_leg_screen": {"cases": 21, "false_acceptances": 0},
        "expanded_foot_body_screen": {"cases": 40, "flagged_targets": 0, "publisher_labels_unreviewed": True},
        "development_gate_passed": True, "production_default_changed": False, "final_test_opened": False,
        "cached_actual_detector_boxes_reused": True, "fresh_classifier_and_field_checks": True,
        "offline_future_observations_used": True, "weights_sha256": weights,
        "source_snapshot": str(SNAPSHOT.relative_to(ROOT)),
        "source_sha256": {p: sha256_file(ROOT / p) for p in source_files}, "artifacts_sha256": artifacts,
        "limits": "Small gain on a repeatedly reused development clip, not unseen-match accuracy. Only140/700 frames have human truth. Targeted confuser screens do not prove universal safety; inherited primary paint errors remain. Reviewed labels and locked test were not modified."})
    print({"evidence": str(OUT), "sha256": sha256_file(OUT), "tests": tests}, flush=True)


if __name__ == "__main__":
    main()
