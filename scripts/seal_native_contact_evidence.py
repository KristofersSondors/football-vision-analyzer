"""Bind the modest offline result, negative regression screen and implementation."""

import json
import shutil
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

from football_vision.common.config import load_config
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "outputs/experiments/native-boundary-guard-20261027-v2"
NEGATIVE = ROOT / "outputs/experiments/native-contact-confusers-20261027-v1"
OUT = ROOT / "outputs/experiments/native-contact-evidence-20261027.json"
SNAPSHOT = ROOT / "outputs/experiments/native-contact-source-20261027-v1"


def main():
    if OUT.exists() or SNAPSHOT.exists():
        raise ValueError("Evidence snapshot must be new")
    report = read_json(FINAL / "report.json")
    negative = read_json(NEGATIVE / "report.json")
    old_audit = read_json(ROOT / "outputs/experiments/bidirectional-contact-video-20261027-v2/assistant-visual-audit.json")
    audit = read_json(FINAL / "assistant-visual-audit.json")
    expected_frames = {p["frame_index"] for p in old_audit["observations"] + audit["additional_observations"]}
    assert expected_frames == set(report["added_frame_indices"])
    suites = ET.parse(FINAL / "tests.xml").getroot().findall(".//testsuite")
    tests = {key: sum(int(s.attrib.get(key, 0)) for s in suites) for key in ("tests", "errors", "failures", "skipped")}
    assert tests["tests"] > 650 and tests["errors"] == tests["failures"] == 0
    assert read_json(FINAL / "lint.json") == []
    baseline, candidate = report["results"]["baseline"], report["results"]["candidate"]
    gate = (candidate["true_positives"] > baseline["true_positives"]
        and candidate["false_positives"] <= baseline["false_positives"]
        and candidate["recall_by_ball_visibility"]["visible_partial"]["true_positives"]
        > baseline["recall_by_ball_visibility"]["visible_partial"]["true_positives"])
    assert gate and negative["spatial_false_acceptance_cases"] == 0
    reference = read_json(ROOT / "outputs/experiments/partial-offline-video-20261026-v1/report.json")
    baseline_job = Path(reference["candidate_job"])
    original = [json.loads(line) for line in (baseline_job / "detections.jsonl").read_text().splitlines()]
    complete = [json.loads(line) for line in (FINAL / "detections.jsonl").read_text().splitlines()]
    mapped = {row["detection_id"]: row for row in complete}
    assert len(mapped) == len(complete) and all(mapped[row["detection_id"]] == row for row in original)
    association = read_json(FINAL / "association-evidence.json")
    assert len(association) == len(expected_frames)
    assert all(not e["position_interpolated"] and not e["confidence_changed"] for e in association)
    configuration = load_config(ROOT / "configs/ball-partial-offline-research-v1.json")
    models = configuration.corroborated_detail
    model_paths = [(configuration.ball_detector.checkpoint_path, models.primary_sha256),
        (models.witness_checkpoint_path, models.witness_checkpoint_sha256),
        (models.detail_checkpoint_path, models.detail_checkpoint_sha256),
        (models.partial_contact_witness_path, models.partial_contact_witness_sha256),
        (models.head_path, models.head_sha256), (models.partial_contact_head_path, models.partial_contact_head_sha256),
        (models.backbone_path, models.backbone_sha256)]
    assert all(sha256_file(ROOT / p) == digest for p, digest in model_paths)
    paths = ["README.md", "docs/experiments/2026-10-26-native-contact-recovery.md",
        "pyproject.toml", "src/football_vision/common/config.py", "src/football_vision/common/schemas.py",
        "src/football_vision/evaluation/ball.py", "src/football_vision/detection/rfdetr.py",
        "src/football_vision/detection/ball_crop_verifier.py", "src/football_vision/detection/partial_contact_detector.py",
        "src/football_vision/detection/confirmed_recovery.py",
        "src/football_vision/detection/native_contact.py", "src/football_vision/detection/recorded_native.py",
        "src/football_vision/detection/motion_detail.py", "src/football_vision/tracking/native_contact_offline.py",
        "src/football_vision/calibration/boundary_contrast.py", "src/football_vision/calibration/field_region.py",
        "scripts/check_native_contact_video.py", "scripts/check_bidirectional_contact_video.py",
        "scripts/resume_bidirectional_contact_video.py", "scripts/finalize_native_contact_recovery.py",
        "scripts/check_native_contact_confusers.py", "scripts/diagnose_native_contact_field.py",
        "scripts/check_native_contact_boundary_guard.py", "scripts/render_native_contact_comparison.py",
        "scripts/run_motion_detail_replay.py", "scripts/check_partial_contact_with_people.py",
        "scripts/validate_partial_contact_runtime.py",
        "scripts/seal_native_contact_evidence.py", "tests/unit/test_native_contact.py",
        "tests/unit/test_native_contact_offline.py", "tests/unit/test_recorded_native.py",
        "tests/unit/test_boundary_contrast.py", "configs/ball-partial-offline-research-v1.json"]
    SNAPSHOT.mkdir(parents=True, exist_ok=False)
    for relative in paths:
        target = SNAPSHOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    folders = [FINAL, NEGATIVE, ROOT / "outputs/experiments/bidirectional-contact-video-20261027-v2",
        ROOT / "outputs/experiments/bidirectional-contact-video-20261027-resumed-v1",
        ROOT / "outputs/experiments/native-boundary-guard-20261027-v1",
        ROOT / "outputs/diagnostics/native-contact-field-20261027-v1"]
    artifact_hashes = {str(p.relative_to(ROOT)): sha256_file(p) for folder in folders for p in sorted(folder.rglob("*")) if p.is_file()}
    _write_json_atomic(OUT, {"created_at": datetime.now(UTC).isoformat(),
        "decision": "Keep as a separate offline research checkpoint; no default promotion or perfection/generalization claim.",
        "results": {name: {"true_positives": m["true_positives"], "false_positives": m["false_positives"],
            "false_negatives": m["false_negatives"], "partial_true_positives": m["recall_by_ball_visibility"]["visible_partial"]["true_positives"]}
            for name, m in report["results"].items()}, "reviewed_frames": 140, "decoded_frames": 700,
        "reviewed_partial_balls": 17, "remaining_reviewed_partial_misses": 14,
        "additional_observed_frames": report["new_observations"], "baseline_positions_and_scores_preserved": True,
        "all_additions_assistant_visually_inspected": True, "additional_human_training_truth_created": False,
        "negative_spatial_screen": negative, "verification": tests, "development_gate_passed": gate,
        "training_started": False, "default_model_changed": False, "final_test_opened": False,
        "new_model_weights_created": False, "offline_future_observations_used": True,
        "model_bindings": dict(model_paths), "source_snapshot": str(SNAPSHOT.relative_to(ROOT)),
        "code_sha256": {p: sha256_file(ROOT / p) for p in paths}, "artifacts_sha256": artifact_hashes,
        "limits": "Reused development match; only140/700 frames have reviewed truth. Extra visual observations are not independent accuracy evidence or training labels. Only targeted spatial boot/paint tests and synthetic boundary/spare regressions; default primary paint errors still exist."})
    print({"evidence": str(OUT), "sha256": sha256_file(OUT), "tests": tests, "gate_passed": gate}, flush=True)


if __name__ == "__main__":
    main()
