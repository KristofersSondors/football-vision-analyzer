"""Seal the completed trained/native/offline result with reproducible source snapshots."""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree

from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/partial-offline-evidence-20261026.json"
VIDEO = ROOT / "outputs/experiments/partial-offline-video-20261026-v1"


def compact(row):
    return {**{key: row[key] for key in ("true_positives", "false_positives", "false_negatives")},
        "partial_true_positives": row["recall_by_ball_visibility"]["visible_partial"]["true_positives"]}


def main():
    if OUT.exists():
        raise FileExistsError("Do not replace sealed evidence")
    if read_json(VIDEO / "status.json")["status"] != "completed":
        raise ValueError("Video experiment incomplete")
    report = read_json(VIDEO / "report.json")
    candidate_job, source_job = Path(report["candidate_job"]), Path(report["source_job"])
    for job, digest in ((candidate_job, report["candidate_manifest_sha256"]), (source_job, report["source_manifest_sha256"])):
        if sha256_file(job / "manifest.json") != digest:
            raise ValueError("Recorded experiment changed")
        manifest = read_json(job / "manifest.json")
        if manifest["status"] != "succeeded" or sha256_file(job / "raw-detections.jsonl") != manifest["summaries"]["raw_detections_sha256"]:
            raise ValueError("Raw observation cache changed")
    preset = ROOT / "configs/ball-partial-offline-research-v1.json"
    if sha256_file(preset) != report["preset_sha256"]:
        raise ValueError("Preset changed after pipeline run")
    settings = read_json(preset)
    rec = settings["corroborated_detail"]
    bindings = {settings["ball_detector"]["checkpoint_path"]: rec["primary_sha256"]}
    for path_key, hash_key in (("detail_checkpoint_path", "detail_checkpoint_sha256"),
        ("witness_checkpoint_path", "witness_checkpoint_sha256"), ("head_path", "head_sha256"),
        ("backbone_path", "backbone_sha256"), ("partial_contact_head_path", "partial_contact_head_sha256"),
        ("partial_contact_witness_path", "partial_contact_witness_sha256")):
        bindings[rec[path_key]] = rec[hash_key]
    for path, digest in bindings.items():
        if sha256_file(ROOT / path) != digest:
            raise ValueError("Bound model changed")
    train = ROOT / "outputs/training-experiments/partial-verifier-20261026-v1"
    for path, digest in read_json(train / "training-provenance.json")["source_inputs"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("Training source changed")
    suites = ElementTree.parse(VIDEO / "tests.xml").getroot().findall("testsuite")
    tests = {key: sum(int(s.get(key, "0")) for s in suites) for key in ("tests", "errors", "failures", "skipped")}
    if not tests["tests"] or tests["errors"] or tests["failures"] or read_json(VIDEO / "lint.json") != []:
        raise ValueError("Tests or lint are not passing")
    audit = read_json(VIDEO / "assistant-visual-audit.json")
    if not audit["inspection_completed"] or audit["reviewed_frame_indices"] != [230, 231]:
        raise ValueError("Visual audit incomplete")
    normalization = ROOT / "outputs/experiments/partial-normalization-20261026-v1"
    screen = read_json(normalization / "report.json")["results"]
    paint_observations = read_json(ROOT / "outputs/experiments/partial-corroborated-20261026-v1/paint500-observations.json")
    paint_prefix = [p for row in paint_observations["rows"] for p in row["baseline"]]
    paint_identical = read_json(normalization / "context-paint500-predictions.json") == paint_prefix
    if not paint_identical:
        raise ValueError("Paint-screen predictions changed")
    baseline, candidate = compact(report["baseline"]), compact(report["candidate"])
    passed = (candidate["true_positives"] > baseline["true_positives"]
              and candidate["false_positives"] <= baseline["false_positives"]
              and candidate["partial_true_positives"] > baseline["partial_true_positives"])
    sources = ["README.md", "docs/experiments/2026-10-26-partial-contact-verification.md",
        "src/football_vision/common/config.py", "src/football_vision/pipeline.py",
        "src/football_vision/detection/corroborated_detail_detector.py", "src/football_vision/detection/detail_fallback.py",
        "src/football_vision/detection/partial_contact_detector.py", "src/football_vision/detection/partial_ball_verifier.py",
        "src/football_vision/training/partial_verifier.py", "src/football_vision/tracking/partial_offline.py",
        "scripts/train_partial_verifier_trial.py", "scripts/train_partial_verifier_stage4.py",
        "scripts/check_partial_corroborated_recovery.py", "scripts/check_partial_contact_witness.py",
        "scripts/check_partial_contact_with_people.py", "scripts/validate_partial_contact_runtime.py",
        "scripts/check_partial_normalization.py", "scripts/validate_partial_normalized_video.py",
        "scripts/run_partial_normalization_pass.py", "scripts/validate_partial_offline_video.py",
        "scripts/diagnose_partial_decode_gap.py", "scripts/trace_partial_association.py",
        "scripts/render_partial_offline_comparison.py", "scripts/seal_partial_offline_evidence.py",
        "tests/unit/test_partial_ball_verifier.py", "tests/unit/test_partial_contact_detector.py",
        "tests/unit/test_partial_offline.py", "tests/integration/test_partial_contact_pipeline.py",
        "tests/integration/test_partial_offline_pipeline.py", "configs/ball-partial-contact-research-v1.json",
        "configs/ball-partial-contact-research-v2.json", "configs/ball-partial-offline-research-v1.json"]
    snapshot = ROOT / "outputs/experiments/partial-offline-source-20261026-v1"
    snapshot.mkdir(parents=True, exist_ok=False)
    for relative in sources:
        dest = snapshot / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, dest)
    artifacts = [VIDEO / name for name in ("status.json", "report.json", "tests.xml", "lint.json",
        "assistant-visual-audit.json", "candidate-browser.mp4", "before-after.png")]
    artifacts += list((VIDEO / "temporal-audit").glob("*.png"))
    artifacts += [candidate_job / name for name in ("manifest.json", "detections.jsonl", "detections.forward-only.jsonl",
        "raw-detections.jsonl", "partial-offline-confirmation.json", "partial-offline-candidates.json")]
    for directory in (train, ROOT / "outputs/training-experiments/partial-verifier-stage4-20261026-v1", normalization,
        ROOT / "outputs/experiments/partial-contact-people-replay-20261026-v1",
        ROOT / "outputs/experiments/partial-normalized-video-20261026-v1",
        ROOT / "outputs/diagnostics/partial-association-20261026-v1",
        ROOT / "outputs/diagnostics/partial-decoded-gap-20261026-v1"):
        artifacts += list(directory.glob("*.json"))
    record = {"created_at": datetime.now(UTC).isoformat(), "decision": "Small verified offline research gain; no default or dashboard detector promotion.",
        "paired_video_results": {"baseline": baseline, "candidate": candidate}, "video_gate_passed": passed,
        "offline_confirmation": report["offline_confirmation"], "paint500_predictions_identical": paint_identical,
        "paint500_existing_penalty_mark_errors": screen["paint500"]["baseline"]["confusers"]["false_object_overlap_counts"].get("penalty_mark", 0),
        "reviewed_static_results": {name: {"baseline": compact(row["baseline"]), "candidate": compact(row["arms"]["context"])}
            for name, row in screen.items() if name != "paint500"},
        "verification": tests, "model_bindings": bindings, "source_sha256": report["source_sha256"],
        "source_snapshot_directory": str(snapshot.relative_to(ROOT)),
        "code_sha256": {relative: sha256_file(ROOT / relative) for relative in sources},
        "artifacts_sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in artifacts},
        "safeguards": {"default_changed": False, "locked_test_opened": False, "training_or_validation_label_edits": False,
            "unreviewed_video_labels_admitted": False, "cloud_training_or_uploads": False,
            "actual_candidate_position_and_confidence_preserved": True, "new_active_identity_started": False,
            "fully_hidden_positions_invented": False, "original_forward_outputs_retained": True},
        "limitations": ["Only 17 partial reviewed cases; 15 still missed. Selected development results, not unseen-match generalization.",
            "The last comparisons reuse verified actual model observations and recorded person boxes; not fresh full person inference.",
            "Person cache used NMS .65 versus default .70; this is a matched contact-gate control.",
            "Only 140/700 video frames have reviewed truth. The removed lower-leg error was assistant-audited, not added to human ground truth.",
            "Two existing penalty-mark mistakes remain in the publisher screen.",
            "Offline association uses future observations and cannot be claimed as real-time.",
            "The final association improvement is body-only, not a general solution for balls occluded by feet or spare-ball identity.",
            "Inherited research/noncommercial and assistant-supplement provenance restrictions still apply."]}
    with OUT.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    print(json.dumps({"evidence": str(OUT), "sha256": sha256_file(OUT), "video_gate": passed,
        "paint500_unchanged": paint_identical, "tests": tests, "paired_video_results": record["paired_video_results"]}, indent=2))


if __name__ == "__main__":
    main()
