"""Freeze completed partial-training evidence, including rejected models and visual limits."""

import json
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree

from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "outputs/experiments/partial-contact-runtime-20261026-v1"
TRAIN = ROOT / "outputs/training-experiments/partial-verifier-20261026-v1"
FINE = ROOT / "outputs/training-experiments/partial-verifier-stage4-20261026-v1"
WITNESS = ROOT / "outputs/experiments/partial-contact-witness-20261026-v1"
OUT = ROOT / "outputs/experiments/partial-contact-evidence-20261026.json"


def concise(metrics):
    result = {key: metrics[key] for key in ("true_positives", "false_positives", "false_negatives")}
    result["partial_true_positives"] = metrics["recall_by_ball_visibility"]["visible_partial"]["true_positives"]
    return result


def main():
    if OUT.exists():
        raise FileExistsError("Do not replace sealed evidence")
    for folder in (RUNTIME, TRAIN, FINE, WITNESS):
        if read_json(folder / "status.json")["status"] != "completed":
            raise ValueError("An experiment has not completed")
    config_path = ROOT / "configs/ball-partial-contact-research-v1.json"
    config = read_json(config_path)
    images = read_json(RUNTIME / "image-reports.json")
    video = read_json(RUNTIME / "video-report.json")
    if sha256_file(config_path) != images["config_sha256"]:
        raise ValueError("Preset changed after inference")
    recovery = config["corroborated_detail"]
    bindings = {config["ball_detector"]["checkpoint_path"]: recovery["primary_sha256"]}
    bindings.update({recovery[p]: recovery[h] for p, h in (
        ("detail_checkpoint_path", "detail_checkpoint_sha256"),
        ("witness_checkpoint_path", "witness_checkpoint_sha256"),
        ("head_path", "head_sha256"), ("backbone_path", "backbone_sha256"),
        ("partial_contact_head_path", "partial_contact_head_sha256"),
        ("partial_contact_witness_path", "partial_contact_witness_sha256"))})
    for path, digest in bindings.items():
        if sha256_file(ROOT / path) != digest:
            raise ValueError("A bound model artifact changed")
    provenance = read_json(TRAIN / "training-provenance.json")
    for path, digest in provenance["source_inputs"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("A training source changed")
    for report in images["reports"].values():
        for key in ("annotation", "prediction"):
            if sha256_file(Path(report[f"{key}_file"])) != report[f"{key}_sha256"]:
                raise ValueError("A runtime evaluation input changed")
    suites = ElementTree.parse(RUNTIME / "tests.xml").getroot().findall("testsuite")
    tests = {key: sum(int(s.get(key, "0")) for s in suites) for key in ("tests", "errors", "failures", "skipped")}
    if not tests["tests"] or tests["errors"] or tests["failures"] or read_json(RUNTIME / "lint.json") != []:
        raise ValueError("Verification is not passing")
    changes = read_json(RUNTIME / "changed-tracked-observations.json")
    audit = read_json(RUNTIME / "assistant-visual-audit.json")
    expected = {row["image_id"] for row in changes["changes"]}
    if not audit["inspection_completed"] or set(audit["reviewed_frame_indices"]) != expected:
        raise ValueError("Visual inspection does not cover every changed observation")
    comparison = read_json(WITNESS / "report.json")["results"]
    raw = {name: {"baseline": concise(comparison[name]["baseline"]), "actual_candidate": concise(report["best"])}
           for name, report in images["reports"].items()}
    image_gate = all(row["actual_candidate"]["false_positives"] <= row["baseline"]["false_positives"]
        and row["actual_candidate"]["true_positives"] >= row["baseline"]["true_positives"] for row in raw.values())
    image_gate = image_gate and raw["chelsea140"]["actual_candidate"]["partial_true_positives"] > raw["chelsea140"]["baseline"]["partial_true_positives"]
    for row in video["jobs"].values():
        if sha256_file(Path(row["job"]) / "manifest.json") != row["manifest_sha256"]:
            raise ValueError("Video job changed")
    video_metrics = {mode: {**concise(row["sampled_metrics"]), "observed_frames": row["observed_frames"]}
                     for mode, row in video["jobs"].items()}
    video_gate = (video_metrics["candidate"]["false_positives"] <= video_metrics["baseline"]["false_positives"]
        and video_metrics["candidate"]["true_positives"] >= video_metrics["baseline"]["true_positives"]
        and video_metrics["candidate"]["partial_true_positives"] > video_metrics["baseline"]["partial_true_positives"])
    observed = read_json(ROOT / "outputs/experiments/partial-corroborated-20261026-v1/paint500-observations.json")
    paint_baseline = [p for row in observed["rows"] for p in row["baseline"]]
    paint_candidate = read_json(WITNESS / "context-paint500-predictions.json")
    paint_unchanged = paint_candidate == paint_baseline
    sources = ["src/football_vision/common/config.py", "src/football_vision/pipeline.py",
        "src/football_vision/detection/corroborated_detail_detector.py", "src/football_vision/detection/detail_fallback.py",
        "src/football_vision/detection/partial_ball_verifier.py", "src/football_vision/detection/partial_contact_detector.py",
        "src/football_vision/training/partial_verifier.py", "scripts/train_partial_verifier_trial.py",
        "scripts/train_partial_verifier_stage4.py", "scripts/check_partial_corroborated_recovery.py",
        "scripts/check_partial_contact_witness.py", "scripts/validate_partial_contact_runtime.py",
        "scripts/render_partial_training_controls.py", "scripts/seal_partial_contact_evidence.py",
        "tests/unit/test_partial_ball_verifier.py", "tests/unit/test_partial_contact_detector.py",
        "tests/integration/test_partial_contact_pipeline.py", "docs/experiments/2026-10-26-partial-contact-verification.md", "README.md"]
    artifact_paths = [config_path, RUNTIME / "status.json", RUNTIME / "image-reports.json", RUNTIME / "video-report.json",
        RUNTIME / "tests.xml", RUNTIME / "lint.json", RUNTIME / "assistant-visual-audit.json",
        RUNTIME / "changed-tracked-observations.json", RUNTIME / "candidate-browser.mp4"]
    for folder in (TRAIN, FINE, WITNESS, ROOT / "outputs/experiments/partial-corroborated-20261026-v1"):
        artifact_paths += list(folder.glob("*.json"))
    artifact_paths += list((RUNTIME / "temporal-audit").glob("*.png"))
    for name in images["reports"]:
        artifact_paths += [RUNTIME / name / "report.json", RUNTIME / name / "predictions.coco.json"]
    for row in video["jobs"].values():
        artifact_paths += [Path(row["job"]) / name for name in ("manifest.json", "detections.jsonl", "raw-detections.jsonl")]
    record = {"created_at": datetime.now(UTC).isoformat(), "decision": "Separate opt-in research mode. Existing defaults unchanged.",
        "actual_image_results": raw, "actual_field_gated_video_results": video_metrics,
        "image_gate_passed": image_gate, "video_partial_gate_passed": video_gate, "paint500_predictions_identical": paint_unchanged,
        "paint500_results": comparison["paint500"], "model_bindings": bindings, "test_results": tests,
        "training": {"group_masses": provenance["group_masses"], "derived_view_counts": provenance["groups"],
            "method": "Two frozen-feature linear probes and one fixed four-epoch stage-4 fine-tune. Context-only probe used only inside conservative cascade.",
            "standalone_new_verifiers_rejected": True, "unconstrained_contact_detector_rejected": True},
        "safeguards": {"default_changed": False, "locked_test_opened": False, "annotation_edits": False,
            "unreviewed_video_frames_admitted_to_training": False, "cloud_uploads_or_training": False,
            "on_field_start_and_continuation_required_for_new_recoveries": True, "hidden_positions_invented": False},
        "limits": ["Only 17 reviewed partial balls; one additional match is a small development gain, not a general accuracy claim.",
            "Reused development sets, not an independent final test.", "Two existing penalty-mark errors remain in the 500-image publisher screen.",
            "Video has 140 reviewed of 700 frames; assistant visual audit is not human ground truth.",
            "Ball-only matched video check disables person inference in both arms.",
            "Physical spare balls and automatic pitch mistakes remain possible. No real-time claim.",
            "Inherited assistant-audited paint/boot supplements and research/noncommercial rights remain explicit."],
        "artifacts_sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in artifact_paths},
        "code_sha256": {path: sha256_file(ROOT / path) for path in sources}}
    with OUT.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
    print(json.dumps({"evidence": str(OUT), "sha256": sha256_file(OUT), "image_gate": image_gate,
        "video_gate": video_gate, "paint500_unchanged": paint_unchanged, "tests": tests}, indent=2))


if __name__ == "__main__":
    main()
