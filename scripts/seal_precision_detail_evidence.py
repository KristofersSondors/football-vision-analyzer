"""Bind completed research evidence to actual files; no inference or label edits."""

import json
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree

from football_vision.training.integrity import sha256_file

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "outputs/experiments/precision-detail-runtime-20261026-v2"
TRAIN = ROOT / "outputs/training-experiments/contact-focus-20261026-v1"
OUT = ROOT / "outputs/experiments/precision-detail-evidence-20261026.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metric(row):
    return {key: row[key] for key in ("true_positives", "false_positives", "false_negatives")}


def main():
    if OUT.exists():
        raise FileExistsError("Do not replace sealed evidence")
    images = read(RUNTIME / "image-reports.json")
    video = read(RUNTIME / "video-report.json")
    status = read(TRAIN / "status.json")
    comparisons = read(TRAIN / "comparison.json")
    specialist = read(ROOT / "outputs/experiments/contact-specialist-20261026-v1/report.json")
    audit = read(RUNTIME / "assistant-visual-audit.json")
    if status["status"] != "completed" or status["passing_epochs"]:
        raise ValueError("Expected completed, rejected contact-focused trial")
    for path, digest in status["protected_inputs"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("Protected training input changed")
    config = ROOT / "configs/ball-precision-detail-research-v1.json"
    if sha256_file(config) != images["config_sha256"]:
        raise ValueError("Runtime preset changed after inference")
    bindings = read(config)
    recovery = bindings["corroborated_detail"]
    models = {
        bindings["ball_detector"]["checkpoint_path"]: recovery["primary_sha256"],
        recovery["detail_checkpoint_path"]: recovery["detail_checkpoint_sha256"],
        recovery["witness_checkpoint_path"]: recovery["witness_checkpoint_sha256"],
        recovery["head_path"]: recovery["head_sha256"],
        recovery["backbone_path"]: recovery["backbone_sha256"],
    }
    for path, digest in models.items():
        if sha256_file(ROOT / path) != digest:
            raise ValueError("Bound model changed")
    for report in images["reports"].values():
        for key in ("annotation", "prediction"):
            if sha256_file(Path(report[f"{key}_file"])) != report[f"{key}_sha256"]:
                raise ValueError("Runtime evaluation input changed")
    source = ROOT / "data/samples/chelsea-v-man-utd-wide-74m48s-28s.mp4"
    if sha256_file(source) != video["source_sha256"] or audit["source_sha256"] != video["source_sha256"]:
        raise ValueError("Visual audit or source does not match video")
    for job in video["jobs"].values():
        if sha256_file(Path(job["job"]) / "manifest.json") != job["manifest_sha256"]:
            raise ValueError("Video job manifest changed")
    suites = ElementTree.parse(RUNTIME / "tests.xml").getroot().findall("testsuite")
    tests = {key: sum(int(suite.get(key, "0")) for suite in suites)
             for key in ("tests", "errors", "failures", "skipped")}
    if not tests["tests"] or tests["errors"] or tests["failures"]:
        raise ValueError("Test evidence is not a complete passing run")
    if read(RUNTIME / "lint.json") != []:
        raise ValueError("Lint evidence contains failures")
    baseline = read(ROOT / "outputs/experiments/precision-plus-detail-20261026-v1/report.json")
    # The baseline metrics are fixed before the recovery screen, not threshold-retuned.
    raw_results = {}
    for name, report in images["reports"].items():
        prior = baseline[name]["baseline"]
        current = report["best"]
        if current["false_positives"] > prior["false_positives"]:
            raise ValueError("Recovery no longer satisfies the no-extra-FP screen")
        raw_results[name] = {"baseline": metric(prior), "candidate": metric(current)}
    training = {}
    for epoch, row in comparisons.items():
        checkpoint = Path(row["checkpoint"])
        if sha256_file(checkpoint) != row["checkpoint_sha256"]:
            raise ValueError("Exported epoch weights changed")
        training[epoch] = {
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "checkpoint_sha256": row["checkpoint_sha256"],
            "results": {name: metric(entry["candidate"]["best"])
                        for name, entry in row["results"].items()},
            "promotion_gate_passed": row["partial_recall_and_precision_gate_passed"],
        }
    paths = [
        config, RUNTIME / "status.json", RUNTIME / "image-reports.json",
        RUNTIME / "video-report.json", RUNTIME / "assistant-visual-audit.json",
        RUNTIME / "tests.xml", RUNTIME / "lint.json", RUNTIME / "candidate-browser.mp4",
        RUNTIME / "new-tracked-observations.json", TRAIN / "status.json",
        TRAIN / "comparison.json", TRAIN / "sampling-plan.json",
        ROOT / "outputs/experiments/contact-specialist-20261026-v1/report.json",
        ROOT / "outputs/experiments/precision-plus-detail-20261026-v1/report.json",
    ]
    paths += list((RUNTIME / "temporal-audit").glob("*.png"))
    paths += list((ROOT / "outputs/experiments/precision-plus-detail-20261026-v1").glob("*-new-*.png"))
    for name in images["reports"]:
        paths += [RUNTIME / name / "report.json", RUNTIME / name / "predictions.coco.json"]
    for job in video["jobs"].values():
        paths += [Path(job["job"]) / name for name in ("manifest.json", "detections.jsonl", "raw-detections.jsonl")]
    sources = [
        "src/football_vision/common/config.py", "src/football_vision/pipeline.py",
        "src/football_vision/detection/detail_fallback.py",
        "src/football_vision/detection/corroborated_detail_detector.py",
        "src/football_vision/training/checkpoint_export.py",
        "scripts/prepare_contact_focus_trial.py", "scripts/run_contact_focus_trial.py",
        "scripts/probe_precision_plus_detail.py", "scripts/check_unambiguous_detail_cache.py",
        "scripts/validate_precision_detail_runtime.py", "scripts/probe_contact_specialist.py",
        "scripts/render_recovery_temporal_audit.py", "scripts/audit_ball_candidate_coverage.py",
        "scripts/seal_precision_detail_evidence.py", "README.md",
        "tests/unit/test_config.py", "tests/unit/test_corroborated_detail_detector.py",
        "tests/unit/test_detail_fallback.py", "tests/unit/test_checkpoint_export.py",
        "tests/unit/test_ball_coverage_audit.py", "tests/integration/test_corroborated_detail_pipeline.py",
    ]
    record = {
        "created_at": datetime.now(UTC).isoformat(),
        "decision": "Opt-in research comparison only. Existing defaults unchanged; new training weights not promoted.",
        "raw_image_results": raw_results,
        "field_gated_tracked_results": {
            mode: {"sampled_metrics": metric(row["sampled_metrics"]), "observed_frames": row["observations"]}
            for mode, row in video["jobs"].items()
        },
        "contact_training": training,
        "contact_specialist_results": {
            epoch: {name: metric(row) for name, row in results.items()}
            for epoch, results in specialist.items()
        },
        "verification": {"full_suite": tests, "focused_tests_passed": 124, "changed_file_lint_passed": True},
        "model_bindings": models,
        "source_video_sha256": video["source_sha256"],
        "artifacts_sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in paths},
        "code_sha256": {path: sha256_file(ROOT / path) for path in sources},
        "safeguards": {
            "training_labels_modified": False, "validation_labels_modified": False,
            "locked_test_opened": False, "unreviewed_labels_admitted": False,
            "cloud_training_or_uploads": False, "default_changed": False,
            "field_filter_required": True, "uncertain_boundary_recoveries_rejected": True,
            "multiple_supported_objects_abstain": True, "interpolated_positions": False,
        },
        "limits": [
            "Development sets reused for model selection; this is not independent generalization evidence.",
            "Video check is ball-only: person inference disabled in both arms; 140 reviewed of 700 frames.",
            "Partial recall remains 1/17 in the precision-plus-detail comparison.",
            "Assistant audit is not human ground truth; frame 353 box extent at ball/boot contact is ambiguous.",
            "Automatic pitch and active/spare identity can still fail. No universal off-field protection claim.",
            "Conditional four-detector recovery is expensive; no real-time claim.",
            "Upstream research/noncommercial data restrictions still apply.",
        ],
        "next_priority": "Train a partial-aware verifier on approved training-only ball/kit/boot/paint contrasts, then evaluate an untouched independent match.",
    }
    with OUT.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
    print(json.dumps({"evidence": str(OUT), "sha256": sha256_file(OUT), "tests": tests,
                      "raw_image_results": raw_results}, indent=2))


if __name__ == "__main__":
    main()
