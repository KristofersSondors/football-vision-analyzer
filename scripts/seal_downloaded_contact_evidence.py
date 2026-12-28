"""Seal the completed downloaded-contact experiment without promoting its model."""

import json
import shutil
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "outputs/training-experiments/downloaded-contact-69-20261027-v1"
EXP = ROOT / "outputs/experiments"
PREFIX = "downloaded-contact-69-"
SNAPSHOT = EXP / "downloaded-contact-69-source-20261027-v2"
SEAL = EXP / "downloaded-contact-69-evidence-20261027-v2.json"


def checked(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    checked(not SEAL.exists() and not SNAPSHOT.exists(), "Refusing to overwrite evidence")
    training = read_json(TRAIN / "status.json")
    checked(training["status"] == "completed", "Training did not complete")
    protected = dict(training["protected_inputs"])
    consensus = EXP / f"{PREFIX}consensus-20261027-v1"
    protected.update(read_json(consensus / "frozen-policy.json")["protected_inputs"])
    for path, expected in protected.items():
        checked(sha256_file(Path(path)) == expected, f"Changed protected input: {path}")
    checkpoint = Path(training["final_checkpoint"])
    checked(sha256_file(checkpoint) == training["final_checkpoint_sha256"], "Changed checkpoint")
    data = read_json(TRAIN / "data-integrity-audit.json")
    checked(data["native_frames"] == 69 and data["visibility"]["visible_partial"] == 32,
            "Unexpected data addition")
    checked(data["valid_test_metadata_unchanged"] and not data["final_test_images_opened"],
            "Changed held-out data boundary")
    dataset = ROOT / "data/processed/football-ball-downloaded-contact-69-20261027-v1"
    train_annotations = dataset / "train/_annotations.coco.json"
    checked(sha256_file(train_annotations) == data["training_annotations_sha256"],
            "Changed training labels")
    checked(len(read_json(train_annotations)["images"]) == 2595, "Unexpected training count")
    checked(not (dataset / "test").exists(), "Unexpected materialized final test")
    tests = ET.parse(TRAIN / "tests-final.xml").getroot().find("testsuite")
    checked(tests is not None and int(tests.attrib["tests"]) == 698 and
            all(int(tests.attrib[k]) == 0 for k in ("failures", "errors", "skipped")),
            "Automated checks incomplete")
    checked(read_json(TRAIN / "lint-final.json") == [], "Lint failures remain")
    baseline = EXP / "contact-output-ranked-20261027-v2/trained_detail_witness/detections.jsonl"
    baseline_hash = sha256_file(baseline)
    reports = {}
    for name, folder in (("strict", EXP / f"{PREFIX}ranked-20261027-v1"),
                         ("three_observation", consensus)):
        result = read_json(folder / "trained_detail_witness/report.json")
        checked(sha256_file(folder / "trained_detail_witness/detections.jsonl") == baseline_hash,
                f"Original observations changed: {name}")
        metrics = result["metrics"]
        checked([metrics[k] for k in ("true_positives", "false_positives", "false_negatives")]
                == [109, 0, 28], f"Unexpected metrics: {name}")
        checked(metrics["recall_by_ball_visibility"]["visible_partial"]["true_positives"] == 4,
                f"Unexpected partial metric: {name}")
        checked(result["new_observations"] == 0 and result["observed_frames"] == 530,
                "Unexpected additional observations")
        checked(result["negative_case_count"] == 21 and
                not result["negative_spatial_false_cases"], "Paint/leg screen failed")
        reports[name] = result
    feet_paths = [EXP / f"{PREFIX}native-inference-20261027-v1/feet-report.json",
                  EXP / f"{PREFIX}consensus-feet40-20261027-v1/report.json"]
    for path in feet_paths:
        screen = read_json(path)
        checked(screen["cases"] == 40 and screen["flagged_count"] == 0, "Feet screen failed")
    transfer = read_json(EXP / f"{PREFIX}transfer47-20261027-v1/report.json")
    fixed = {}
    for name, expected in (("initial", [[36, 2, 8], [30, 0, 14]]),
                           ("candidate", [[36, 0, 8], [30, 0, 14]])):
        rows = transfer["results"][name]["threshold_sweep"]
        actual = [[r[k] for k in ("true_positives", "false_positives", "false_negatives")]
                  for r in rows]
        checked(actual == expected, "Unexpected transfer metrics")
        fixed[name] = rows
    saved = read_json(TRAIN / "saved-review-13-audit.json")
    checked(saved["saved_reviews"] == saved["accepted_unchanged_drafts"] == 13 and
            saved["adjusted_decisions_or_boxes"] == 0 and
            not saved["included_in_completed_training_run"], "Unexpected saved reviews")
    pending = ROOT / "data/annotations/downloaded-contact-pending-13-20261027-v1"
    for filename, key in (("review-state.json", "review_state_sha256"),
                          ("annotations.reviewed.coco.json", "exported_labels_sha256")):
        checked(sha256_file(pending / filename) == saved[key], "Saved reviews changed")
    source_files = sorted(ROOT.glob("scripts/*downloaded*contact*.py"))
    source_files += [ROOT / f for f in (
        "scripts/mine_downloaded_partial_neighbors.py",
        "scripts/magnify_downloaded_partial_contacts.py",
        "scripts/stage_downloaded_partial_selections.py",
        "scripts/prepare_contact_pending_and_transfer.py",
        "scripts/evaluate_contact_output_native.py",
        "scripts/evaluate_contact_transfer47.py",
        "scripts/audit_contact_transfer_errors.py",
        "src/football_vision/detection/native_consensus.py",
        "tests/unit/test_native_consensus.py",
        "tests/unit/test_downloaded_contact_mining.py",
        "configs/training/rfdetr-small-downloaded-contact-69-2ep-v1.json",
        "docs/experiments/2026-10-27-native-context-training.md", "README.md")]
    SNAPSHOT.mkdir()
    source_hashes = {}
    for path in sorted(set(source_files)):
        target = SNAPSHOT / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        source_hashes[path.relative_to(ROOT).as_posix()] = sha256_file(target)
    artifacts = sorted(TRAIN.glob("*.json")) + list(TRAIN.glob("*.xml"))
    for folder in EXP.glob(f"{PREFIX}*20261027-v1"):
        if folder.is_dir() and folder != SNAPSHOT:
            artifacts += list(folder.rglob("*.json")) + list(folder.rglob("*.jsonl"))
    artifacts += [pending / "annotations.reviewed.coco.json", pending / "review-state.json",
                  train_annotations, dataset / "valid/_annotations.coco.json",
                  ROOT / "outputs/downloaded-contact-pending-13-review.png"]
    evidence = {
        "created_at": datetime.now(UTC).isoformat(), "status": "sealed",
        "supersedes": "downloaded-contact-69-evidence-20261027.json",
        "revision_reason": "Include the final seal script itself in the successful lint check.",
        "training": {"run_id": training["run_id"], "epochs": 2,
                     "checkpoint": str(checkpoint), "sha256": sha256_file(checkpoint)},
        "new_data": data, "saved_reviews_outside_training": saved,
        "tracking": reports, "transfer_fixed_thresholds": fixed,
        "tests_passed": 698, "lint_clean": True,
        "production_default_changed": False, "partial_tracking_improved": False,
        "offline_future_anchor_research": True, "final_test_opened": False,
        "artifact_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p)
                            for p in sorted(set(artifacts))},
        "verified_protected_inputs": protected, "source_snapshot_sha256": source_hashes,
        "limits": ["69 new correlated frames, not 69 independent plays; assistant-reviewed labels.",
                   "13 saved choices accepted drafts unchanged; not independently redrawn truth.",
                   "Transfer uses 47 native views from 46 frames, 16 positive events and only one partial.",
                   "Transfer match has prior engineering exposure and assistant labels; not a final test.",
                   "Two removed off-pitch unmatched detections are not established to be boots.",
                   "Both tracking routes reuse the same 61 confusers, not 122 independent safety cases.",
                   "Strict run precedes opt-in consensus edits; its frozen-policy hashes retain that history.",
                   "Current source snapshot includes the separately disabled consensus route."]}
    _write_json_atomic(SEAL, evidence)
    print(json.dumps({"seal": str(SEAL), "sha256": sha256_file(SEAL),
                      "tests_passed": 698, "partial_tracking_improved": False}))


if __name__ == "__main__":
    main()
