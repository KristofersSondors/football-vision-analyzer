"""Run dependent checks only after the current fixed training run completes."""

import subprocess
import sys
import time
from pathlib import Path

from football_vision.training.dashboard import read_json
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "outputs/training-experiments/downloaded-contact-69-20261027-v1"
OUT = ROOT / "outputs/experiments/downloaded-contact-69-followup-20261027-v1"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    state = {"status": "running", "stage": "waiting_for_fixed_training_run", "default_changed": False, "final_test_opened": False}
    _write_json_atomic(OUT / "status.json", state)
    try:
        deadline = time.monotonic() + 90 * 60
        while True:
            training = read_json(TRAINING / "status.json")
            if training["status"] == "failed":
                raise RuntimeError("Training stopped or failed; dependent checks will not start")
            if training["status"] == "completed" and (TRAINING / "data-boundary.json").exists():
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Training did not finish within the dependent-job wait bound")
            time.sleep(15)
        steps = [("fresh_native_and_confuser_inference", "scripts/infer_downloaded_contact_candidate.py"),
            ("strict_tracking_comparison", "scripts/evaluate_downloaded_contact_candidate.py"),
            ("other_match_transfer_probe", "scripts/evaluate_contact_transfer47.py")]
        for stage, script in steps:
            state["stage"] = stage
            _write_json_atomic(OUT / "status.json", state)
            print("Starting", stage, flush=True)
            with (OUT / f"{stage}.log").open("wb") as log:
                subprocess.run([sys.executable, "-u", script], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            print("Completed", stage, flush=True)
        tracking = read_json(ROOT / "outputs/experiments/downloaded-contact-69-ranked-20261027-v1/trained_detail_witness/report.json")
        feet = read_json(ROOT / "outputs/experiments/downloaded-contact-69-native-inference-20261027-v1/feet-report.json")
        transfer = read_json(ROOT / "outputs/experiments/downloaded-contact-69-transfer47-20261027-v1/report.json")
        _write_json_atomic(OUT / "comparison.json", {"tracking": tracking, "feet_screen": feet,
            "transfer_nonregression": transfer["fixed_threshold_nonregression"],
            "strict_combined_numeric_gate": tracking["development_gate_passed"] and feet["flagged_count"] == 0 and transfer["fixed_threshold_nonregression"],
            "assistant_visual_audit_pending": True, "production_default_changed": False, "final_test_opened": False})
        state.update(status="completed", stage="all_checks_complete_awaiting_visual_audit")
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        _write_json_atomic(OUT / "status.json", state)


if __name__ == "__main__":
    main()
