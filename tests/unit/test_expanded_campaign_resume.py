import importlib
import json
import sys
from pathlib import Path

import pytest


def runner():
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    return importlib.import_module("resume_expanded_player_campaign")


def test_resume_does_not_repeat_detector_training_or_calibration(tmp_path):
    module = runner()
    remaining = module.remaining_stages({"completed_stages": module.COMPLETED_PREFIX}, tmp_path)
    assert remaining[0][0] == "predicted-crop-mining"
    assert "detector-fit" not in [s[0] for s in remaining]
    assert "validation-calibration" not in [s[0] for s in remaining]
    with pytest.raises(ValueError, match="prefix"):
        module.remaining_stages(
            {"completed_stages": ["validation-calibration", "detector-fit"]}, tmp_path
        )


def test_resume_verifies_saved_checkpoint_and_calibration(tmp_path):
    module = runner()
    target = tmp_path / "training/selected.pth"
    target.parent.mkdir()
    target.write_bytes(b"test checkpoint")
    checksum = module.sha256_file(target)
    (tmp_path / "candidate.json").write_text(
        json.dumps({"checkpoint": str(target), "sha256": checksum})
    )
    (tmp_path / "status.json").write_text(json.dumps({"status": "detector_training_completed"}))
    (tmp_path / "operating-point-plan.json").write_text("{}")
    (tmp_path / "operating-point.json").write_text(
        json.dumps(
            {
                "candidate_sha256": checksum,
                "plan_sha256": module.sha256_file(tmp_path / "operating-point-plan.json"),
            }
        )
    )
    assert module.verify_completed_detector(tmp_path) == checksum
    target.write_bytes(b"different model")
    with pytest.raises(ValueError, match="checkpoint changed"):
        module.verify_completed_detector(tmp_path)


def test_completed_stage_cannot_be_silently_reused_after_receipt_change(tmp_path):
    module = runner()
    path = tmp_path / module.STAGES[0][2]
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    status = {
        "completed_stages": module.COMPLETED_PREFIX + ["predicted-crop-mining"],
        "stage_receipts": {"predicted-crop-mining": {"proof_sha256": module.sha256_file(path)}},
    }
    assert module.remaining_stages(status, tmp_path)[0][0] == "identity-native-pixels"
    path.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="receipt changed"):
        module.remaining_stages(status, tmp_path)


def test_controller_lock_rejects_duplicates_and_releases_on_exit(tmp_path):
    module = runner()
    with (
        module.campaign_lock(tmp_path),
        pytest.raises(RuntimeError, match="Another controller"),
        module.campaign_lock(tmp_path),
    ):
        pass
    with module.campaign_lock(tmp_path):
        pass


def test_atomic_status_keeps_valid_prior_state_if_serialization_fails(tmp_path):
    module = runner()
    path = tmp_path / "status.json"
    module.atomic_status(path, {"status": "running", "completed": ["a"]})
    assert json.loads(path.read_text())["status"] == "running"
    with pytest.raises(ValueError):
        module.atomic_status(path, {"bad": float("nan")})
    assert json.loads(path.read_text()) == {"status": "running", "completed": ["a"]}


def test_representation_repair_cannot_change_training_budget_or_data():
    module = runner()
    original = {"source_sha256": {"code": "old"}, "training": {"epochs": 20}, "data": "frozen"}
    repaired = {
        **original,
        "source_sha256": {"code": "new"},
        "json_roundtrip_repair": {"fix": "representation"},
    }
    module.verify_identity_repair(original, repaired)
    with pytest.raises(ValueError, match="protocol"):
        module.verify_identity_repair(original, {**repaired, "training": {"epochs": 40}})
