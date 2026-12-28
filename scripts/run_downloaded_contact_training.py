"""Fixed-final-epoch local training on the separately checked69-frame addition."""

import audit_native_context_training as auditor
import run_native_context_training as runner

from football_vision.training.dashboard import read_json
from football_vision.training.review import _write_json_atomic

if __name__ == "__main__":
    runner.OUT = runner.ROOT / "outputs/training-experiments/downloaded-contact-69-20261027-v1"
    runner.CONFIG_ID = "rfdetr-small-downloaded-contact-69-2ep-v1"
    runner.main()
    auditor.OUT = runner.OUT
    auditor.main()
    audit = read_json(runner.OUT / "native-crop-integrity-audit.json")
    assert not audit["identical_image_sequence_across_epochs"]
    _write_json_atomic(runner.OUT / "data-boundary.json", {
        "new_frames_admitted_before_training": 69, "new_partial_frames": 32,
        "new_human_reviewed_labels": False, "assistant_visually_reviewed": True,
        "uncertain_frames_excluded": 13, "validation_changed": False, "final_test_opened": False,
        "other_soccertrack_match_118575_used_for_training": False,
        "current_default_model_changed": False})
