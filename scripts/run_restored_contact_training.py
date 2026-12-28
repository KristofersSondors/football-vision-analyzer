"""Fixed-final two-epoch trial, scoped to the100 confirmed restored-game views."""

import audit_native_context_training as auditor
import run_native_context_training as runner
from prepare_restored_contact_training import CONFIG_ID, TRIAL

from football_vision.training.dashboard import read_json
from football_vision.training.review import _write_json_atomic

if __name__ == "__main__":
    runner.OUT, runner.CONFIG_ID = TRIAL, CONFIG_ID
    runner.main()
    auditor.OUT = TRIAL
    auditor.main()
    audit = read_json(TRIAL / "native-crop-integrity-audit.json")
    if audit["identical_image_sequence_across_epochs"]:
        raise RuntimeError("Repeated training draw order")
    _write_json_atomic(TRIAL / "data-boundary.json", {
        "new_user_confirmed_images": 100, "independent_manual_redraws": False,
        "validation_changed": False, "final_test_opened": False, "default_model_changed": False})
