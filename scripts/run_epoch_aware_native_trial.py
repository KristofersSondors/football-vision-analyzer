"""Controlled repeat: same native training policy, repaired per-epoch sampling."""

import audit_native_context_training as auditor
import run_native_context_training as runner

from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = runner.ROOT
OUT = ROOT / "outputs/training-experiments/native-context-epoch-aware-20261027-v2"
CONFIG_ID = "rfdetr-small-native-context-epoch-aware-2ep-v2"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    config_path = ROOT / f"configs/training/{CONFIG_ID}.json"
    if config_path.exists():
        raise ValueError("Epoch-aware config must be new")
    config = read_json(ROOT / "configs/training/rfdetr-small-native-context-2ep-v1.json")
    config["output_dir"] = "models/checkpoints/native-context-epoch-aware-2ep-v2"
    config["experiment"] = dict(config["experiment"], name="native-context-epoch-aware-2ep-v2",
        controlled_difference="Resolve actual trainer epoch when iterating the sampler, instead of repeating epoch-zero parent/view draws. Same two epochs,1536 draws,seed42,initial weights,learning rates,crop policy and dataset.")
    _write_json_atomic(config_path, config)
    _write_json_atomic(OUT / "preparation.json", {"config_sha256": sha256_file(config_path),
        "first_trial_audit_sha256": sha256_file(ROOT / "outputs/training-experiments/native-context-20261027-v1/native-crop-integrity-audit.json"),
        "controlled_difference": config["experiment"]["controlled_difference"], "test_opened": False, "default_changed": False})
    runner.OUT, runner.CONFIG_ID = OUT, CONFIG_ID
    runner.main()
    auditor.OUT = OUT
    auditor.main()
    if read_json(OUT / "native-crop-integrity-audit.json")["identical_image_sequence_across_epochs"]:
        raise RuntimeError("Epoch-aware sampler still repeated the original sequence")


if __name__ == "__main__":
    main()
