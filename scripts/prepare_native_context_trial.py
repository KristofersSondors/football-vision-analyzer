"""Prepare a bounded native-crop training trial without changing frozen data."""

from pathlib import Path

from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/training-experiments/native-context-20261027-v1"
CONFIG_ID = "rfdetr-small-native-context-2ep-v1"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    path = ROOT / f"configs/training/{CONFIG_ID}.json"
    if path.exists():
        raise ValueError("Native training config must be new")
    config = read_json(ROOT / "configs/training/rfdetr-small-contact-focus-3ep-v1.json")
    plan = ROOT / "data/annotations/balanced-hard-100-approved-v1/sampling-balanced_crop.json"
    assert read_json(plan)["annotations_sha256"] == sha256_file(ROOT / config["dataset_dir"] / "train/_annotations.coco.json")
    config.update(epochs=2, output_dir="models/checkpoints/rfdetr-small-native-context-2ep-v1",
        initial_checkpoint="models/checkpoints/dashboard-20261021-213143-5a6983/checkpoint_best_total.pth",
        initial_checkpoint_sha256="091da992f0ce2e4271148a53cd1f96e08bb8bbce48954f42d15c5bb3047d6b69",
        lr=3e-6, lr_encoder=2e-7,
        native_context_crops={"probability": .75, "sizes": [320, 640], "jitter_fraction": .2})
    config["balanced_sampling"] = {"plan_path": plan.relative_to(ROOT).as_posix(),
        "plan_sha256": sha256_file(plan), "samples_per_epoch": 768}
    config["experiment"] = {"name": "native-context-2ep-v1", "noncommercial_research_only": True,
        "hypothesis": "Improve native-window recognition and contact confidence by showing original pixels around labelled balls before detector resize. Start with the existing detail expert, retaining full-frame training views and parent/source balancing.",
        "budget": "2 local epochs x768 draws, batch1 accumulation8 =192 optimizer steps. No cloud charges.",
        "data_policy": "Same immutable 2526 training views and 140 validation images. No validation/test pixels in training. Derived native crops do not add independent parents. Previously admitted negative controls retain their original provenance, including assistant-reviewed inherited controls.",
        "evaluation_policy": "Final epoch only, not mAP-selected. Candidate is a conditional recovery specialist, not automatic primary replacement. Compare against current108TP/0FP/29FN and3/17 partials. Keep .74 foot floor and .5 classifier floors; require no extra reviewed FP or target boot/paint acceptance. Fresh-match validation still required."}
    assert sha256_file(ROOT / config["initial_checkpoint"]) == config["initial_checkpoint_sha256"]
    _write_json_atomic(path, config)
    _write_json_atomic(OUT / "preparation.json", {"config_file": str(path), "config_sha256": sha256_file(path),
        "dataset_train_sha256": read_json(plan)["annotations_sha256"], "sampling_plan_sha256": sha256_file(plan),
        "training_started": False, "validation_changed": False, "final_test_opened": False,
        "production_changed": False, "native_crops_are_training_augmentation_not_new_labels": True})
    print(path, flush=True)


if __name__ == "__main__":
    main()
