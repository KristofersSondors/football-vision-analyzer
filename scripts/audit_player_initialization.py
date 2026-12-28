"""Reconstruct actual training-module initialization, independently of wrapper mutations."""

import argparse
import json
from pathlib import Path

import torch
from expanded_player_detector import OUT, ROOT, WEIGHTS, write
from pytorch_lightning import seed_everything
from rfdetr import RFDETRSmall
from rfdetr.config import TrainConfig
from rfdetr.training import RFDETRModelModule

from football_vision.pipeline import sha256_file


def main():
    torch.set_num_threads(2)
    with torch.serialization.safe_globals([argparse.Namespace]):
        original = torch.load(WEIGHTS, map_location="cpu", weights_only=True)["model"]
    expected = {
        k: v[[1, v.shape[0] - 1]]
        for k, v in original.items()
        if "class_embed" in k and k.endswith(("weight", "bias"))
    }
    old = ROOT / "outputs/player-tracking/player-detector-pilot-v2"
    seed_everything(42, workers=True)
    wrapper = RFDETRSmall(
        device="cpu",
        resolution=640,
        num_classes=1,
        pretrain_weights=str(WEIGHTS),
        gradient_checkpointing=True,
    )
    for name, value in wrapper.model.model.state_dict().items():
        if name in expected:
            value.copy_(expected[name])
    wrapper._align_num_classes_from_dataset(str(old / "dataset"))
    module = RFDETRModelModule(
        wrapper.model_config,
        TrainConfig(
            dataset_dir=str(old / "dataset"),
            output_dir=str(old / "training"),
            class_names=["football_player"],
            epochs=2,
            batch_size=1,
            grad_accum_steps=4,
            multi_scale=False,
            expanded_scales=False,
            scale_jitter=False,
            use_ema=False,
            num_workers=0,
        ),
    )
    actual = module.model.state_dict()
    old_result = {
        k: {
            "shape": list(actual[k].shape),
            "matches_intended_person_background": torch.equal(actual[k].cpu(), v),
        }
        for k, v in expected.items()
    }
    del wrapper, module, actual
    current = json.loads((OUT / "initialization.json").read_text())
    initial = OUT / "player-initialization.pth"
    if sha256_file(initial) != current["initialization_sha256"]:
        raise ValueError("Current initialization export changed")
    wrapper = RFDETRSmall(
        device="cpu",
        resolution=896,
        num_classes=1,
        pretrain_weights=str(initial),
        gradient_checkpointing=True,
    )
    module = RFDETRModelModule(
        wrapper.model_config,
        TrainConfig(
            dataset_dir=str(OUT / "dataset"),
            output_dir=str(OUT / "training"),
            class_names=["football_player"],
            epochs=16,
            batch_size=1,
            grad_accum_steps=4,
            multi_scale=False,
            use_ema=False,
            num_workers=0,
        ),
    )
    actual = module.model.state_dict()
    new_result = {
        k: {
            "shape": list(actual[k].shape),
            "matches_intended_person_background": torch.equal(actual[k].cpu(), v),
        }
        for k, v in expected.items()
    }
    if not all(v["matches_intended_person_background"] for v in new_result.values()):
        raise ValueError("Current actual training-module initialization is not the intended one")
    write(
        OUT / "initialization-independent-audit.json",
        {
            "old_wrapper_only_mapping": old_result,
            "current_on_disk_mapping": new_result,
            "old_actual_head_tensors_matching": sum(
                v["matches_intended_person_background"] for v in old_result.values()
            ),
            "current_actual_head_tensors_matching": sum(
                v["matches_intended_person_background"] for v in new_result.values()
            ),
            "all_head_tensors": len(expected),
            "old_artifacts_modified": False,
            "training_step_executed": False,
            "script_sha256": sha256_file(Path(__file__)),
            "limits": "Independent CPU reconstruction with the installed RF-DETR1.9.4 training path, not a replay of the old optimizer trajectory. Old weights, datasets, logs, scripts and selected defaults untouched.",
        },
    )
    print(
        "ACTUAL TRAINING INITIALIZATION",
        sum(v["matches_intended_person_background"] for v in old_result.values()),
        "old vs",
        len(expected),
        "verified current",
        flush=True,
    )


if __name__ == "__main__":
    main()
