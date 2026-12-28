"""Check deployable classes and real parameter changes before prospective video access."""

import json
from pathlib import Path

import torch
from expanded_player_detector import OUT, ROOT, write
from rfdetr import RFDETR, RFDETRSmall
from rfdetr.config import TrainConfig
from rfdetr.training import RFDETRModelModule

from football_vision.pipeline import sha256_file


def verify():
    torch.set_num_threads(2)
    candidate = json.loads((OUT / "candidate.json").read_text())
    path = Path(candidate["checkpoint"])
    if sha256_file(path) != candidate["sha256"]:
        raise ValueError("Selected detector weights changed")
    deployed = RFDETR.from_checkpoint(str(path), device="cpu", resolution=896)
    if list(deployed.class_names) != ["football_player"]:
        raise ValueError("Selected deployable detector has unexpected classes")
    weights = deployed.model.model.state_dict()
    wrapper = RFDETRSmall(
        device="cpu",
        resolution=896,
        num_classes=1,
        pretrain_weights=str(OUT / "player-initialization.pth"),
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
    initial = module.model.state_dict()
    shared = [k for k in weights if k in initial and weights[k].shape == initial[k].shape]
    changed = [k for k in shared if not torch.equal(weights[k].cpu(), initial[k].cpu())]
    backbone = [k for k in changed if k.startswith("backbone.") and "pos_embed" not in k]
    head = [k for k in changed if "class_embed" in k]
    if len(shared) < 0.98 * len(weights) or not backbone or not head:
        raise ValueError("Actual detector backbone/head training or checkpoint coverage failed")
    detector = {
        "checkpoint_sha256": candidate["sha256"],
        "classes": ["football_player"],
        "shared_inference_tensors": len(shared),
        "updated_inference_tensors": len(changed),
        "updated_backbone_tensors": len(backbone),
        "updated_classification_tensors": len(head),
    }
    del deployed, wrapper, module, weights, initial
    original_path = ROOT / "models/pretrained/reid/osnet_x1_0_sportsreid.pt"
    original = torch.load(original_path, map_location="cpu", weights_only=True)["state_dict"]
    identity_result = json.loads((OUT / "identity/comparison.json").read_text())
    identities = {}
    for arm, spec in identity_result["arms"].items():
        path = Path(spec["weights"])
        if sha256_file(path) != spec["sha256"]:
            raise ValueError("Selected identity encoder changed")
        state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        if any(k not in original or state[k].shape != original[k].shape for k in state):
            raise ValueError("Identity encoder inference schema changed")
        updated = [k for k in state if not torch.equal(state[k], original[k])]
        if not any(k.startswith("conv3.") for k in updated) or any(
            not k.startswith(("conv3.", "conv4.", "conv5.", "fc."))
            or "running_" in k
            or "num_batches_tracked" in k
            for k in updated
        ):
            raise ValueError("Actual identity visual learning or frozen-statistics contract failed")
        identities[arm] = {
            "checkpoint_sha256": spec["sha256"],
            "inference_tensors": len(state),
            "updated_tensors": len(updated),
            "selected_epoch": spec["selected_epoch"],
            "earlier_layers_and_BN_statistics_unchanged": True,
        }
    write(
        OUT / "trained-model-verification.json",
        {
            "detector": detector,
            "identity_models": identities,
            "script_sha256": sha256_file(Path(__file__)),
            "prospective_source_opened": False,
            "default_changed": False,
            "limits": "CPU reload and parameter-contract checks, not a second optimizer replay or proof of tracking improvement.",
        },
    )
    print("TRAINED MODEL CONTRACTS VERIFIED", detector, identities, flush=True)


if __name__ == "__main__":
    verify()
