"""Fixed four-epoch RF-DETR Large football fine-tuning, no test-based selection."""

import argparse
import json
import time
from collections import Counter

from expanded_player_detector import write
from run_large_v18 import BASE, ROOT
from run_large_v18 import WEIGHT as WEIGHTS
from run_large_v18 import sha as sha256_file

OUT = ROOT / "football-large-v19"


def main():
    OUT.mkdir(exist_ok=True)
    record = json.loads((BASE / "locked-plan.json").read_text())
    record["training"].update(epochs=4, minimum_epochs=4, lr_drop=3)
    record["pretrained_sha256"] = sha256_file(WEIGHTS)
    import hashlib

    with WEIGHTS.open("rb") as f:
        assert hashlib.file_digest(f, "md5").hexdigest() == "5cb72153541cbcb9aa6efa26222acc75"
    counts = Counter(
        a["match"]
        for a in json.loads((BASE / "dataset-ledger.json").read_text())
        if a.get("match") and "train" in a["path"]
    )
    assert set(counts) == {"117092", "117093", "118576", "128058"} and sum(counts.values()) == 2277
    record["checkpoint_selection"] = (
        "Fixed epoch 4. No validation or test-based checkpoint selection."
    )
    write(
        OUT / "plan.json",
        {
            "train": counts,
            "training": record["training"],
            "selection": record["checkpoint_selection"],
            "weight": record["pretrained_sha256"],
            "seed": record["seed"],
        },
        exclusive=False,
    )
    train(record)


def train(record):
    import torch
    from pytorch_lightning import Callback, seed_everything
    from rfdetr import RFDETRLarge
    from rfdetr.config import TrainConfig
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer

    for item in json.loads((BASE / "dataset-ledger.json").read_text()):
        if sha256_file(BASE / item["path"]) != item["sha256"]:
            raise ValueError("Dataset no longer matches frozen ledger")
    if sha256_file(WEIGHTS) != record["pretrained_sha256"] or not torch.cuda.is_available():
        raise ValueError("Original local GPU initialization unavailable")
    target = OUT / "training"
    target.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    seed_everything(record["seed"], workers=True)
    with torch.serialization.safe_globals([argparse.Namespace]):
        original = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    mapped = {k: v.clone() for k, v in original["model"].items()}
    changed = []
    for name, value in list(mapped.items()):
        if "class_embed" in name and name.endswith(("weight", "bias")):
            mapped[name] = value[[1, value.shape[0] - 1]].clone()
            changed.append(name)
    if len(changed) != 28:
        raise ValueError("Unexpected COCO person-head initialization")
    initial = OUT / "player-initialization.pth"
    torch.save({"model": mapped}, initial)
    settings = record["training"]
    wrapper = RFDETRLarge(
        device="cuda",
        resolution=settings["resolution"],
        num_classes=1,
        pretrain_weights=str(initial),
        gradient_checkpointing=True,
    )
    config = TrainConfig(
        dataset_dir=str(BASE / "dataset"),
        output_dir=str(target),
        class_names=["football_player"],
        epochs=settings["epochs"],
        batch_size=1,
        grad_accum_steps=4,
        lr=settings["lr"],
        lr_encoder=settings["lr_encoder"],
        lr_drop=settings["lr_drop"],
        warmup_epochs=settings["warmup_epochs"],
        num_workers=0,
        multi_scale=False,
        expanded_scales=False,
        scale_jitter=False,
        use_ema=False,
        tensorboard=False,
        wandb=False,
        mlflow=False,
        clearml=False,
        run_test=False,
        checkpoint_interval=4,
        early_stopping=False,
        early_stopping_patience=settings["early_stopping_patience"],
        early_stopping_min_delta=settings["early_stopping_min_delta"],
        early_stopping_use_ema=False,
        progress_bar=None,
        seed=record["seed"],
    )
    module = RFDETRModelModule(wrapper.model_config, config)
    loaded = module.model.state_dict()
    if any(not torch.equal(loaded[k].cpu(), mapped[k]) for k in changed):
        raise ValueError("Trainer rebuilt different classification initialization")
    write(
        OUT / "initialization.json",
        {
            "mapped_tensors": changed,
            "initialization_sha256": sha256_file(initial),
            "actual_training_module_heads_verified": True,
            "limits": "Mapping is on disk before RFDETRModelModule reconstruction, not only in the throwaway wrapper.",
        },
    )
    del original, mapped, wrapper, loaded
    started = time.perf_counter()

    class Progress(Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if batch_idx % 100 == 0:
                current = {
                    "status": "training",
                    "epoch": trainer.current_epoch + 1,
                    "maximum_epochs": settings["epochs"],
                    "batch": batch_idx,
                    "batches": trainer.num_training_batches,
                    "elapsed_seconds": time.perf_counter() - started,
                    "default_changed": False,
                }
                write(OUT / "status.json", current, exclusive=False)
                print("LARGE", json.dumps(current), flush=True)

        def on_train_epoch_end(self, trainer, pl_module):
            epoch = trainer.current_epoch + 1
            state = {k: v.detach().cpu() for k, v in pl_module.model.state_dict().items()}
            assert all(torch.isfinite(v).all() for v in state.values())
            path = target / f"epoch-{epoch}.pth"
            torch.save({"model": state}, path)
            write(
                OUT / f"epoch-{epoch}.json",
                {
                    "epoch": epoch,
                    "sha256": sha256_file(path),
                    "steps": trainer.global_step,
                    "seconds": time.perf_counter() - started,
                },
                exclusive=False,
            )
            print("saved", epoch, trainer.global_step, flush=True)

    trainer = build_trainer(
        config,
        module.model_config,
        accelerator="gpu",
        devices=1,
        min_epochs=4,
        num_sanity_val_steps=0,
        limit_val_batches=0,
    )
    trainer.callbacks.append(Progress())
    trainer.fit(module, RFDETRDataModule(module.model_config, config))
    assert (target / "epoch-4.pth").is_file()
    write(OUT / "status.json", {"status": "trained", "epochs": 4}, exclusive=False)


if __name__ == "__main__":
    main()
