"""Train for 15 epochs and retain the best held-out COCO AP."""

import json
import time
from collections import Counter
from pathlib import Path

from expanded_player_detector import write
from run_large_v18 import BASE, ROOT
from run_large_v18 import WEIGHT as WEIGHTS
from run_large_v18 import sha as sha256_file

OUT = ROOT / "hard-large-v21"


def main():
    OUT.mkdir(exist_ok=True)
    record = json.loads((BASE / "locked-plan.json").read_text())
    record["seed"] += 4
    record["training"].update(epochs=15, minimum_epochs=15, lr_drop=12)
    record["pretrained_sha256"] = sha256_file(WEIGHTS)
    import hashlib

    with WEIGHTS.open("rb") as f:
        assert hashlib.file_digest(f, "md5").hexdigest() == "5cb72153541cbcb9aa6efa26222acc75"
    from mine_v21 import ANN, TRAIN, VALID

    def counts(split):
        return Counter(
            i["source_match"]
            for i in json.loads((OUT / "dataset" / split / ANN).read_text())["images"]
        )

    assert set(counts("train")) == TRAIN and set(counts("valid")) == VALID
    record["checkpoint_selection"] = "Highest held-out AP50:95 across 15 epochs, earlier tie wins"
    write(
        OUT / "plan.json",
        {
            "restart": "Weights after epoch 4, fresh optimizer, 11 more epochs",
            "train": counts("train"),
            "valid": counts("valid"),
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
    recovery = Path("outputs/research/hard-large-v21")
    initial = recovery / "original/best.pth"
    assert (
        sha256_file(initial) == "b3a437e693bc3a0d27d25ff347c874023a278f2c7be1ab5be28a63f4daa26432"
    )
    mapped = torch.load(initial, map_location="cpu", weights_only=True)["model"]
    changed = list(mapped)
    settings = record["training"]
    wrapper = RFDETRLarge(
        device="cuda",
        resolution=settings["resolution"],
        num_classes=1,
        pretrain_weights=str(initial),
        gradient_checkpointing=True,
    )
    config = TrainConfig(
        dataset_dir=str(OUT / "dataset"),
        output_dir=str(target),
        class_names=["football_player"],
        epochs=11,
        batch_size=1,
        grad_accum_steps=4,
        lr=settings["lr"],
        lr_encoder=settings["lr_encoder"],
        lr_drop=8,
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
        checkpoint_interval=15,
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
        OUT / "restart.json",
        exclusive=False,
        value={
            "mapped_tensors": changed,
            "initialization_sha256": sha256_file(initial),
            "actual_training_module_heads_verified": True,
            "limits": "Mapping is on disk before RFDETRModelModule reconstruction, not only in the throwaway wrapper.",
        },
    )
    del mapped, wrapper, loaded
    started = time.perf_counter()

    class Progress(Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if batch_idx % 100 == 0:
                current = {
                    "status": "training",
                    "epoch": trainer.current_epoch + 5,
                    "maximum_epochs": settings["epochs"],
                    "batch": batch_idx,
                    "batches": trainer.num_training_batches,
                    "elapsed_seconds": time.perf_counter() - started,
                    "default_changed": False,
                }
                write(OUT / "status.json", current, exclusive=False)
                print("LARGE", json.dumps(current), flush=True)

        def on_train_epoch_end(self, trainer, pl_module):
            epoch = trainer.current_epoch + 5
            state = {k: v.detach().cpu() for k, v in pl_module.model.state_dict().items()}
            assert all(torch.isfinite(v).all() for v in state.values())
            ap = float(trainer.callback_metrics["val/mAP_50_95"])
            assert 0 <= ap <= 1
            info = {
                "epoch": epoch,
                "ap": ap,
                "steps": trainer.global_step + 1708,
                "seconds": time.perf_counter() - started,
            }
            write(OUT / f"epoch-{epoch}.json", info, exclusive=False)
            best = OUT / "best.json"
            if not best.exists() or ap > json.loads(best.read_text())["ap"]:
                temp = target / "new.pth"
                torch.save({"model": state}, temp)
                temp.replace(target / "best.pth")
                write(best, {**info, "sha256": sha256_file(target / "best.pth")}, exclusive=False)
            print("validated", info, flush=True)

    trainer = build_trainer(
        config,
        module.model_config,
        accelerator="gpu",
        devices=1,
        min_epochs=11,
        num_sanity_val_steps=0,
        include_training_callbacks=False,
    )
    trainer.callbacks.append(Progress())
    class Backup(Callback):
        def on_train_epoch_start(self, trainer, pl_module):
            if trainer.current_epoch > 0:
                tmp = recovery / "temp.ckpt"
                trainer.save_checkpoint(str(tmp))
                tmp.replace(recovery / "resume.ckpt")

    trainer.callbacks.append(Backup())
    trainer.fit(
        module,
        RFDETRDataModule(module.model_config, config),
        ckpt_path=str(recovery / "resume.ckpt") if (recovery / "resume.ckpt").exists() else None,
    )
    assert (target / "best.pth").is_file()
    write(OUT / "status.json", {"status": "trained", "epochs": 15}, exclusive=False)


if __name__ == "__main__":
    main()

